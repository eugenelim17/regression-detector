# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

A CI/CD-style **regression detection system for an LLM-powered email
classifier**. Every time a prompt or a model changes, the pipeline re-runs the
feature against a versioned golden dataset, scores the outputs, compares them
to the last known-good baseline, and fails the build and alerts Slack if
quality dropped.

The premise is that most teams ship prompt changes blind: the diff looks fine,
CI is green because CI only tests the code around the model, and the quality
loss only surfaces through user complaints. This project closes that gap by
treating **eval score deltas as a build signal**, exactly like a failing test
or a performance budget.

The feature under test is an email classifier that does two things per input:

1. Assigns a **category** (a fixed enum: billing / technical / account /
   general, defined once as `Category` in `src/regressor/contracts.py`).
2. Produces a short **summary** of the email for a human triage queue.

That pairing is deliberate: one output is objectively checkable and one is not,
which is what forces the two-tier eval design below.

## Two-tier eval design

Grading is split into two tiers, and they are never averaged into a single
opaque number.

**Tier 1 - deterministic category matching.** The predicted category is
compared to the human-authored label by exact match. No model is involved in
grading. This tier is cheap, perfectly reproducible, and any movement in it is
a real signal. It is the tier that gates the build hardest.

**Tier 2 - judged summary quality.** The summary is scored by an LLM judge
against a rubric (faithfulness to the source email, coverage of the actionable
detail, brevity). This tier is necessary because there is no exact-match answer
for a summary, but it is inherently noisier than tier 1: judges drift, they are
sensitive to rubric wording, and they disagree with themselves across runs.

Consequences for anything built here:

- Report the two tiers **separately**. A blended score lets a tier-1 accuracy
  drop hide behind a tier-2 gain.
- Tier-2 thresholds must be justified against measured judge noise, not picked
  by feel. Establish a run-to-run variance baseline before choosing a delta
  that counts as a regression.
- The judge is itself a dependency with a pinned snapshot. Changing the judge
  model or the rubric invalidates historical tier-2 baselines; treat that as a
  baseline reset and say so explicitly in the report.
- Prefer moving a check from tier 2 to tier 1 whenever it can be made
  deterministic (length bounds, required entity present, valid JSON shape).

## Hard rules

### Model snapshots are always pinned, never floating aliases

Every model reference - the classifier under test and the judge - must be a
dated snapshot id, never a floating alias that the provider silently
repoints.

The reason is the entire point of the project: this system exists to attribute
a score change to a specific prompt or code change. If the model underneath can
change without a commit, then a red build no longer identifies a cause, and the
tool's central claim is false. A provider-side model update is a legitimate
thing to evaluate - but as a deliberate, committed, one-variable-at-a-time
change, which is only possible if the previous snapshot was pinned.

The same reasoning extends to the environment: the Python version, the
dependency lockfile, and the container base image are pinned and kept in
agreement across `.python-version`, `pyproject.toml`, `uv.lock`, the
`Dockerfile`, and `.github/workflows/ci.yml`. Environment drift is
indistinguishable from a real regression in the report.

### Golden dataset content is human-authored, never LLM-generated

Every input email and every expected label and reference summary in
`data/golden/` is written or curated by a human.

The reason is that an LLM-generated golden set measures agreement with the
generating model rather than correctness. It bakes that model's blind spots
into the definition of "correct", so a regression that both models share
becomes invisible - the eval passes precisely when it should fail. It also
smooths away the messy, ambiguous, adversarial inputs that real inboxes
contain and that regressions actually surface on.

A model may be used to *triage* candidates for human review - clustering,
flagging near-duplicates, proposing coverage gaps - but the label a case is
scored against must come from a person, and the dataset is reviewed as a
versioned artifact like source code.

## Layout

```
src/regressor/         # the package: runner, graders, baselines, alerting
prompts/               # versioned prompt YAML (prompt + pinned model snapshot)
data/golden/           # golden dataset, JSONL, human-authored
tests/                 # unit tests for the harness itself
.github/workflows/     # CI: lint, types, tests, and the eval gate
reports/               # generated run reports (HTML/JSON, gitignored)
```

Supporting files: `.env.example` documents required secrets (real values live
in a gitignored `.env`); `.githooks/pre-commit` blocks commits containing
credential-shaped strings; `Dockerfile` builds the pinned, non-root run
environment.

## Toolchain

Python 3.12 managed by **uv**, containerized with **Docker**, remote operations
via the **GitHub CLI**.

```bash
uv sync                        # install (creates/uses .venv)
uv run pytest                  # tests
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # strict
git config core.hooksPath .githooks   # once per clone, enables the secret scan
docker build -t regressor .

uv run regressor dataset validate           # check the golden dataset
uv run regressor dataset validate --secondary
uv run regressor dataset add                # author one case interactively
uv run regressor dataset add --secondary    # second annotator's independent label
```

Use `uv run <cmd>` rather than `pip`, a hand-rolled virtualenv, or a bare
`python`.

## Status

Session 0 complete: scaffold, tooling, and this document.

Session 1 complete: the feature under test. `contracts.py` holds the typed
models (`EmailInput`, `ClassificationOutput`, `PromptConfig`,
`ClassificationResult`); `prompts.py` loads versioned prompt YAML and derives
each prompt's `content_hash` at load time; `classify.py` exposes a single async
`classify()` that calls the pinned model with structured outputs and returns a
result row whether the call succeeded or failed. `prompts/v1_baseline.yaml` is
the first prompt revision.

Session 2 complete: golden dataset infrastructure - the container and tooling,
not the data. `dataset.py` defines `GoldenExample` (the human-authored case
schema, with `acceptable_categories` defaulting to `[expected_category]` for
genuinely ambiguous emails), the registered `Slice`, `Provenance`, and `Split`
vocabularies, JSONL storage kept sorted by id for reviewable diffs, and
`validate_file`, which accumulates every problem in a file rather than stopping
at the first. `cli.py` provides `regressor dataset validate` and `regressor
dataset add`, installed as a console script; commands are grouped under
`dataset` so later sessions can add sibling groups without the top level
becoming a flat pile of verbs. `python -m regressor` with no arguments prints
status and exits 0, which is what the container smoke check in CI depends on.

An empty dataset is a valid state, not an error: `regressor dataset validate`
runs on an empty file, reports zero examples, and exits 0, which is what lets
the tooling be committed before any case has been authored.

Both `data/golden/dataset.jsonl` and `data/golden/annotations_secondary.jsonl`
were committed empty in session 2 - the primary file was filled in session 3,
the secondary one is still empty. Cases are authored by a person; per the hard
rule above, nothing in this repository generates example content.

`add --secondary` records a second annotator's independent label for an
existing case: it picks the id from the primary dataset and copies the email
text, but deliberately hides the first annotator's category and summary, since
showing them would anchor the second judgement and inflate the agreement number
the file exists to measure.

Two schema fields were added ahead of session 3, when the dataset itself gets
authored. `reference_summary` is now optional: judged grading is the expensive
tier, so only a subset of cases carry a reference, and a case without one is
scored on category alone rather than counted as a tier-2 zero, which would drag
the judged score down in proportion to how many cases lack a reference. `split`
marks locked holdout membership and defaults to `dev`; `add` deliberately does
not prompt for it, because the holdout is drawn deterministically in bulk once
authoring is finished. Assigning it case by case while writing would let the
holdout fill with whichever cases felt easy to write, which is the exact bias
it exists to detect. `validate` now also reports split balance and how many
cases carry a summary.

Session 3 complete: the golden cases themselves. `data/golden/dataset.jsonl`
holds 120 human-authored cases, `gold_0001` through `gold_0120`, every one of
them `derived_from_public_corpus`. The situations come from the public Customer
Support on Twitter dataset; the email text does not. Each case was picked by
hand from a keyword-filtered shortlist, reduced to a short note of the
situation, the ask and the tone, and then rewritten as an email from that note
with the original tweet closed - because a tweet and a support email are
different formats, and copying one in would have taught the classifier to read
`@handle` addressing, hashtags, a 280-character ceiling and phrasing aimed at
an audience rather than an inbox. No raw corpus row is committed anywhere in
this repository; the intermediate files that hold them - `shortlist.csv`,
`keepers.csv`, `triage.html`, `harvest-sheet.csv` - are gitignored, because
committing them would republish someone else's dataset under this repo.

Labels were assigned from the email text alone, in shuffled order, with the
situation note and the shortlist's own category guess both hidden. Ground truth
has to rest only on evidence the classifier will also see. That blindness
caught a case whose intended label was not derivable from its email at all, an
unlearnable label that would have scored as a permanent model failure in every
future run and been indistinguishable from a real regression; it was relabelled
to what its email supports. `acceptable_categories` is widened on the 32 cases
where a second routing is genuinely defensible, so a reasonable answer is not
counted wrong.

The holdout and the judged subset are both drawn by hashing the case id with a
fixed salt, not by a random seed, so `tools/build_golden.py` and
`tools/pick_summaries.py` regenerate identical output from the same sheets and
there is no seed to lose. The holdout is 24 cases - 20%, stratified by category
to 6 billing / 7 technical / 6 account / 5 general - and both splits were
assigned in bulk after authoring finished, never case by case while writing, so
no case landed in the holdout because of how it felt to write. The holdout's
one job is to distinguish a real prompt improvement from a score that rose
because the dev cases had been read too many times, and it can only answer that
while it stays unread: treat looking at those rows as spending a budget that
does not refill. The judged subset is 50 cases stratified by split and by email
length - by split because a holdout with no reference summaries says nothing
about tier 2, and by length because summarising a 290-word email requires
choosing which of several asks is the real one while a 25-word email does not.
Nine of the 50 fall in the holdout, so that much of the holdout has been read
once already, for authoring rather than for tuning.

The authoring scripts live in `tools/` and are checked in deliberately: the
dataset is only reproducible if the step that produced it is. Their logic
should be treated as frozen for that reason, which is why `pyproject.toml`
gives `tools/*` a `per-file-ignores` entry of the same kind `tests/*` already
had - quieting a lint about `print` in a one-shot script whose stdout is its
whole interface is preferable to editing the builder that the committed
dataset is a function of. `docs/` keeps the labelling and summary-writing
rules and the two authoring sheets as the audit trail for how the labels were
produced; those contain only this repository's own prose.

Two further schema changes landed with the data. `notes` is now optional,
because an unremarkable case has nothing to explain and a required note
collects filler that later readers learn to skip; 58 of the 120 carry one, and
a note present but blank is still rejected. `uninformative_subject` and
`mentions_brand` were added to the `Slice` vocabulary, both chosen because they
are mechanically decidable from the email rather than a judgement call, which
is what keeps slice membership stable across reviewers.

What this dataset can and cannot detect is stated in the README rather than
here, and should be read before any slice-level number from it is trusted. The
short version: it is single-annotator and agreement was never measured; its
length distribution is bimodal, so the length slice compares two clusters and
cannot locate where degradation begins; `difficulty: hard` and the `ambiguous`
slice select the same 32 rows by construction and must not both pass through
one multiple-comparison correction; `typos` and `sarcastic` are registered tags
with zero cases; and on 96 dev cases McNemar needs roughly six newly broken
cases to reach significance at all, so a change that quietly degrades 3% of
inputs is below this dataset's floor.

**Not implemented yet**: both grader tiers, baseline storage and comparison,
the run report, Slack alerting, and the eval runner - `add` and `validate` are
still the only CLI commands. The 50 reference summaries are authored, so tier 2
has the data it needs and no grader to consume it yet.
