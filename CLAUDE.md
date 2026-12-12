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
grading. This tier is cheap, the *grading* is perfectly reproducible, and it is
the tier that gates the build hardest.

What is not reproducible is the model underneath. Measured in session 5 over
three identical runs of `v1_baseline` at temperature 0: one case of 96
(`gold_0031`) changes category between runs, giving the tier-1 pass rate a span
of about one percentage point with nothing changed at all. So the earlier claim
here - that any movement in tier 1 is a real signal - was wrong, and the
correct version is that any movement *above the measured floor* is a real
signal. Greedy decoding is not bit-stable at the provider, and a system built
on the assumption that it is would report its first regression on its own
noise.

**Tier 2 - judged summary quality.** The summary is scored by an LLM judge
against a rubric (faithfulness to the source email, coverage of the actionable
detail, brevity). This tier is necessary because there is no exact-match answer
for a summary, but it is inherently noisier than tier 1: judges drift, they are
sensitive to rubric wording, and they disagree with themselves across runs.

Consequences for anything built here:

- Report the two tiers **separately**. A blended score lets a tier-1 accuracy
  drop hide behind a tier-2 gain.
- Thresholds in **either** tier must be justified against a measured noise
  floor, not picked by feel. `regressor calibrate noise-floor` establishes it by
  running an unchanged config repeatedly with the cache off; `regressor
  calibrate mde` turns it into the smallest change each tier can actually
  detect. A threshold inside a tier's MDE cannot tell a regression from the
  instrument.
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
reports/               # generated run reports (gitignored), except
                       # calibration.json, which is a committed record of the
                       # measuring instruments rather than a per-run render
data/calibration/      # human_labels.jsonl: human 1-5 scores for the judge
data/baseline.json     # the pinned production run id. Committed and reviewed;
                       # moved only by `regressor promote`, never automatically
policy.json            # decision thresholds, committed so the gate changes
                       # only in a reviewed diff. Absent is also valid and
                       # means they track the latest measured noise floor
.github/workflows/     # pr-smoke (tier 1 on a PR), main-eval (the judged
                       # gate), nightly (variance and floor drift, disabled),
                       # gh-pages (publishes main-eval's report, measures
                       # nothing itself)
src/regressor/templates/  # the Jinja2 report template. One file, no network:
                       # inline CSS, inline SVG, no script, no font
.github/exit-triage.sh # maps a regressor exit code to the right kind of
                       # build failure; carries the fail-open reasoning
.regressor/alerts.jsonl # every alert evaluation and why it sent or did not.
                       # Per-machine and gitignored with the run log; carried
                       # between CI runs in the Actions cache, because the
                       # sustained-WARN rule is a question about history
```

Supporting files: `.env.example` documents required secrets (real values live
in a gitignored `.env`); `.githooks/pre-commit` blocks commits containing
credential-shaped strings; `Dockerfile` builds the pinned, non-root run
environment. CI pins its actions to commit SHAs and its runner to a dated
image rather than `ubuntu-latest`, for the same reason model snapshots are
pinned: a floating alias is repointed by the provider without a commit here,
and environment drift is indistinguishable from a real regression.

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

# Evaluate. Defaults: the dev split, both tiers, cache on.
uv run regressor run --prompt v1_baseline
uv run regressor run --prompt v1_baseline --dry-run      # plan and cost only
uv run regressor run --prompt v1_baseline --no-judge     # tier 1 only
uv run regressor run --prompt v1_baseline --budget-usd 0.50
uv run regressor run --prompt v1_baseline --samples 5 --no-cache

# Calibrate the instruments. All four write into reports/calibration.json.
uv run regressor calibrate annotators          # ground-truth reproducibility
uv run regressor calibrate judge --labeller <id>   # judge vs one person's labels
uv run regressor calibrate summaries           # two people on the same summaries
uv run regressor calibrate noise-floor --prompt v1_baseline --runs 10
uv run regressor calibrate mde                 # smallest detectable change
uv run regressor label                         # score summaries, judge hidden
uv run regressor label --labeller <id>         # a second person's blind scores

# Detect regressions. `compare` exits 1 on BLOCK and 0 otherwise.
uv run regressor baseline                      # show the pinned production run
uv run regressor promote <run_id>              # pin one, deliberately
uv run regressor policy                        # the thresholds, and their derivation
uv run regressor policy --write                # commit them as a reviewed artefact
uv run regressor compare <run_id>              # structured diff against the baseline
uv run regressor compare <run_id> --json       # the same diff as one document
uv run regressor compare <run_id> --no-gate    # report without failing the build
uv run regressor compare <run_id> --json-out report.json  # that document, as a file
uv run regressor compare <run_id> --html            # the page, to reports/report.html
uv run regressor compare <run_id> --markdown comment.md       # the PR comment

# Alert, from the document `compare --json-out` wrote. Never from a flag: the
# webhook is read from $SLACK_WEBHOOK_URL and nowhere else.
uv run regressor alert --document report.json --dry-run   # print, post nothing
uv run regressor alert --document report.json             # post, if confirmed
uv run regressor alert --history               # every evaluation, and why it held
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

Session 4 complete: the evaluation engine. `runner.py` runs a `PromptConfig`
over a set of cases under a semaphore - 8 at a time by default, one permit per
case rather than per provider call, so turning tier 2 on cannot silently double
the load. Transient transport failures are retried with exponential backoff and
full jitter, decided from the structured `error_type` and `status_code` now
recorded on `ClassificationResult` rather than by matching on an error message
that the provider is free to reword. A response that arrived but did not
conform to the schema is deliberately never retried: that is a data point about
the model, and asking again until it complies is the kind of quiet repair that
would hide the regression this system exists to catch. Retrying lives in the
runner and not in `classify.py` for the same reason - the feature under test
does not retry itself.

Responses are cached in SQLite, keyed on the prompt hash, the model snapshot,
the rendered input, the sample index and the temperature, so re-running an
unchanged prompt over an unchanged dataset costs nothing and the eval is
cheap enough to run on every push. Temperature is in that key even though
`content_hash` excludes it: without it a cached greedy answer would be served
to a sampled run and every repeat would come back identical, silently
reporting zero run-to-run variance - the one number a sampled run exists to
measure. `--samples N` is how that variance baseline gets collected, which
CLAUDE.md requires before any tier-2 threshold is chosen. Failures are cached
too; re-asking next run would make a flaky provider look like a flaky prompt.

Judge verdicts are cached separately, keyed on the judge snapshot, the rubric
hash, the email, the reference and the candidate summary - all the things a
verdict is a function of. The rubric hash is in that key for the same reason
it exists at all: without it, a rubric edit would be served verdicts written
under the old rubric, which is the quietest possible way to corrupt a tier-2
baseline. Caching tier 1 alone is not enough to make a re-run cheap, because
the judge is most of what a judged run costs; on the 96-case dev split a cold
run is about $0.09 and a replay is $0.00. Only successful verdicts are stored.
That asymmetry with the classification cache is deliberate: a failed
classification is a measurement of the feature, while a failed judge call is
infrastructure noise on the grading side, and caching it would freeze a
provider hiccup into every future run of that case. The `cached` column on a
result row means the unit reached the provider for nothing at all, neither
call - a unit that replayed one and paid for the other is not a cache hit, and
recording it as one is how a run under-reports what it spent. The spend a run
reports comes from the budget guard, which books each call as it happens,
rather than from the rows.

Graders are registered by decorator, and each registration carries the metadata
a report must not guess at: `tier` (1 deterministic, 2 judged), `gated`
(whether a build may fail on it), `unit` (what the single `score` column means
for that grader), and `kind`, which orders the two passes - `cost_usd` has to
see what the judge call spent, so measurement graders run after quality ones.
`category_match` scores against `acceptable_categories`, so a defensible
second routing is not marked wrong; `parse_valid` tracks schema conformance as
its own metric, because a wrong category and an unparsable response have
different causes and folding them together would report a quality regression
for an outage; `latency_ms` and `cost_usd` are recorded and never gated, since
a slower run is not a worse classifier. A grader returning None means "not
applicable", which is not the same as zero.

Tier 2 declines to score in three distinguishable ways, and the distinction is
the design. A case with no reference summary is skipped - a missing reference
is a property of the dataset, not a fault of the model. A case where the model
produced no summary is scored at the floor, because skipping those would hand
a prompt that fails to parse half its inputs a *higher* judged mean than one
that answers everything, as only its survivors would be judged. A failed judge
call is excluded and reported as lost coverage instead, since a provider
hiccup on the grading side is not evidence about the feature. The judge itself
is pinned to its own dated snapshot, separate from the model under test and
defaulting to a different family, because a judge that shares the model shares
its blind spots. Its rubric is hashed along with the response schema, so a
rubric edit is a visible tier-2 baseline reset; and a verdict that arrives
without a reason is recorded as a judge failure rather than as a score, since
a bare 1-5 cannot be reviewed by a person.

`store.py` keeps one row per (run, case, sample, grader) and computes every
aggregate on read. No column holds a mean, a pass rate or a delta: a stored
aggregate is a second copy of the truth that goes stale the moment a grader is
fixed, and the staleness is invisible because both numbers look authoritative.
The run row records what produced the scores - prompt id and hash, model
snapshot, judge snapshot, dataset hash, git sha - and the sha carries a
`-dirty` suffix when the tree was not clean, because a bare sha recorded from
a dirty tree names a commit whose contents are not what ran. The dataset hash
covers the cases that actually ran, so a dev-only run and a full run are
visibly different evaluations rather than two numbers that look comparable.
Rows are committed as they are produced, so a run that dies halfway keeps the
rows it already paid for. The database is gitignored: it is per-machine state
holding nothing a report cannot recompute.

`pricing.py` is a hand-maintained table of per-snapshot rates, and an unknown
snapshot is an absence rather than a default. `cost_usd` then records 0.0 with
a reason saying the figure is incomplete, while `--budget-usd` refuses to start
at all - a recorded cost may have a hole in it, a spend guarantee may not. The
ceiling reserves each call's estimate before issuing it and reconciles against
the provider's real token counts afterwards, so eight concurrent calls cannot
each see the same low total and all pass the check. Passing it stops new calls,
keeps what was already graded, and records the run as `aborted`, never
`complete`, so a partial run can never be mistaken for a baseline. On the CLI,
`--split` defaults to `dev` and reading the holdout prints what it costs;
`run` reports the two tiers in separate tables and exits 0 on any completed
run, because failing a build needs a baseline to compare against and a
threshold picked by feel is exactly what the two-tier rule forbids.

Session 5 complete: the calibration toolkit - four commands that measure the
instruments rather than the feature. `stats.py` holds the arithmetic as pure
functions of their arguments, because it is the part where a wrong answer looks
most authoritative: Cohen's kappa weighted or unweighted, the exact McNemar
p-value, both minimum-detectable-effect calculations, and the repeat summaries.
Every statistic that is undefined returns None with the reason attached rather
than a plausible number - two raters who both answered 5 to everything have
perfect raw agreement and an undefined kappa, and on a good prompt that is the
common case rather than a corner one.

`calibrate judge` compares stored judge scores against human labels as a
quadratic-weighted kappa, because the scores are ordinal and being one point
out is not the same mistake as being four points out. The confusion matrix is
recorded with the coefficient, since kappa alone cannot distinguish a judge
that is systematically one point generous - a rubric problem - from one that
scatters symmetrically, which is a noise problem, and the two have different
fixes. Labels are fingerprinted by the exact summary text they were written
against and by the rubric hash in force at the time; a label whose summary this
run did not produce, or which was written under a different rubric, is reported
as excluded rather than quietly counted, because the alternative is comparing a
human's opinion of one text with the judge's opinion of another.

`regressor label` is the human half. It shows the email, the human reference
and the candidate summary - the same three things the judge saw - and never the
judge's score or its reasoning. An anchored label cannot measure whether the
judge is right; it measures how persuasive the judge's output is, and would
inflate the very agreement figure the file exists to produce. The case's own
`notes` and `difficulty` are withheld for the same reason: both are hints the
judge never had. Labels are written one at a time as they are given, so a long
sitting interrupted two thirds through keeps its judgements.

`calibrate noise-floor` repeats an unchanged config with the cache forced off.
This is the one command in the project that is meant to spend money on work it
has already done: a replayed response is identical by construction, so a cached
repeat would report a floor of exactly zero and license a threshold of any
size. The first measurement is the reason the two-tier section above was
rewritten - tier 1 moves by about a percentage point with nothing changed,
traced to a single case of 96 flipping category at temperature 0. A
`--budget-usd` typed here is the total across every repeat and is divided
between them, rather than quietly becoming a per-repeat ceiling.

`calibrate mde` turns the floor into the smallest change each tier could
actually notice, reported per tier and never combined: percentage points of
pass rate for tier 1 via the exact McNemar test, rubric points out of five for
tier 2 via the paired bootstrap. The tier-1 figure depends entirely on the
discordant rate - the proportion of cases that flip - and that number is not
assumable. Measured between two identical runs it is 0.007, which correctly
says two identical runs are indistinguishable; assumed as 2p(1-p) it is 0.23,
which describes an unrelated system and yields 13.5 points. The truth for a
real prompt edit lies between and is unknowable until the edit exists, so the
comparison step must measure it from the actual pair of runs being compared
rather than inherit an assumption. The floor that holds regardless: fewer than
six one-directional flips cannot reach significance at any n, so on 96 cases a
change that quietly breaks 3% of inputs is invisible.

All four write into `reports/calibration.json`, merging rather than
overwriting, because the measurements cost different things - the noise floor
needs real calls, the judge needs a person - and running one must not erase
another. An absent measurement is recorded as `unmeasured` with its reason and
the command that would fix it, never as a zero and never by omitting the
section.

A run now records **why** it happened, as `runs.kind`: `eval` measures a prompt
and may serve as a baseline, `calibration` is a deliberate duplicate that may
not. Two problems made that necessary, both found by asking the store for a
baseline the way a comparison would. `latest_complete_run` returned the most
recent noise-floor repeat - and specifically the unluckiest one - so the first
comparison ever run would have measured a prompt against the instrument's worst
moment; it now requires `kind = 'eval'` and a matching `dataset_hash`, the
latter so a `--limit 5` smoke run cannot be the baseline for a 96-case
evaluation. A legacy row whose kind is NULL is excluded rather than assumed to
be an eval, because some of those rows *were* calibration repeats and assuming
otherwise would readmit exactly what the column exists to keep out.

The second problem was worse, because it was silent. A calibration repeat
bypasses the cache for reads but was still writing its responses back, so one
arbitrary repeat's answer became what every later cached eval saw: the
recorded tier-1 baseline moved from 87.5% to 86.5% with no prompt change at
all, because a noise repeat happened to end on the unlucky answer for
`gold_0031`. Calibration runs now neither read nor write either cache. Reading
would make the judge look perfectly deterministic, which is the quantity being
measured; writing lets the instrument modify what it is measuring.

Session 5 human portion complete: all four instruments are measured, and the
numbers are in the README. The judge agrees with a human labeller at a
quadratic-weighted kappa of 0.573 over 41 blind labels, the second annotator at
0.672 over 30 cases - since superseded by 0.739 over 51, recorded at the end of
this document - the tier-1 noise floor spans 2.1 points over ten judged
repeats and the tier-2 floor 0.12, and the MDEs are 13.2 points and 0.314
rubric points.

Two of those carry decisions that later work must not quietly reverse. The
judge rubric was deliberately **not** revised despite kappa landing under the
0.60 the plan pre-committed to, because the confusion matrix shows symmetric
scatter rather than a judge misreading the scale - five cases high, five low,
mean difference -0.02, forty of forty-one within one point - and because both
raters concentrated their scores in {4, 5}, which depresses kappa mechanically
by shrinking the chance baseline. A rubric edit resets the tier-2 baseline and
invalidates all 41 labels, so it is not a free response to a number. Revisit
the rubric when the matrix shows a consistent sign, not when the coefficient
looks low. And the annotator figure is not a sample: `add --secondary` offers
ids in order, so the overlap was the contiguous block gold_0002-gold_0031 with
no `account` cases in it, and that category's ground truth was unverified. The
account gap has since been closed deliberately rather than by chance; the note
at the end of this document says what that did and did not buy.

A calibration target must be an eval run, and `_resolve_run` enforces that
alongside `Store.latest_complete_run`. Judging the noise floor is what exposed
the gap: while repeats ran `--no-judge` their NULL judge_snapshot hid them, and
ten judged repeats made them selectable newest-first, so the MDE took its
baseline from one arbitrary draw of the span it had just measured and
`calibrate judge` would have matched 25 of 41 labels - silently discarding
sixteen as fingerprint mismatches and recomputing the coefficient on the
survivors. Human labels cost hours and cannot be regenerated; anything that
selects a run to compare them against excludes `kind = 'calibration'` and
NULL-kind legacy rows.

Session 6 complete: regression detection. `compare.py` pairs a candidate run
against a baseline on example ids and reports each tier separately in its own
units - percentage points of pass rate via the exact McNemar test below 25
discordant pairs, rubric points via a 10,000-resample paired bootstrap. Both
report an effect beside the p-value, never one alone: a significant result
smaller than the instrument's own noise floor is not a finding, and a large
effect at p = 0.4 on six flips is not one either, and each failure looks like
success when only half the pair is printed.

Three things in that module are load-bearing. The pairing is an intersection
on example id that reports what it dropped, because silently intersecting two
case sets lets coverage loss - a failed judge call, a reference added since -
read as a quality change. Repeated samples are refused rather than collapsed:
five samples of one email are five measurements of one case, so treating them
as five pairs would multiply n by five and shrink every p-value, manufacturing
significance out of re-asking the same question. And caveats carry a scope as
well as a severity, which is what lets a changed rubric block tier 2 and leave
tier 1 standing - tier 1 involves no judge, and failing the whole comparison
would discard a usable deterministic result while reporting a rubric edit as a
quality drop.

The tier-1 MDE is re-derived from the discordant rate measured between the two
runs in hand, which is what the session-5 note above asks for and what nothing
could do until there were two runs to compare. On the two recorded eval runs
the measured rate is 0.010 against the stored assumption of 0.219.

`baseline.py` pins one run id in `data/baseline.json`, and **promotion is never
automatic**. A system that advanced its own baseline on a green build would
ratchet: each run becomes what the next is measured against, so a sequence of
changes each one case worse than the last passes every individual check and
arrives anywhere at all. `promote` is the only writer and a test greps the
package to keep it that way, since an import from a future gate is how that
would be introduced. `resolve_baseline` has no fallback to "the latest run",
because that fallback is what makes a baseline implicit, and an implicit
baseline cannot be reviewed in a pull request. The pointer stores identity -
prompt, model, judge, rubric, dataset - and no scores: a stored pass rate would
be a second copy of the truth that goes stale the moment a grader is fixed.
Promotion carries no quality gate of its own, because pinning a worse run is
sometimes the right call and encoding a threshold there would prevent a
decision that belongs to the promoter; what is refused is a run that cannot be
a baseline at all - aborted, `kind = 'calibration'`, empty of rows, or named by
a pointer the log disagrees with.

`slices.py` runs both tests again inside each pre-registered slice, corrected
across slices with Benjamini-Hochberg and reported as q-values. Pre-registration
is structural: the membership function takes only the examples, so no result can
influence which hypotheses are tested. The three dataset properties the README
warns about each had to be handled - `difficulty: hard` and the `ambiguous` tag
select the same rows and are collapsed into one hypothesis, because correcting
across both counts one question twice; `typos` and `sarcastic` have no members
and are excluded rather than tested, since counting them enlarges the family
while contributing nothing; and anything under twenty paired cases is flagged
loudly, because the failure mode is quoting a small slice as a finding. The two
tiers are corrected separately, with a test pinning that adding judged cases
cannot move a tier-1 q-value.

`policy.py` turns all of it into PASS, WARN or BLOCK, and is the only module
that decides anything. Its thresholds are derived rather than chosen, and the
derivation is written out as a comment because a threshold whose origin is not
recorded is indistinguishable from a round number: the noise floor gives the
run-to-run standard deviation of one run, a comparison subtracts two runs that
each carry it independently, so the difference has standard deviation
sigma*sqrt(2), and the band is the larger of the two-sided 95% bound on that
and the directly observed span. **A drop at or inside the measured floor can
never BLOCK**, and that is enforced at decision time rather than only in the
defaults, with an adversarial test that sets `block_drop` to zero and turns off
the significance requirement and still requires WARN. Thresholds are
configurable; the measured floor is not, and it is re-read from the calibration
on every decision, which is what makes the clamp enforceable. With no floor
measured at all, nothing can block however it is configured.

WARN and BLOCK are separated by significance rather than by a second, larger
number. No measurement in this project supports a claim that a regression is
serious at two floors and tolerable at one and a half, so a multiplier would
reintroduce the arbitrariness the derivation removes. The consequence is worth
knowing: on 96 cases BLOCK needs at least six one-directional flips, so a
five-case regression warns and never blocks. The fix for that is more cases,
not a lower threshold.

`regressor compare` renders the four sections in the order a reviewer reads in -
verdict, per-tier statistics, per-slice table, then the cases that actually
moved, with both outputs, both judged scores and the judge's reasoning. Every
section above the last is an aggregate, and an aggregate cannot be acted on:
"tier 1 fell 8.3 points" says nothing about whether the prompt broke refund
emails or started answering in the wrong language. Fixes are shown beside
breaks, because an edit that repairs six cases and breaks six has a flat pass
rate and is not a neutral change - it swapped which inputs work.

`tests/test_recovery.py` validates the statistics against synthetic data with a
known true answer, which is a different claim from the hand-computed tables
elsewhere: those prove a formula was transcribed correctly, and cannot catch a
test that is correctly implemented and wrong for the job. Measured by seeded
simulation: the exact test rejects 3.5% of the time under the null at the
assumed discordant rate, and **zero times in 800 comparisons** at the rate two
identical runs actually showed; the bootstrap's 95% interval covers a planted
difference 94.5% of the time; Benjamini-Hochberg holds the realised false
discovery proportion to 4.3%; kappa returns exactly 1.0 for identical raters
and +0.002 for independent ones.

That file also records an honest discrepancy. `mde_mcnemar` says 13.2 points is
detectable at 80% power; planting exactly that drop and running the real test
detects it 77.3% of the time, because the formula solves a normal-approximation
relation while the test quoted beside it is the exact binomial, which is
conservative on discrete data. The stated MDE is therefore mildly optimistic.
Half the MDE comes back at 23%, which is what keeps the power band from being
wide enough to accept any answer.

Mutation testing found two gaps in those tests and is worth repeating when
adding more. Deleting the monotonicity step from Benjamini-Hochberg broke
nothing, because the function had no direct unit test at all - its hand-worked
example had been checked in a shell and never written down. And the
interval-coverage test passed with the pairing deliberately broken, because its
baseline was a constant and resampling a constant independently changes
nothing. Both are fixed and both mutations now fail.

Session 7 complete: the gate runs in CI. Three workflows, and four pieces of
the CLI they could not be built without.

**An outage is not a regression, and the exit code says which.** This is the
load-bearing decision of the session, because of how a failed call scores: a
call that never completes leaves the case with no response, and a case with no
response fails every deterministic grader - `parse_valid` to zero,
`category_match` to zero. So a provider outage does not look like a dip, it
looks like a total quality collapse, the most alarming shape a non-finding can
take. `regressor run` exits `EXIT_INFRASTRUCTURE` (3) when the measurement did
not happen, separately from `EXIT_REGRESSION` (1) when it happened and the
answer was bad, and `.github/exit-triage.sh` keeps them apart at the CI
boundary. A budget abort takes 3 for the same reason: an aborted run graded a
subset, so its aggregates describe a different evaluation rather than a worse
one. Fail open means open on the *quality question* - an outage never produces
a regression verdict - and never means the job goes green, because a build that
cannot measure is not a build that passed.

Telling the two apart needed a test the runner lacked. `error_type` is set when
the call raised and absent when a response arrived and failed to conform, so
`is_provider_failure` keys off that - as a denylist of the one raised error
that is really about the response, pydantic's `ValidationError`, rather than an
allowlist of provider errors. The SDK gains exception classes over time and an
allowlist that fell behind would quietly reclassify an outage as a quality
failure, which is the single mistake this distinction exists to prevent. A 401
is counted as the provider for the same reason it is not worth retrying and is
still not a quality signal: a rejected key fails every case at once.

**CI cannot use the pinned run id**, because `data/baseline.json` is committed
and the run log is gitignored. What survives a fresh checkout is the
configuration, so `run --from-baseline` re-runs it and refuses when the prompt
no longer hashes to what was promoted - without which editing a prompt and
forgetting to re-promote would have CI reporting a regression measured against
a different prompt, which is worse than no measurement. The workflows recover
that prompt from the commit the pointer names rather than from the pull
request's tree, since a pull request editing the prompt in place would
otherwise be compared against itself. `--emit-run-id` writes the id to a file
instead of leaving it to be scraped off stdout, where a reworded line would
break a workflow silently.

**The two jobs resolve the candidate differently, and the difference is the
design.** `pr-smoke` takes it from the pull request diff. Hardcoding the pinned
id - which the first version did - meant a new `v2_*.yaml` would be run on both
sides and reported as "nothing changed": silently useless, for exactly the
workflow versioned prompt files exist to support. No prompt touched falls back
to the pinned id on purpose, so a grader change is measured over identical
cached responses and isolated from model noise; two changed prompts is refused
rather than guessed at, because a delta can be attributed to one change at a
time. `main-eval` keeps the pinned id because `main` is production, production
is whatever is pinned, and a prompt that has landed without being promoted runs
nowhere - which makes that job a drift monitor rather than a prompt check, and
is why its candidate runs `--no-cache`. Served from the baseline's cache it
could only ever detect a change in the graders, never the provider moving
underneath. Two independent draws of one configuration is what the
`sigma * sqrt(2)` threshold was derived for; measured on the first such run,
one case of 96 flipped and the verdict was PASS, inside the floor.

**"Full dataset" in `main-eval` is the 96-case dev split**, not all 120. The
holdout's only job is to tell a real improvement from a score that rose on
re-read cases, which it can answer only while it stays unread, so a gate
spending it on every push to main would burn that budget continuously. It is
reachable through a `workflow_dispatch` input, which is the only way it should
be. Measured: adding it would move the tier-1 MDE from 13.21 to 11.84 points
and leave the six-flip floor unchanged - 1.4 points of sensitivity for a
resource that answers a question nothing else can.

`calibrate noise-floor --check-drift` re-measures the floor every threshold is
derived from and compares it against the committed record **without writing
over it**: a scheduled job that silently refreshed it would move every
threshold with no diff for anyone to read, the same ratchet automatic promotion
would be. Both signals are measured comparisons rather than invented
tolerances - the fresh mean against the committed 5th-95th percentile band,
which is that record's own statement about where a repeat should land, and the
fresh span against the committed span with no margin, because a span is a
minimum and more repeats reach further into the tail. Drift warns and never
fails: it means the thresholds are stale, not that quality dropped, and a
nightly job that went red for it would train everyone to ignore the nightly
job.

`render.py` formats and computes nothing - markdown for the pull request
comment, self-contained HTML for the artifact, with no external stylesheet or
font because an artifact is opened from a filesystem long after the build. All
four renderings read the one document `compare --json` emits, so none can
disagree with another about what happened. That guarantee is narrower than it
sounds, and was tested the hard way: the markdown table signed its p-values
while the HTML and terminal tables did not, so a real pull request comment read
`p = +1.0000`. A shared document stops renderings disagreeing about the data,
not about how they format it.

`nightly.yml` is `workflow_dispatch` only, with its `schedule` commented out,
because it is the most expensive of the three and a schedule nobody switched on
deliberately is a standing charge nobody agreed to.

It has now been run once, deliberately, for $1.3614 - $0.4538 for the sampled
run and $0.9076 for ten fresh repeats - which is what retired the last
unexercised path in the project. The drift check is the part worth recording:
the fresh `category_match` mean of 0.86771 landed inside the committed
0.8542-0.8750 band and the fresh span came back as 0.02083, the committed span
to five decimal places. Tier 2's fresh span was 0.09756 against a committed
0.12195, so the larger committed value was kept - a span is a minimum, and ten
repeats do not reach the tail. "The committed floor still describes this
provider. Nothing was overwritten." That is an independent confirmation, on a
different machine a day later, of the one number every threshold in this
project derives from. The sampled run also measured what the floor cannot:
87.1% over 480 case-samples at five samples per case.

Measured in production: `pr-smoke` finishes in 51 seconds for $0.025,
`main-eval` in a few minutes for $0.18. The gate has caught one real
regression - a prompt edit aimed at the measured `general`-over-`account` bias
dropped tier 1 from 87.5% to 83.3%, four cases, three of them flipping *to*
`general`. WARN rather than BLOCK, because the effect is outside the
2.08-point noise floor but four one-directional flips is below the six needed
to reach significance at any n. A second revision as its own file moved nothing
at all. Both are recorded in the README.

Session 8 complete: Slack alerting. `alerts.py` is the fifth rendering of the
one document `compare --json-out` writes, and it is the only output in this
project that interrupts a person - which is why nearly all of it is about not
sending.

**It fires on BLOCK, or on a WARN that two consecutive runs both produced.**
The measured floor is what forces that: tier 1 spans 2.1 points over ten
repeats of an unchanged prompt, so a single WARN a little outside the floor is
what an unlucky pair of runs looks like, and the cheapest available evidence
that it is not is the same finding surviving an independent repeat. BLOCK is
exempt, deliberately: the policy has already certified that drop as outside
the floor *and* distinguishable from zero, and an alerter that demanded a
second run would mean the gate and the alert disagreed about whether the build
should have failed. Two consequences are worth knowing. A WARN that rests only
on a caveat - a changed rubric, a widened dataset - never alerts however often
it repeats, because it is a statement about how to read the comparison rather
than evidence that quality fell, and there is no effect to confirm. And the
sustained rule compares *runs*, not evaluations: two `alert` invocations on
one document are one run, or else typing the command twice would manufacture
the evidence the rule exists to require.

**Deduplication keys on identity, not on value**: (scope, direction,
magnitude bucket), where the bucket is a multiple of the measured noise floor
and the bands double in width. Raw effect sizes cannot work, because the same
regression re-measured moves by up to a floor on its own - a value-keyed
fingerprint would look new every run and suppress nothing, which is how a
channel gets muted. Doubling bands mean a regression has to actually grow
before it may interrupt again. A slice under the size floor and a drop inside
the noise floor are both recorded and shown in the message but can never fire
on their own: the README already says this dataset cannot support a finding
from an undersized slice, and waking somebody on the least reliable number in
the report is how an alerter loses its audience.

Every evaluation is appended to `.regressor/alerts.jsonl` with the reason it
sent or did not, because "why didn't I get an alert?" is a question an alerter
has to be able to answer about itself - and because that file *is* the state
the sustained rule reads. `main-eval` carries it between runs in the Actions
cache; a miss is survivable, since no recorded history makes a WARN read as a
first sighting and hold, which is the quiet direction to fail. A malformed
line is refused rather than skipped, for the reason the dataset loader refuses
one: this file is read to decide whether to wake somebody.

One number in here is a convention rather than a measurement, and it is
labelled as one in the code: the 24-hour suppression window. Nothing in this
project measures how long a regression stays interesting, so unlike every
threshold in `policy.json` it cannot be defended by pointing at a
calibration. That is why it is configurable and why its suppressions are
written down.

**The webhook is read from `$SLACK_WEBHOOK_URL` and from nowhere else.** There
is no `--webhook` flag and a test greps the package to keep it that way: a
credential in a flag lands in shell history, in a CI log's command echo and in
the process table. Nothing raised from the module carries the URL either -
`httpx` puts the request URL in the string form of most of its exceptions, so
failures are re-raised with a message the module composed and with the chain
dropped via `from None`, and a response body is redacted before it is quoted.
Building that turned up a live hazard worth remembering: the delivery path
loads the gitignored `.env`, exactly as `run` does for the provider key, and
that file really holds a webhook - so a test reaching the delivery path would
have posted to a real channel on every `pytest` run. `tests/conftest.py` now
removes the variable and stubs the loader for every test that is not marked
`live`.

Proven end to end rather than only against mocks. A deliberately broken
prompt - written into a scratch directory, not `prompts/`, since it is not a
revision anybody would ship - inverted the category rules toward `general` and
dropped tier 1 from 87.5% to 61.5%, 25 cases, p = 0.0000, for $0.0076. The
alerter fired, Slack returned ok, and the same command run again posted
nothing and recorded `suppressed_duplicate` against all seven fingerprints.

That exercise also found a units bug with no test behind it, in the same
family as the `p = +1.0000` markdown defect from session 7. A slice's
`effect_unit` read `percentage points of pass rate` while the field carried
`delta_pass_rate`, a proportion, so a slice that fell 33 points reported
`-0.3333 percentage points` - wrong by a factor of a hundred, in the direction
that makes a severe regression look negligible. The label was the error, not
the value: every stored document and every threshold comparison already works
in the proportion, and `policy.py` derives its tier-1 thresholds in that same
unit, which is what lets a renderer convert for display knowing what it holds.
The constant is now `UNIT_PASS_RATE_PROPORTION`, the terminal column says
`proportion`, and a test pins the label to the policy's unit.

Session 9 complete: the published report. `report.py` renders one
self-contained HTML page from a Jinja2 template and publishes it to GitHub
Pages, and it replaced the hand-built HTML in `render.py` rather than joining
it: two hand-maintained renderings of one document is the duplication every
other part of this project argues against, and the second one would have
drifted on the first change to either.

**The calibration panel is above the results, and that is the design.** A page
that led with 87.5% invites a reader to compare it with some other project's
91% and conclude something; the only honest reading of a pass rate here is
against this dataset's own noise floor, its own minimum detectable effect, and
a judge agreeing with a human at 0.573. Those four numbers decide what every
figure below them is allowed to mean, so they are read first. An unmeasured
instrument renders its reason and the command that would fix it - never a
zero, which would present an uncalibrated instrument as a perfectly precise
one.

The trend chart is inline SVG rather than a charting library, for the reason
there is no CDN link anywhere on the page: it is opened from a filesystem or a
static host long after the build, which is when a network dependency renders
differently or not at all. The shaded band is the measured noise floor drawn
around the *baseline's* pass rate, not around zero and not around the latest
run - a point inside it is a run this instrument cannot distinguish from what
is pinned, which is the question a reader of a trend line is actually asking,
and a plain line would invite them to read a one-case wiggle as a decline. The
y-axis is scaled to the data: a fixed 0-100% axis flattens a 2-point band and
a 4-point regression into the same invisible wobble, which is the one
distinction the chart exists to make. Runs are filtered to completed
`kind=eval` runs over one `dataset_hash`, so a noise-floor repeat cannot make
the line part picture of the prompt and part picture of the instrument.

Two consequences in CI were worth the change they forced. The run log is
per-machine and gitignored, so a fresh checkout has two runs and the chart
would have been permanently empty on the published page; `main-eval` now
carries `.regressor/runs.db` between runs in the Actions cache. That is only
sound because **both** sides now pass `--no-cache`: a restored log brings the
response cache with it, and a baseline served from cache would replay stored
answers rather than draw independently, which is precisely what the
`sigma * sqrt(2)` threshold assumes it does not do. The baseline side was
independent before only because the log happened to be empty in CI - an
assumption that was never written down and would have failed silently.

`gh-pages.yml` publishes and measures nothing. It runs after `main eval` and
publishes the page that run already produced, downloaded from its own
artifact; re-rendering here would spend $0.18 to report on a *different* pair
of runs from the one the gate decided on, so the published page would disagree
with the build that passed or failed. It publishes to the gh-pages branch
rather than through the Pages deployment action because a branch is readable -
what is published is a commit somebody can diff and revert, the same reason
`data/baseline.json` and `policy.json` are committed files. The page embeds
the email text of every changed case, which is this repository's own authored
prose and already public in `data/golden/`; no raw corpus row is committed
anywhere here, and if that ever changes, that workflow is what has to change.

`git_sha` no longer counts untracked files toward the `-dirty` suffix, which is
the same line `git describe --dirty` draws. The old bare `git status
--porcelain` marked **every** CI run dirty from a pristine checkout, because
the workflows write `baseline-prompts/` and `.ci/` into the working tree before
the run - so the suffix fired on 100% of runs and the published report carried
it on both sides of every comparison. A marker that always fires carries no
information, which is the argument `policy.py` already makes for not warning on
a dirty tree at all. The narrowing has a real cost worth stating: a new
*untracked* source file that a run imports no longer registers. That is a
smaller hole than an unreadable marker.

The behaviour was already tested - clean, modified, and outside a checkout -
but not for untracked files, which is precisely the case that mattered. The new
test fails against the old implementation, checked by reverting it.

The baseline pointer was re-promoted from a clean tree after the session, to
run_20261210T211917Z_e41ce4 at sha 913a285e - the previous pointer carried a
`-dirty` suffix, which by this project's own rule means its sha did not name
the code that produced it. The promotion printed what it accepts, which is the
reason that output exists: 87.5% -> 86.5%, one case, `gold_0031`, the same case
session 5 identified as the one that flips category between identical runs at
temperature 0. One discordant pair out of ninety-six, p = 1.0000, tier 2
unchanged at 4.51 with a 95% CI of [-0.098, +0.098]. The run that was measured
is the run that was pinned: re-running until the number came back at 87.5%
would have been choosing a baseline by its score, which is the ratchet
`promote` exists to prevent.

Session 10 complete: the case studies and the README. Three experiments were
run to produce them, and all three are reproducible from committed prompt files
and recorded runs.

**The model migration.** `prompts/v1_baseline_gpt41mini.yaml` is v1_baseline's
prompt, byte-identical, pinned to gpt-4.1-mini-2025-04-14 instead of
gpt-4o-mini-2024-07-18. Because `content_hash` excludes `model_snapshot`, both
sides hash their prompt to 336a2d6508d6 and the comparison has one variable in
it - which is the first time that design choice has been exercised for the
purpose it was made for. Run run_20261210T173144Z_da0409 against the pinned
baseline: tier 1 87.50% -> 88.54%, +1.04pp, p = 1.0000, inside the floor; tier
2 4.512 -> 4.659, +0.146 points, 95% CI [+0.000, +0.317]. PASS, correctly.

And the finding the aggregate hides: **b = 6 newly broken, c = 7 newly fixed**.
Thirteen of ninety-six cases changed verdict for a net gain of one. The
migration did not leave quality where it was, it swapped which inputs work, and
the only reason that is visible is that the comparison reports b and c
separately and names the cases. Three of the six breaks went to `general` and
six of the seven fixes came from `general`, so the migration improves the
pinned configuration's known failure mode while introducing a smaller version
of it in the other direction. No slice survived Benjamini-Hochberg across 12
tier-1 and 11 tier-2 hypotheses; the lowest q was 0.0924. That is the
correction's bill, and it is reported as such rather than as "no slice
regressed".

**The detectability boundary, measured from both sides.** Two prompt edits of
the same kind, differing only in reach.
`prompts/v5_password_is_technical.yaml` adds one clause routing password
emails to technical: run run_20261210T173448Z_e07476 gives -2.08pp, b = 2,
c = 0, p = 0.5000, PASS with no reasons at all. Invisible three times over -
the effect lands exactly on the 2.08pp floor, two one-directional flips cannot
reach significance at any n, and `mde_mcnemar` declines to produce an MDE for
that discordant rate at all, noting it would take about 374 cases.
`prompts/v4_auth_is_technical.yaml` is the same idea naming reset links and
verification codes too: run run_20261210T173334Z_c25874 gives -7.29pp, b = 8,
c = 1, p = 0.0391, BLOCK. Eight flips clear the floor of six, so the same
mistake is caught at 8% of inputs and not at 2%.

v4 also recorded a **failed prediction**, which is why it is kept rather than
corrected. Its blast radius was estimated at four cases by counting dev cases
that mention a password; it broke eight, because the sentence also named reset
links and verification codes and eight dev cases mention verification.
Reasoning about the reach of a one-sentence prompt edit was wrong by a factor
of two and measuring it was not, which is this repository's own argument
arriving by accident.

The README was rewritten to the structure the session asked for: what this is,
instrument reliability including a plain statement of what cannot be detected,
the two case studies, the architecture and the two-tier rationale, the design
decisions with their tradeoffs, and setup. Every figure in it was checked
against `reports/calibration.json` or a stored run by a script that compared 43
claims against their sources; all 43 matched. The dataset provenance and the
simulation-validation results were folded in as subsections rather than
dropped, since the structure asked for sections rather than forbidding others.

The repository is now **public**, which is what makes the Pages URL reachable:
Pages on a private repository needs a paid plan. Going public was preceded by
an audit of all thirty commits - eight credential patterns, every path ever
added, author identity, blob sizes, and the published data for corpus residue
and PII. It found nothing: `.env` was never committed, no shortlist or keepers
file ever was, the authored emails carry no @handles, hashtags or t.co links,
and the author identity was already GitHub's noreply alias rather than a
personal address.

Two consequences of being public are worth knowing. Fork pull requests do not
receive repository secrets, so `pr-smoke` on a fork fails at the provider call
with exit 3 - fail-closed, and no stranger can spend the project's budget. And
the locked holdout is now readable by anyone, including crawlers; its purpose
survives as long as nobody tunes on it, but a future model trained on this
repository could memorise those 24 cases, which would quietly inflate holdout
scores. That is a reason the budget does not refill, not a reason to withdraw
it.

Tier-2 slice analysis remains impossible on this dataset: nine of eleven
tier-2 slices sit under twenty paired cases, because only 41 of 96 dev cases
carry a reference summary, so a summary-quality regression inside a slice
cannot be detected here at all.

The one calibration still missing as of this session is a human-human baseline
on summary quality: the annotator kappa is category agreement, so it was unknown
whether 0.573 sits below human parity or at it. It has since been measured at
0.636 and the answer is "at it" - the note at the end of this document records
what that does and does not license.

The `account` annotation gap is closed. The second annotator labelled the 21
dev-split `account` cases - every account case outside the holdout - which took
the overlap from 30 to 51 and the unweighted kappa from 0.672 to **0.739**, 95%
interval [0.589, 0.879]. `docs/secondary-annotation-rules.md` is what was handed
to them, and it is worth keeping for the next sitting: the three files holding
the first annotator's answers are named as off limits, and so are the six
holdout `account` ids, which the id prompt accepts without warning and prints
the email for immediately.

Three things about that measurement must not be rounded off when it is quoted.

**The 51 cases are two purposive blocks, not a random sample**, so the figure
describes them rather than the dataset, and it is not comparable to the 0.672 it
replaced - selecting cases by category changes the marginals the chance
correction is computed from. The simulated ceiling makes the size of that effect
concrete: had the second annotator agreed on all 21, kappa would have read 0.850
with the whole interval above 0.60, a rise bought entirely by the selection
rather than by any new evidence about label quality.

**The disagreement has a direction, and that is the actual finding.** Of nine
disagreements, four are cases the primary called `account` and the second called
`technical`, with none reversed. One-directional disagreement is the shape of an
unclear rule boundary rather than of noise - and it is the same
account/technical seam `v4_auth_is_technical` broke eight cases on. Two
independent lines of evidence now point at one boundary in the label definition,
which is a stronger claim than either makes alone.

**The interval still straddles 0.60**, so this does not settle whether agreement
clears the conventional bar; it moves the ceiling on tier 1 and names where the
ground truth is softest.

The sitting also exposed three defects in how the tooling reports itself, all
fixed, and all of the same kind: output that described something other than what
happened.

**A stopped sitting claimed it had lost the work.** `--count N` appends each case
as it is confirmed, but Ctrl-C reached the top-level handler, which printed
"Interrupted. Nothing was written." - true of the case in progress and false of
the N-1 already on disk, which is the most alarming possible way to be wrong at
the moment somebody stops an hour of labelling. Stopping is now handled inside
the sitting loop, because only that loop knows how much survived: it reports
"Wrote M of N requested", names the file they went to, and exits 130. The
top-level handler now makes no claim about what was written at all, which is the
honest position from that distance - `run` commits its rows as they are produced
for the same reason a sitting appends as it confirms, so a blanket "nothing was
written" was wrong there too.

**Ctrl-D ended a sitting with a traceback.** It raises EOFError rather than
KeyboardInterrupt, and nothing caught it, so the other ordinary way out of a
prompt - the one `_ask_multiline` already accepts as a terminator - crashed in
the flow a second annotator spends an hour in. Both handlers now catch the pair.
Found by running a real sitting rather than by reading the code: the unit test
written first used KeyboardInterrupt, and passed.

**`_print_sections` was titled with the default path unconditionally**, so
`calibrate ... --report somewhere/else` printed `reports/calibration.json` - the
name of the committed record every threshold in this project derives from, which
is the one file a reader must not be falsely told was just rewritten. The title
is now the path actually written.

Each fix has a test that was checked against the old implementation by reverting
it: the first fails on the false message, the second on an uncaught EOFError, the
third on the wrong filename.

Human-human summary agreement is measured, and the judge is at human parity.
`summary_annotators` is a fifth section in `reports/calibration.json` and a fifth
instrument in the published panel, second in the order, directly under the judge
coefficient it exists to give a scale to. A judge at 0.573 is a different finding
depending on whether two people on the same summaries reach 0.9 or 0.6: the first
says the judge is the weak link and the rubric is worth rewriting, the second
says summary quality is irreducibly fuzzy at this rubric's edge and a rewrite
would be churn. Nothing else in the project can tell those apart, and a rubric
edit costs all 41 labels, which is why this measurement had to precede any
response to the judge figure.

Two people scoring the same 41 summaries blind agree at a quadratic-weighted
kappa of **0.636**, 95% interval [0.379, 0.848], against the judge's 0.573
[0.326, 0.784] on the same 41 items. The judge's point estimate is inside the
human interval and the intervals overlap almost entirely; raw agreement is 78.0%
human-human against 75.6% judge-human, and both are within one point on 97.6% of
pairs. So the rubric is not rewritten, and now for a second reason: the symmetric
confusion matrix said a rewrite had nothing to fix, and the human baseline says
there is no headroom above the judge to fix it toward. **Treat the rubric as
settled unless the judge matrix develops a consistent sign.**

Three things about that figure must not be rounded off when it is quoted.

**The human disagreement is one-directional and the judge's is not**, which is
why both landing near 0.6 does not mean they are the same kind of near-0.6. Eight
of nine human disagreements are the second labeller scoring lower - seven by one
point, five of those a 5 against a 4, and one by two - mean difference -0.195: a
scale offset at the 4/5 boundary. The
judge scatters symmetrically around the first labeller, five high and five low,
mean -0.024. A shared pass over the 4/5 boundary would raise the human ceiling
and would do nothing for the judge, so the parity claim is a statement about
today's rubric rather than about the best agreement two people could reach on it.

**The two sittings were not equally careful.** Excluding breaks, the first
labeller spent 41.5 seconds per summary and the second 18.1, below the 20-40 the
handed-out guide asked for. Time tracked email length in both sittings - r = 0.42
for the second labeller against 0.32 for the first - and the second labeller's
disagreements do not concentrate in the fastest items, 5 of 21 against 3 of 17,
so there is no visible carelessness to point at. It still means 0.636 is a floor
on what two equally careful people would reach, and the parity conclusion rests
on the weaker of the two available readings. A future sitting should be paced,
not just counted.

**The second labeller wrote no notes**, so nine disagreements exist as numbers
with reasoning on one side only. The seven one-point gaps are recoverable by
inspection, sitting at the known 4/5 boundary; the single two-point gap is not
recoverable without asking the person. `docs/summary-scoring-rules.md` asks for notes on hesitations
and that instruction needs to be louder, because the notes are the only thing
that makes a disagreement readable and they cannot be reconstructed later.

The interval straddles 0.60 exactly as the judge's and the annotators' do, so 41
items do not settle whether human agreement clears the conventional bar either.
What the measurement settles is the comparison, not the absolute level.

**The blocker was a dedup key, and it was invisible.** `append_human_label`
refused a second label for the same (case, summary) regardless of who wrote it,
and `pending_for_labelling` filtered on every label the same way. So a second
labeller opening `regressor label` would have been told every summary was already
done, and had they got past that, the append would have refused each score. The
human-human baseline was unreachable by construction, not merely unmeasured - and
nothing said so, because the single-labeller case these functions were written
for behaves identically. The key is now `(labeller, case, summary)`: two *people*
scoring one summary is the measurement, while one person scoring it twice is
still the double-count the original refusal was for.

`label` therefore asks who is labelling *before* computing what is pending, which
is a visible reordering of that command. It also prints how many labels the file
holds from other people without printing any of them - an anchored second opinion
measures how persuasive the first was, exactly as an anchored label measures how
persuasive the judge was.

**`calibrate judge` now names whose agreement it reports.** With two labellers on
file, pooling them would enter a double-labelled summary twice and weight it
against whichever summaries happen to be scored by both - quietly, since the
result would still look like a coefficient. It refuses without `--labeller` once
more than one person has labelled, and records `labeller_id` in the section.
Pairing in `calibrate summaries` is on the exact summary text under the same
rubric, for the reason `judge_section` already excludes cross-rubric labels: the
rubric defines the scale, so a cross-rubric pair measures the edit rather than the
disagreement.

Two things found while verifying this are worth keeping. Running `calibrate judge`
without `--run` re-measured the judge against the *pinned baseline* run, which
produced only 27 of the 41 labelled summaries, and wrote 0.538 over the committed
0.573 - the tool correctly reported the other 14 as stale, and the command was
still wrong. The session-5 warning about what selects a run for human labels
applies to the person typing it, not only to the code. Re-run as
`calibrate judge --run run_20261111T024128Z_a443e4 --labeller eugene`, it
reproduced 0.5732586068855084 and the identical confusion matrix, which is at
least an independent confirmation that the committed figure is a function of its
inputs. And `_print_sections` now prints the report path relative to the working
directory when it sits inside it: naming the real file made the common case an
absolute path long enough to wrap, which is harder to read than the hardcoded
title it replaced.

The locked holdout has been spent, deliberately and once, on 2026-12-11. Three
runs over the 24 cases for $0.065 total: `v1_baseline` twice with `--no-cache`
for two independent draws, and `v1_baseline_gpt41mini` once, because the
irreversible act is reading the cases rather than measuring a configuration on
them - once they are read, a second config over the same cases costs nothing
that has not already been spent.

**The pinned configuration scores 70.8% on the holdout against 86.5% on dev**,
17 of 24, and both independent draws returned the identical 17. So the 15.6-point
gap is not run-to-run noise; the measurement is stable and all the uncertainty is
in which 24 cases the id hash drew. Tier 2 came back at 4.778 on all three runs
over the 9 holdout cases that carry a reference summary, which is what nine
judged cases are worth: they could not separate three configurations.

**The gap is not statistically established, and that was predicted before
spending.** Fisher two-sided on 83/96 against 17/24 gives p = 0.1209. At n = 24
six one-directional flips is still the significance floor - a quarter of the
split - and `mde_mcnemar` returns no detectable effect at 80% power at every
discordant rate tried, the assumed 0.219 and the measured 0.135 and 0.010 alike.
The holdout produced the largest finding it could and still could not clear the
bar. That is the honest epitaph: **24 cases could never have confirmed a prompt
improvement**, so the resource was mis-sized for its stated job from the moment
it was drawn, and the arithmetic saying so is a more useful result than a
confirmation would have been.

**Composition does not explain the gap; checking it made the gap larger.** The
holdout is 42% `difficulty: hard` against dev's 23% - the split was stratified by
category and never by difficulty, and the id hash handed it 10 of the 32 hard
cases where 6.4 were expected, a plausible draw at hypergeometric P(X >= 10) =
0.058 rather than a designed property. But direct standardisation - dev's own
within-stratum rates applied to the holdout's mix - predicts 87.8%, slightly
*above* dev's actual 86.5%, so the mix-adjusted gap is -17.0 points, wider than
the crude -15.6. The holdout should have been easier than it was. The same holds
on the other axis: `acceptable_categories` is widened on 42% of holdout cases
against 23% of dev, and widening can only make a case easier to pass.

**What the gap localises to is the stratum that should be most reliable.** Easy
cases: dev 51/53 = 96%, holdout 8/11 = 73%, raw p = 0.0322 - but three strata
were tested, so the figure to quote is the Benjamini-Hochberg **q = 0.0965**, and
no stratum is a discovery at alpha = 0.05. Suggestive, not established. Quoting
the 0.0322 after testing three hypotheses is the exact move `slices.py` exists to
prevent, and it applies to analysis typed at a prompt as much as to the module.

The mechanism is therefore **not** dev-set familiarity. `v1_baseline` was
authored before any eval ran and was never tuned on dev, so there is no
re-reading for the holdout to expose. What is left is that the two splits are not
exchangeable in a way the `difficulty` annotation fails to capture - an
annotation that is single-annotator, never validated, and already known to select
the same 32 rows as the `ambiguous` slice by construction. "Easy" does less work
than its name implies.

**The migration looks better on unseen cases than on dev**, and still proves
nothing. `v1_baseline_gpt41mini` scores 20/24 = 83.3% against the pinned config's
70.8%, b = 2 newly broken and c = 5 newly fixed for +12.50 points, against
+1.04 points on dev. Seven discordant pairs clears the floor of six, but split
2/5 rather than one-directionally, so the exact test gives p = 0.4531.

Two consequences, and they are not the same size.

**Nothing about the gate changes.** Every number that does work here is a
difference between two runs over the same cases - the noise floor, both MDEs, the
sigma*sqrt(2) band, every PASS, WARN and BLOCK ever issued - and a level bias
cancels exactly in a paired comparison. No verdict was wrong and no threshold
moves. A non-dev run also gets its own `dataset_hash`, so none of these three
runs can be selected as a baseline for the 96-case gate or join its trend series.

**Every absolute claim is now suspect.** 86.5% is a dev-split number, and the one
time it was measured off-split it came back 70.8% twice. The true figure cannot
be narrowed past "somewhere between 51% and 85%" on this dataset. Where a
pass rate stands alone as the quality of the feature, it needs "on the dev split"
attached. The README has not been updated for this.

Two decisions recorded so they are not quietly reversed. **The holdout is not
folded into the dev set** to improve the composite figure - that would be
choosing a dataset by its score, the same family of mistake as re-running until a
baseline reads 87.5%, which is what `promote` exists to prevent. And **the 17
points are not chased**: re-stratifying the split or authoring enough cases to
settle it is weeks of human labelling for a number that changes no decision the
gate makes. It is recorded as a limitation and left there. The binding constraint
on this project is the size of the dataset, and this is the third independent
demonstration of it after the six-flip floor and the 13.2-point MDE.

The run ids are run_20261211T212150Z_706c29 and run_20261211T212202Z_feba15 for
the two pinned draws and run_20261211T212214Z_3cef1f for the migration. They live
in `.regressor/runs.db`, which is gitignored and per-machine, so these numbers
and not those rows are the durable record. **The holdout is retired. There is no
second spend, and nothing in this repository should be measured on those 24
cases again.**

A missing provider key now stops a run before anything happens, rather than
crashing. Found by cloning the public repository fresh and following the README
the way a stranger would: the first real command without a key ended in a raw
`openai.OpenAIError` traceback. Worse was the blank key, which is exactly what
`cp .env.example .env` produces - the SDK accepts an empty string, every case
then failed with a 401, and the run reported a provider outage and exited 3. The
output was technically right and named the wrong cause: a setup step read as
the provider's bad afternoon.

`get_client` now treats an unset, empty or whitespace key as missing and raises
`MissingCredentialsError`, which `main` reports in one line and maps to
`EXIT_INFRASTRUCTURE`. It is 3 rather than 1 because the measurement did not
happen, which is the same answer CI already gets from a fork pull request
withheld the secret. The check sits at client construction, before
`start_run`, so nothing is recorded; `--dry-run`, the tests and every command
that reads recorded runs never build a client and still need no key. The test
covers all three key states and was checked against the old implementation,
where it fails on the traceback and on the 401 path respectively.
