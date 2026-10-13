# regressor

CI/CD regression detection for an LLM-powered email classifier: re-runs the
feature against a human-authored golden dataset on every prompt or model
change, compares against the last known-good baseline, and fails the build and
alerts Slack before a quality regression reaches users.

See [CLAUDE.md](CLAUDE.md) for the design contract.

## Quickstart

```bash
uv sync
cp .env.example .env                   # then fill in your keys
git config core.hooksPath .githooks    # enable the secret-scanning pre-commit hook
uv run pytest
```

Status: golden dataset authored and locked. Graders, baseline comparison, the
run report and Slack alerting are not implemented yet.

## The golden dataset

120 support emails in `data/golden/dataset.jsonl`, each labelled with the
category a triage queue should route it to. 50 also carry a reference summary
for the judged tier.

| | | | |
|---|---|---|---|
| **category** | billing 31 | technical 35 | account 27 · general 27 |
| **difficulty** | easy 64 | medium 24 | hard 32 |
| **split** | dev 96 | holdout 24 | |
| **reference summary** | 50 of 120 | 9 of those in the holdout | |

### Provenance

Every case is `derived_from_public_corpus`. The situations come from the public
[Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)
dataset; the email text does not. Each case was selected by hand from a
keyword-filtered shortlist, reduced to a short note of the situation, the ask
and the tone, and then rewritten as an email from those notes with the original
tweet closed — because a tweet and a support email are different formats
(no subject line, `@handle` addressing, a 280-character ceiling, hashtags,
phrasing aimed at an audience rather than an inbox).

No raw corpus rows are committed. The intermediate files that hold them
(`shortlist.csv`, `keepers.csv`, `triage.html`) are gitignored.

The authoring sheets are kept in `docs/` as the audit trail: what was written,
what was labelled, and in what order.

### How the splits were drawn

Both the holdout and the judged subset are drawn by hashing the case id with a
fixed salt, so they are reproducible from the code alone — there is no random
seed to lose and no ordering to preserve. `tools/build_golden.py` and
`tools/pick_summaries.py` regenerate identical output from the same sheets.

The **holdout** is 20%, stratified by category, with the rounding remainder
allocated by largest fraction (6 billing / 7 technical / 6 account / 5 general).
Splits were assigned in bulk *after* authoring finished, never case by case
while writing, so no case landed in the holdout because of how it felt to write.

The **judged subset** is 50 cases, stratified by split and by email length.
Split, because a holdout with no reference summaries cannot answer anything
about tier 2. Length, because a one-sentence summary of a 290-word email has to
choose which of several asks is the real one and a 25-word email does not;
drawing without regard to length would have filled the judged set with short
cases, which are 70% of the data.

### Labelling procedure

Labels were assigned from the **email text alone**. The labelling sheet showed
only subject and body — not the situation notes the email was written from, not
the keyword-filter's category guess, and not the author's own earlier opinion
about the category. Row order was shuffled so no run of same-category cases
could prime the next judgement.

That blindness caught a case whose intended label (`account`) was not derivable
from its email at all — an unlearnable label that would have read as a
permanent model failure in every run. It was relabelled to what the email
supports.

`acceptable_categories` is widened on 32 cases where a second routing is
genuinely defensible, so the model is not scored wrong for being reasonable.

### What this dataset can and cannot detect

McNemar's test turns on the number of **discordant pairs** — cases where two
prompts disagree — not on dataset size directly. On 96 dev cases, the minimum
breakage that can reach p < 0.05 at all:

| cases also fixed | cases broken | pairs | p | % of dev |
|---|---|---|---|---|
| 0 | 6 | 6 | 0.031 | 6% |
| 1 | 8 | 9 | 0.039 | 9% |
| 2 | 10 | 12 | 0.039 | 12% |

So a prompt change that breaks a whole category is detectable; one that quietly
degrades 3% of cases is not. At 300 cases the first row would read 2%.

Those are thresholds for reaching significance at all, **not** an 80%-power
MDE — the real MDE is higher and is measured against observed accuracy and the
noise floor rather than asserted here.

### Known limitations

- **Single annotator.** Inter-annotator agreement was not measured.
  `data/golden/annotations_secondary.jsonl` is the file for it and is empty.
- **One author's prose.** The situations are 120 different real people's; the
  sentences are one person's. Register and vocabulary are less varied than a
  real support inbox.
- **Bimodal length.** 84 cases run 16–46 words and 36 run 128–297. Nothing
  falls in between, so the length slice compares two clusters rather than a
  gradient: it can show *that* long inputs hurt, not where degradation starts.
- **`difficulty: hard` and the `ambiguous` slice select identical rows** (32 of
  them), by construction — `hard` was defined as "a second category is
  defensible". They are one hypothesis, not two, and must not both go through
  the same multiple-comparison correction.
- **Difficulty is unevenly spread across categories** — 39% of billing cases
  are hard against 15% of general — so per-category accuracy is confounded with
  difficulty and the two cannot be separated at n≈30 per category. Difficulty
  is *not* confounded with length (26% hard among short cases, 25% among long),
  so a length finding is interpretable.
- **The `uninformative_subject` slice is underpowered**: 10 cases, ~8 in dev. It
  is reported, not concluded from.
- **`typos` and `sarcastic` are registered slice tags with 0 cases.** Both need
  a per-case judgement that was not made.
- **English only, customer-side only.** Two subject lines contain non-English
  words (one Chinese, one Portuguese), kept deliberately; they also serve as an
  encoding canary for the JSONL writer.

### Reproducing it

```bash
python tools/build_golden.py "docs/pass3-labels.csv"      # emails + labels -> dataset.jsonl
python tools/merge_summaries.py "docs/pass3-summaries.csv" # adds the 50 reference summaries
regressor dataset validate
```
