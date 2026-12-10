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

Status: complete and running in CI. The dataset is authored and locked, the
instruments are calibrated, a candidate run is compared against a pinned
baseline and gated on the result — on pull requests and on every push to main
— a confirmed regression is posted to Slack, and the full report is published
to GitHub Pages. The gate explains itself five ways — the terminal, JSON, a
pull request comment, a Block Kit message and a static HTML page — all
rendered from one document, so no two of them can disagree about what
happened.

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

- **Effectively single-annotator.** A second annotator has since labelled 30
  of the 120 cases (κ = 0.672, see below), but the overlap contains no
  `account` cases at all, so that category's ground truth is unverified. The
  other 90 cases rest on one person's judgement.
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

## Calibrating the instruments

A threshold is only defensible if the apparatus that produced the number has
itself been measured. Four commands do that, and all four merge into
`reports/calibration.json` — the one generated file that is committed, because
it records properties of the instruments rather than the outcome of any
particular run.

```bash
uv run regressor label                     # score summaries by hand, judge hidden
uv run regressor calibrate judge           # judge vs. human, on summary quality
uv run regressor calibrate annotators      # human vs. human, on category
uv run regressor calibrate noise-floor --prompt v1_baseline --runs 10 --budget-usd 1.50
uv run regressor calibrate mde
```

| instrument | measured | |
|---|---|---|
| **judge vs. human** | quadratic κ **0.573**, 95% CI [0.326, 0.784] | n=41 · 75.6% exact · 97.6% within one point |
| **annotator vs. annotator** | κ **0.672**, 95% CI [0.394, 0.893] | n=30 · 83.3% raw · category only |
| **tier-1 noise floor** | 86.9% ± 0.7%, span **2.1 pp** | 10 repeats, cache forced off |
| **tier-2 noise floor** | 4.51 / 5 ± 0.04, span **0.12** | same repeats, 41 judged cases |
| **tier-1 MDE** | **13.2 pp** (≈ 12.7 of 96 cases) | exact McNemar, α 0.05, power 80% |
| **tier-2 MDE** | **0.314** rubric points | paired bootstrap, judge drift included |

Kappa is quadratic-weighted for the judge, because a 1–5 rubric score is
ordinal and being one point out is not the same mistake as being four out, and
unweighted for the annotators, because categories are nominal. The
Landis & Koch bands the commands print are a reporting convention, not a
decision rule. The ten judged repeats cost $0.91.

### Why κ = 0.573 did not trigger a rubric rewrite

The plan pre-committed to revising the judge rubric if quadratic-weighted kappa
came in under 0.60. It came in at 0.573. The rubric was left alone, and the
reasoning is recorded here because the decision is worth more than the
coefficient.

**The disagreement is symmetric.** Five summaries were scored higher by the
judge and five lower, the mean difference is −0.02 points, 40 of 41 agree
within one point, and the single exception (`gold_0029`) is off by two. Kappa
cannot distinguish a judge that reads the scale differently from the labeller —
a rubric problem, and fixable by rewriting the rubric — from one that scatters
evenly around the labeller, which is noise and is not fixable that way. The
confusion matrix can, and it says noise. That is why the matrix is recorded
alongside the coefficient rather than summarised into it.

**The coefficient is also mechanically depressed.** Kappa divides observed
disagreement by what chance would produce *given the observed marginals*, and
almost every score sits in two adjacent categories: the labeller put 39 of 41
in {4, 5} and the judge 38. Expected disagreement is therefore only 0.046, so
an observed 0.0198 reads as 0.573 — the same data that is 75.6%
exact and 97.6% within one point. This is the documented "high agreement, low
kappa" paradox (Feinstein & Cicchetti, 1990): it is what a restricted score
range does to the statistic. The summaries were uniformly good, which is not
the same as the judge being unreliable.

**And a rewrite is not free.** The rubric text and the response schema are
hashed into the judge cache key and stored on every human label, so editing the
rubric is a deliberate tier-2 baseline reset that also invalidates all 41
labels. Paying that to correct a bias the matrix says is absent is not a trade
worth making.

### Three repeats understated the noise floor by half

The first noise floor used three repeats and reported a tier-1 span of 1.0
percentage points, traced to a single case (`gold_0031`) changing category
between otherwise identical runs. Ten repeats report **2.1 points**, and a
second case (`gold_0008`) that three draws never caught. The dev pass rate
ranges over 82, 83 and 84 of 96 with nothing changed at all — same prompt, same
pinned snapshot, temperature 0.

Greedy decoding is not bit-stable at the provider, and three repeats do not
reach the tail of a distribution this narrow. Both facts matter for the same
reason: a system built on the assumption that tier 1 is reproducible would
report its first regression on its own noise, and one calibrated on three
repeats would set a threshold at half the floor's real width.

Tier 2 has a floor for the first time here, and it is small: the judge's
run-to-run standard deviation is **0.038** rubric points. The judge is far more
consistent with itself than with a person, whose disagreement with it is 0.563
points RMS. Folding that drift into the paired bootstrap moved the tier-2 MDE
from 0.276 to 0.314 points — the difference between a figure that counts case
sampling only and one that counts the instrument too.

`calibrate noise-floor` is the one command here meant to spend money on work it
has already done. A replayed response is identical by construction, so a cached
repeat would report a floor of exactly zero and license a threshold of any
size; calibration runs therefore neither read nor write either cache.

### What these numbers cannot tell you

- **The judge interval straddles its own decision point.** [0.326, 0.784]
  contains 0.60, so 41 labels cannot settle whether the agreement clears the
  conventional bar. 0.573 is the point estimate, not a verdict.
- **There is no human-human baseline on summary quality.** The 0.672 above is
  category agreement. Nobody has measured how well two people agree on a 1–5
  summary score for this data, so it is unknown whether 0.573 sits below human
  parity or at it — the single most useful thing left to measure, and it costs
  only a second labeller's time.
- **The annotator overlap is not a sample.** `add --secondary` offers case ids
  in order, so the 30 annotated cases are the contiguous block
  `gold_0002`–`gold_0031`: 21 billing, 5 technical, 4 general, and no `account`
  cases. κ = 0.672 is therefore mostly a statement about billing.
- **The tier-1 MDE rests on an assumed discordant rate.** 13.2 points assumes
  2p(1−p) = 0.219, which describes an unrelated system rather than the next
  revision of this prompt — two revisions of one prompt fail on mostly the same
  cases. Measured between two identical runs the rate is 0.007, which correctly
  says identical runs are indistinguishable. The truth for a real prompt edit
  lies between and is unknowable until the edit exists, so a comparison must
  measure the rate from the actual pair of runs rather than inherit this
  assumption. What holds regardless: fewer than six one-directional flips
  cannot reach significance at any n.

## Detecting regressions

```bash
uv run regressor promote <run_id>        # pin a baseline, deliberately
uv run regressor policy                  # the thresholds, and where they came from
uv run regressor compare <run_id>        # structured diff; exits 1 on BLOCK
uv run regressor compare <run_id> --json # the same diff as one document
```

A comparison is **paired on example id** — the same emails on both sides, so
the fact that some emails are simply harder cancels instead of being charged to
the change under test. That pairing is what lets 96 cases see anything at all.
The two tiers are reported separately in their own units and never combined:
percentage points of pass rate for the category tier via the exact McNemar test
(switching to a continuity-corrected chi-square at 25 discordant pairs or
more), and
rubric points for the summary tier via a 10,000-resample paired bootstrap.

Both tiers report an **effect beside the p-value**, never one alone. A
significant result smaller than the instrument's own noise floor is not a
finding; a large effect at p = 0.4 on six flipped cases is not one either. Each
failure looks like success if only half the pair is printed.

### The verdict, and where its thresholds come from

`compare` ends in PASS, WARN or BLOCK and exits 1 only on BLOCK. The thresholds
are not chosen — they are derived from the measured noise floor, and the
derivation is written out in `policy.py`:

> `calibrate noise-floor` gives σ, the run-to-run standard deviation of **one**
> run. A comparison subtracts two runs, each carrying that movement
> independently, so the difference has standard deviation **σ√2**. The band is
> the larger of the two-sided 95% bound on that difference and the directly
> observed span.

Dropping the `√2` would understate the band by 29% and put the block threshold
*inside* the noise. On the measured calibration the two estimates agree, which
checks both: tier 1's bound is 0.0202 against an observed span of 0.0208.

**A drop at or inside the measured floor can never produce BLOCK** — enforced
at decision time, not just in the defaults. The test for it is adversarial: the
config sets `block_drop` to zero and turns off the significance requirement,
and the verdict must still come back WARN. Thresholds are configurable; the
measured floor is not.

WARN and BLOCK are separated by **significance**, not by a second larger
number. Nothing measured here supports "serious at two floors, tolerable at one
and a half". The consequence is worth knowing: on 96 cases BLOCK needs at least
six one-directional flips, so a five-case regression warns and never blocks.
The fix for that is more cases, not a lower threshold.

### What the diff shows

Four sections, in reading order: the verdict; per-tier statistics with the
discordant counts `b` and `c` given explicitly; a per-slice table with
Benjamini-Hochberg q-values across slices; and the cases that actually moved,
with both outputs side by side. That last section is the one a reviewer acts
on — every section above it is an aggregate, and "tier 1 fell 8.3 points" says
nothing about *which* emails stopped working. Fixes are shown beside breaks,
because a change that repairs six cases and breaks six has a flat pass rate and
is not neutral: it swapped which inputs work.

The baseline is a **pinned run id** in `data/baseline.json`, moved only by
`regressor promote`. Nothing advances it automatically, and a test greps the
package to keep it that way. A gate that advanced its own baseline on a green
build would ratchet: each run becomes what the next is measured against, so a
sequence of changes each one case worse than the last passes every individual
check and arrives anywhere at all.

### The statistics are validated by simulation

Hand-computed tables prove a formula was transcribed correctly. They cannot
catch a test that is correctly implemented and wrong for the job — one whose
real false-positive rate is 20%, or whose minimum detectable effect is out by a
factor of two. So `tests/test_recovery.py` plants a known truth in synthetic
data and asserts the pipeline recovers it. Seeded, so every figure is
deterministic:

| property | measured | expected |
|---|---|---|
| McNemar rejection under the null, at the *assumed* ψ = 0.219 | 3.5% | ≤ 5% |
| McNemar rejection under the null, at the *measured* ψ = 0.0069 | **0 of 800** | ≈ 0 |
| Power at the stated tier-1 MDE | **77.3%** | 80% |
| Power at half the MDE | 22.5% | — |
| Paired bootstrap 95% interval coverage | 94.5% | 95% |
| Benjamini-Hochberg realised false discovery proportion | 4.3% | ≤ 5% |
| Cohen's κ, identical raters | 1.000 | 1.0 |
| Cohen's κ, independent raters (26% raw agreement) | +0.002 | ≈ 0 |

The second row is the central claim, tested rather than asserted: at the
discordant rate two identical runs of this prompt actually showed, the test
reports a regression **zero times in 800 simulated comparisons**.

The third row is a real discrepancy, recorded rather than smoothed over. The
MDE formula solves a normal-approximation relation while the test quoted beside
it is the exact binomial, which is conservative on discrete data, so **the
stated MDE is mildly optimistic** — a change exactly at it is caught 77% of
the time, not 80%.

Mutation testing found two gaps in those tests, which is the reason to do it.
Deleting the monotonicity step from Benjamini-Hochberg broke nothing, because
the function had no direct unit test at all; and the coverage test passed with
the pairing deliberately broken, because its baseline was a constant and
resampling a constant independently changes nothing. Both are fixed, and both
mutations now fail.

### Limitations of the gate

- **Tier-2 slice analysis is not possible on this dataset.** Nine of eleven
  tier-2 slices sit under 20 paired cases, because only 41 of 96 dev cases
  carry a reference summary. A summary-quality regression *inside a slice*
  cannot be detected here.
- **The pinned baseline is not reachable from a fresh checkout.**
  `data/baseline.json` is committed and the run log is gitignored, so CI has
  the pointer and none of the runs. The error says which configuration to
  re-run, but the workflow still needs an answer.
- **Below six one-directional flips nothing is significant at any n**, so a
  change that quietly degrades 3% of inputs is invisible to the category tier.
- **A `--samples N` run cannot be compared.** Repeated samples of one email are
  repeated measurements of one case, not independent pairs; collapsing them is
  a modelling decision with more than one right answer, so it is refused rather
  than made silently.

## Running it in CI

Three workflows. All of them take the key from repository secrets, cancel
in-progress runs on the same ref, and pass `--budget-usd`.

| workflow | trigger | what it measures | cost |
|---|---|---|---|
| `pr-smoke` | PRs touching `prompts/**` or `src/**` | tier 1 only, no judge. Posts the comparison as a PR comment | $0.025 measured |
| `main-eval` | push to `main` | both tiers, judged. Uploads the run log and an HTML report, and alerts Slack on a confirmed regression. **A BLOCK fails the job** | ~$0.18 |
| `nightly` | manual (`workflow_dispatch`) | 5 samples for variance, plus a fresh noise floor checked against the committed one | ~$1.40, estimated — never run |
| `gh-pages` | after `main eval` | nothing — publishes the report that run already produced | free |

`nightly` is deliberately not scheduled. Its `schedule` trigger is commented
out, because it is the expensive one and a schedule nobody switched on
deliberately is a standing charge nobody agreed to.

### The baseline problem CI has to solve

`data/baseline.json` is committed and `.regressor/runs.db` is gitignored, so a
CI runner has the pinned run id and none of the runs. What survives a fresh
checkout is the *configuration*, so `regressor run --from-baseline` re-runs it
— and refuses if the prompt no longer hashes to what was promoted. Without that
check, editing a prompt and forgetting to re-promote would leave CI reporting a
regression measured against a different prompt, which is worse than no
measurement.

The workflows recover that prompt from the commit the pointer names, not from
the pull request's tree. A PR that edits the prompt in place would otherwise be
compared against itself.

The two jobs resolve the *candidate* differently, and the difference is the
point. `pr-smoke` takes it from the PR diff, so a new `v2_*.yaml` is measured
rather than ignored — the first version hardcoded the pinned id and would have
compared a new prompt against itself, reporting "nothing changed". `main-eval`
uses the pinned id on purpose: `main` is production, production is whatever is
pinned, and a prompt that has landed without being promoted is not running
anywhere. That makes `main-eval` a drift monitor — two independent draws of one
configuration, which is exactly what the σ√2 threshold was derived for — and
it is why its candidate runs `--no-cache`. Served from the baseline's cache it
could only ever detect a change in the graders, never the provider moving
underneath.

Two changed prompts in one PR is refused rather than guessed at. A delta can be
attributed to one change at a time; picking one of two silently would hand back
a number nobody could attribute to either.

### An outage is not a regression

The exit code says which:

| code | meaning | what CI does |
|---|---|---|
| 0 | measured, nothing blocked | continue |
| 1 | a regression past a measured threshold | fail the build — this is a finding |
| 2 | usage error | pass through |
| 3 | **the measurement did not happen** | error the job, distinctly |

Code 3 exists because of how this harness scores a failed call. A call that
never completes leaves the case with no response, and a case with no response
fails *every* deterministic grader — `parse_valid` to zero, `category_match` to
zero. So a provider outage does not look like a dip; it looks like a total
quality collapse, the most alarming shape a non-finding can take. Sharing a
code with a real regression would send someone to read a diff that explains
nothing, and would write a provider's bad afternoon into this project's history
as a quality event. A budget abort takes the same code: an aborted run graded a
subset, so its aggregates describe a different evaluation rather than a worse
one.

"Fail open" here means open on the *quality question* — an outage never
produces a regression verdict. It does not mean the job goes green. A build
that cannot measure is not a build that passed.
`.github/exit-triage.sh` holds that reasoning and the mapping.

### It has caught a real one

The first pull request to change the prompt was an attempt to fix a measured
failure mode: of the twelve tier-1 misses on the dev split, nine predicted
`general`, so the instruction was edited to say `general` is the residual
category. `pr-smoke` finished in **51 seconds** and reported:

```
⚠️ WARN
tier 1  category_match  96  87.5% → 83.3%  −4.17pp (−4 cases)  p=0.1250
        outside the measured noise floor
```

It made things worse, and three of the four newly broken cases flipped *to*
`general` — the opposite of the intent. WARN rather than BLOCK is the design
working: the effect is outside the 2.08pp noise floor so it is not instrument
noise, but four one-directional flips is below the six needed to reach
significance at any n, so the test cannot distinguish it from zero. The gate
says "something moved and I cannot prove it", which is the honest answer, and
names the four emails so the next attempt starts from evidence.

## Alerting

`regressor alert` is the only output that interrupts somebody, so most of it
is about not sending. It reads the document `compare --json-out` wrote — the
same document the pull request comment and the HTML report are rendered from,
so no two renderings can disagree about what happened.

**It fires on BLOCK, or on a WARN that two consecutive runs both produced.**
That rule is the WARN above. A single WARN is one draw of a noisy instrument:
tier 1 spans 2.1 points over ten repeats of an unchanged prompt, so a WARN a
little outside that is what an unlucky pair of runs looks like. The cheapest
evidence that it is not is the same finding surviving an independent repeat.
BLOCK needs no second run, because the policy has already certified the drop
as outside the measured floor *and* distinguishable from zero — an alerter
that asked for a repeat would mean the gate and the alert disagreed about
whether the build should have failed.

A WARN that rests only on a caveat — a changed rubric, a widened dataset —
never alerts, however many times it repeats. It is a statement about how to
read the comparison, not evidence that quality fell, and there is no effect to
confirm.

**Deduplication keys on identity, not on value.** The fingerprint is
`(scope, direction, magnitude bucket)`, where the bucket is a multiple of the
measured noise floor and the bands double in width:

```
tier1:category_match|drop|2-4x      # the -4.17pp WARN above
slice:short:tier1|drop|4-8x
```

Raw effect sizes would never match. The same regression re-measured moves by
up to a floor on its own, so a value-keyed fingerprint would look new on every
run and suppress nothing — which is how a channel gets muted. Bands that
double mean a regression has to actually grow before it is allowed to
interrupt again, and the test for that is in `tests/test_alerts.py`.

Every evaluation is appended to `.regressor/alerts.jsonl`, including the ones
that sent nothing and why:

```
$ uv run regressor alert --history
1 evaluation(s) .regressor/alerts.jsonl

2026-12-10T04:59:20+00:00  held_inside_instrument  WARN  run_20261209T160402Z_7bc3cb
  WARN, but no finding is distinguishable from the instrument:
  tier2:summary_quality -0.0244 (at or inside the measured noise floor)
```

That one is real, and it is the alerter refusing to send on two deliberately
identical runs: the verdict was WARN because neither run changed anything, and
the only thing that moved was the judge, by less than its own measured drift.

"Why didn't I get an alert?" is the question an alerter has to be able to
answer about itself. That file is also the state the two-consecutive-runs rule
reads, which is why `main-eval` carries it between runs in the Actions cache —
and why a cache miss is survivable: no history means a WARN reads as a first
sighting and holds, which is the quiet direction to fail.

One number in here is a convention rather than a measurement, and it is worth
saying so: the 24-hour suppression window. Nothing in this project measures
how long a regression stays interesting, so unlike every threshold in
`policy.json` that figure cannot be defended by pointing at a calibration.
That is exactly why it is configurable, and why every suppression it causes is
written down.

The message carries the verdict, both tiers with their intervals, the slices
that survived the correction with their q-values, and the three worst flipped
cases inline — truncated input, both outputs, both judged scores, the judge's
reason — because an aggregate cannot be acted on. `--dry-run` prints the whole
Block Kit payload and posts nothing.

The webhook is read from `$SLACK_WEBHOOK_URL` and nowhere else. There is
deliberately no `--webhook` flag — a credential in a flag lands in shell
history, in a CI log's command echo and in the process table — and a test
greps the package to keep it that way. Nothing raised from the alerter carries
the URL either: `httpx` puts the request URL in the string form of most of its
exceptions, so every failure is re-raised with a message the module composed
itself and with the exception chain dropped.

### It has fired

Proven end to end, not just in mocked tests. A deliberately broken prompt —
written into a scratch directory rather than `prompts/`, because it is not a
revision anybody would ship — inverted the category rules so that almost
everything routes to `general`, the failure mode v1_baseline already leaned
toward. Tier 1 only, 96 dev cases, **$0.0076**:

```
🛑 BLOCK · regression detector
tier 1  category_match  n=96  87.5% → 61.5%  -26.04pp (-25 cases)
        b=26 broken / c=1 fixed  p=0.0000  outside the 2.08pp floor

Per slice
category:technical:tier1   -42.86pp  q=0.0020  n=28
category:account:tier1     -33.33pp  q=0.0375  n=21
difficulty:easy:tier1      -30.19pp  q=0.0002  n=53
slice:short:tier1          -28.79pp  q=0.0000  n=66
```

Slack returned `ok`. Running the same command again posted nothing and
recorded `suppressed_duplicate`: seven fingerprints, all of them already said
inside the 24-hour window.

That exercise also caught a units bug that no test covered. The per-slice
effect carried `delta_pass_rate` — a proportion — under the label `percentage
points of pass rate`, so a slice that fell 33 points reported `-0.3333
percentage points`: wrong by a factor of a hundred, in the direction that
makes a severe regression look negligible. The label was what was wrong, since
every stored document and every threshold comparison already used the
proportion, and `tests/test_slices.py` now pins the label to the unit the
policy derives its tier-1 thresholds in.

## The published report

One self-contained HTML page, rendered from a Jinja2 template and published to
GitHub Pages after every push to `main`. No CDN, no font, no stylesheet, no
script, and the trend chart is inline SVG rather than a charting library — the
page is opened from a filesystem or a static host long after the build, which
is when a network dependency renders differently or not at all.

**The calibration panel is above the results.** This is the one layout
decision worth arguing about, and it is not decoration. A page that led with
87.5% invites a reader to compare it with some other project's 91% and
conclude something; the only honest reading of a pass rate here is against
this dataset's own noise floor, its own minimum detectable effect, and a judge
that agrees with a human at κ = 0.573. Those four numbers decide what every
figure below them is allowed to mean, so the page makes you read them first.

An instrument nobody has measured says so, and names the command that would
fix it:

```
Judge vs. human        0.5733     95% CI [0.326, 0.784]   quadratic kappa · n=41
Annotator vs. annotator 0.6718    95% CI [0.394, 0.893]   unweighted kappa · n=30
Tier-1 noise floor     2.08pp     span over 10 repeats, sd 0.0073
Tier-2 MDE             0.3137     smallest change detectable at 80% power
```

Then the run metadata — both model snapshots, the prompt hash, the rubric
hash, the dataset hash, the git sha, with every field that differs between the
two runs in bold, because a delta can only be attributed to one variable at a
time and more than one bold row is itself a caveat on everything below it.
Then the verdict, the per-tier statistics, the trend, the per-slice table with
its FDR-corrected q-values, and last the changed cases with both outputs and
the judge's reasoning.

### The band is the point of the chart

The trend plots tier-1 pass rate over the last 30 runs, with the measured
noise floor as a shaded band around the **baseline's** pass rate — not around
zero, and not around the latest run. A point inside the band is a run this
instrument cannot distinguish from what is pinned, which is the question a
reader of a trend line is actually asking. A plain line would invite them to
read a one-case wiggle as a decline, and on this dataset a one-case wiggle is
exactly what two identical runs produce.

The y-axis is scaled to the data rather than to 0–100%: a fixed axis flattens
a 2-point band and a 4-point regression into the same invisible wobble, which
is the one distinction the chart exists to make. Only completed `kind=eval`
runs over a single `dataset_hash` are plotted, so a noise-floor repeat cannot
make the line part picture of the prompt and part picture of the instrument.

Two CI consequences came out of building it. The run log is per-machine and
gitignored, so a fresh checkout has two runs and the published chart would
have been permanently empty — `main-eval` now carries `.regressor/runs.db`
between runs in the Actions cache. That is only sound because **both** sides
now pass `--no-cache`: a restored log brings the response cache with it, and a
baseline served from cache would replay stored answers instead of drawing
independently, which is precisely what the σ√2 threshold assumes it does not
do. Before this, the baseline side was independent only because the log
happened to be empty in CI — an assumption nobody had written down.

### Publishing measures nothing

`gh-pages.yml` runs after `main eval` and publishes the page that run already
produced, downloaded from its own artifact. Re-rendering there would spend
$0.18 to report on a *different* pair of runs from the one the gate decided
on, so the published page would disagree with the build that passed or failed.
A report is a rendering of a measurement, never a second measurement.

It publishes to the `gh-pages` branch rather than through the Pages deployment
action because a branch is readable: what is published is a commit you can
diff and revert, the same reason `data/baseline.json` and `policy.json` are
committed files rather than derived state.
