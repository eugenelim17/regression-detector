# regressor

A CI/CD regression detector for an LLM email classifier. Every prompt or model
change re-runs a human-authored golden set, compares the result against a
pinned baseline with a paired statistical test, and fails the build only when
the change is larger than the instrument's own measured noise. The thresholds
are derived from that measurement rather than chosen, which is the only reason
a red build here identifies a cause.

Live report, republished on every push to `main`:
**https://eugenelim17.github.io/regression-detector/**

The design contract is [CLAUDE.md](CLAUDE.md). Every figure below comes from
[reports/calibration.json](reports/calibration.json) or from a run recorded in
the store; the run ids are quoted so each one can be re-derived.

---

## Instrument reliability

Five properties of the measuring apparatus, measured before any result was
trusted. The published report puts them above its own results for the same
reason they come first here: a pass rate read without them is a number anyone
can draw a conclusion from and nobody can defend.

| instrument | value | 95% CI | n |
|---|---|---|---|
| Judge vs. human | κ = 0.573 quadratic-weighted | [0.326, 0.784] | 41 labels |
| Human vs. human (summaries) | κ = 0.636 quadratic-weighted | [0.379, 0.848] | 41 summaries |
| Annotator vs. annotator | κ = 0.739 unweighted | [0.589, 0.879] | 51 cases |
| Tier-1 noise floor | 2.08pp span, sd 0.73pp | — | 10 repeats |
| Tier-2 noise floor | 0.122 points, sd 0.038 | — | 10 repeats |
| Tier-1 MDE | 13.21pp (12.7 cases) | — | 96 cases |
| Tier-2 MDE | 0.314 rubric points | — | 41 cases |

The judge agrees with a human labeller at κ = 0.573 over 41 blind labels: 31
exact matches, 5 cases scored higher by the judge, 5 lower, mean difference
−0.024, and 97.6% of pairs within one point. That scatter is symmetric, which
is why the rubric was not rewritten when the coefficient landed under the 0.60
the plan had pre-committed to. A consistent sign would be a rubric problem — the
judge reading the scale differently — while a symmetric spread is noise, and the
two have different fixes. Both raters also concentrated their scores in {4, 5},
which depresses κ mechanically by shrinking the chance baseline. Revisiting the
rubric is reserved for a matrix with a consistent sign, not a coefficient that
looks low.

The noise floor was measured by running one unchanged prompt ten times with the
response cache forced off, which is the one place in this project that
deliberately pays for work it has already done: a replayed response is identical
by construction, so a cached repeat would report a floor of exactly zero and
license a threshold of any size. Tier 1 moved between 85.42% and 87.50% with
nothing changed at all. Tier 2 moved between 4.439 and 4.561. `parse_valid` was
100.0% on all ten repeats, sd 0.

That floor has been re-measured once since, independently: the `nightly`
workflow ran ten fresh repeats on a CI runner for $0.9076 and reported a
`category_match` mean of 0.86771 against the committed 5th-95th percentile band
of 0.8542-0.8750, and a span of 0.02083 - the committed span to five decimal
places. Tier 2 came back with a mean of 4.46585 inside the committed band and a
span of 0.09756, narrower than the committed 0.12195, which is why the larger
committed value is kept: a span is a minimum rather than an estimate, and ten
repeats do not reach the tail. Nothing was overwritten. A job that silently
refreshed the committed floor would move every derived threshold with no diff
for anyone to read.

The same run measured within-run variance that the floor cannot see, by
evaluating the pinned configuration at five samples per case: 87.1% over 480
case-samples for tier 1, and 4.45 over 205 judged samples for tier 2.

### What this system cannot detect

Stated plainly, because it is the most important limitation here and it is not
small.

**A one-directional tier-1 regression affecting five or fewer of the 96 dev
cases can never be called significant, at any sample size.** The exact McNemar
test on b discordant pairs in one direction gives p = 2⁻ᵇ; at b = 5 that is
0.0625, which does not clear α = 0.05. Six is the floor. A change that quietly
breaks 5.2% of inputs is therefore invisible to this gate no matter how long it
runs, and the second case study below is a measured instance of exactly that.

**The stored tier-1 MDE of 13.21pp is not what the system achieves in
practice.** It assumes a discordant rate of 0.219 — what an unrelated system
would show — because the real rate cannot be known before the change exists.
The comparison re-derives it from the pair of runs in hand, and measured from
real pairs it is lower:

| comparison | discordant rate | tier-1 MDE from that pair |
|---|---|---|
| model migration (case study 1) | 0.135 (13 of 96) | 10.39pp |
| wide prompt edit | 0.094 (9 of 96) | 8.65pp |
| narrow prompt edit (case study 2) | 0.021 (2 of 96) | no effect detectable at n = 96 |

**Tier-2 slice analysis is not possible on this dataset at all.** Only 41 of the
96 dev cases carry a reference summary, so 9 of 11 tier-2 slices sit under 20
paired cases. A summary-quality regression confined to one cohort cannot be
detected here.

**Agreement was measured on two purposive blocks, not a random sample.** The
second annotator labelled `gold_0002`–`gold_0031` in order, then the 21
dev-split `account` cases, none of which fell in that range. Neither block is a
random draw, so κ = 0.739 describes those 51 cases rather than the dataset as a
whole, and it is not comparable to the κ = 0.672 the first block produced on its
own — adding cases selected by category changes the marginals the chance
correction is computed from.

The disagreement is not spread evenly, which is the more useful finding. Of the
nine disagreements, **four are cases the first annotator called `account` and the
second called `technical`, with none in the reverse direction.** A one-directional
disagreement is the shape of an unclear rule boundary rather than of noise, and
it is the same account/technical seam that `v4_auth_is_technical` broke eight
cases on below. The 95% interval still straddles 0.60, so 51 cases cannot settle
whether agreement clears the conventional bar.

The figure is category agreement only, and the six `account` cases in the holdout
are deliberately still unlabelled by the second annotator, since a second reading
spends the holdout exactly as a first one does.

**The judge's 0.573 now has a scale to be read against, and it reads as human
parity.** Two people scoring the same 41 summaries independently agree at a
quadratic-weighted κ of 0.636, 95% interval [0.379, 0.848]. The judge's 0.573
sits inside that interval and the two intervals overlap almost entirely; raw
agreement is 78.0% between the two people and 75.6% between judge and person,
and both are within one point on 97.6% of pairs. The gap between a judge and a
human on this task is about one case in forty-one.

That settles a question this project could not otherwise answer. Had the two
people reached 0.9, the judge would have been the weak link and the rubric worth
rewriting; at 0.636 the honest reading is that summary quality is irreducibly
fuzzy at this rubric's edge and a rewrite would be churn — which is the same
conclusion the symmetric confusion matrix supported, now with independent
evidence behind it. A rubric edit invalidates all 41 labels and resets the
tier-2 baseline, so it is not a free response to a coefficient that looks low.

Two things about the human figure must not be rounded off when it is quoted.
**The disagreement is one-directional**: of nine disagreements, eight are the
second labeller scoring lower — seven by one point, five of those a 5 against a
4, and one by two — mean difference −0.195. That is a scale offset at the 4/5 boundary rather than noise, so 0.636 is
depressed by something a shared pass over that boundary would reduce, while the
judge's 0.573 is depressed by symmetric scatter, which calibrating two people
against each other would not touch. Both land near 0.6 for different reasons.
**And the two sittings were not equally careful**: excluding breaks, the first
labeller spent 41.5 seconds per summary and the second 18.1. Time tracked email
length in both sittings and the second labeller's disagreements do not
concentrate in the fastest items, so this is not visible carelessness — but it
makes 0.636 a conservative estimate of what two equally careful people would
reach, which means the judge's parity claim rests on the weaker of the two
readings available. The second labeller also wrote no notes, so the reasoning
behind nine disagreements survives on one side only.

### The statistics are validated against known ground truth

Hand-computed tables prove a formula was transcribed correctly. They cannot
catch a test that is correctly implemented and wrong for the job, so
`tests/test_recovery.py` plants effects of known size and asserts the tests
recover them. Measured by seeded simulation, re-derivable with `uv run pytest
tests/test_recovery.py`:

- The exact McNemar test rejects 3.5% of the time under the null at the assumed
  discordant rate, and zero times in 800 comparisons at the rate two identical
  runs actually showed.
- The paired bootstrap's 95% interval covers a planted difference 94.5% of the
  time. An interval that was really 70% — the result of resampling the two
  arrays independently instead of as pairs — could not pass that.
- Benjamini-Hochberg holds the realised false discovery proportion to 4.3%.
- Cohen's kappa returns exactly 1.0 for identical raters and +0.002 for
  independent ones.

One honest discrepancy came out of it. `mde_mcnemar` says 13.21pp is detectable
at 80% power; planting exactly that drop and running the real test detects it
77.3% of the time, because the formula solves a normal-approximation relation
while the test quoted beside it is the exact binomial, which is conservative on
discrete data. The stated MDE is therefore mildly optimistic. Half the MDE comes
back at 23%, which is what keeps the power band from being wide enough to accept
any answer.

Mutation testing found two gaps in those tests. Deleting the monotonicity step
from Benjamini-Hochberg broke nothing, because the function had no direct unit
test at all; and the interval-coverage test passed with the pairing deliberately
broken, because its baseline was a constant and resampling a constant
independently changes nothing. Both are fixed and both mutations now fail.

---

## Case study 1: a model migration

The question a team actually faces. The prompt is fine, but the provider has a
newer snapshot of the same size class — does migrating cost anything?

Held constant: the prompt, byte for byte. `content_hash` deliberately excludes
`model_snapshot`, so both runs hash their prompt to `336a2d6508d6` and the
comparison contains exactly one variable.

```
baseline   run_20261111T024128Z_a443e4   gpt-4o-mini-2024-07-18   (production when this ran)
candidate  run_20261210T173144Z_da0409   gpt-4.1-mini-2025-04-14
prompt     v1_baseline, 336a2d6508d6, identical on both sides
dataset    e441408ec19c, 96 dev cases, 41 judged
cost       $0.1103
verdict    PASS
```

### What the aggregates said

```
tier 1  category_match   n=96   87.50% → 88.54%   +1.04pp (+1 case)   p = 1.0000
                                inside the measured 2.08pp noise floor
tier 2  summary_quality  n=41   4.512 → 4.659     +0.146 points       p = 0.0748
                                95% CI [+0.000, +0.317]
                                outside the judge's own 0.122-point span
```

Nothing regressed, and the gate passed it correctly: a one-case net gain is not
distinguishable from two identical runs of the same configuration.

### What actually happened

The net figure is +1 case. The discordant counts are **6 newly broken and 7
newly fixed** — 13 of 96 cases, a discordant rate of 0.135, changed verdict. The
migration did not leave quality where it was. It swapped which inputs work.

Six emails the legacy model routed correctly no longer are:

| case | expected | before | after |
|---|---|---|---|
| `gold_0029` | billing | billing | account |
| `gold_0031` | billing | billing | general |
| `gold_0048` | technical | technical | general |
| `gold_0051` | technical | technical | general |
| `gold_0076` | account | account | technical |
| `gold_0100` | general | general | technical |

`gold_0048` and `gold_0051` are both iOS bug reports phrased as questions —
"How do I fix the screen rotation bug on iOS 11?" and "Is there any bug fix for
sporadic True Tone?" The newer model reads the question framing and routes them
to `general`; the older one read the subject matter and routed them to
`technical`. That is two cases, which is not enough to assert a behavioural
pattern, and it is offered here as what two cases show.

The seven fixes run the other way, and six of them were cases the legacy model
had sent to `general` (`gold_0011`, `gold_0013`, `gold_0028`, `gold_0068`,
`gold_0077`, `gold_0085`). The known failure mode of the pinned configuration
was over-predicting `general` — nine of that run's twelve tier-1 misses did —
and the migration improves that while introducing a smaller version of the same
thing in the opposite direction.

Tier 2 improved overall, with two cases falling a point each: `gold_0080`, where
the judge wrote that the new summary "incorrectly states that the former staff
still have login information", and `gold_0094`, where it "omits the $300 owed on
the iPhone 7".

### Which slice

**None.** No slice survived Benjamini-Hochberg correction across 12 tier-1 and 11
tier-2 hypotheses; the lowest corrected q-value was 0.0924. Thirteen discordant
cases spread over a dozen pre-registered slices leave no single cohort holding
enough of them to clear the correction, and the honest report is that the
migration's cost is not localised to any slice this dataset can name.

### What this case study is evidence of

A gate reporting only the aggregate would have called this migration free. It is
not free: six inputs that used to work no longer do. The only reason that is
visible is that the comparison reports the discordant counts b and c separately
and names the cases. An effect size without its direction counts, on a dataset
this size, is a number that can hide a swap — which is also why the per-case
section shows fixes beside breaks rather than breaks alone.

---

## Case study 2: a regression too small to detect

A deliberately introduced regression, sized in advance to fall below the
detectability floor, to establish what that floor costs.

The edit is one clause added to the `account` bullet of `v1_baseline`
([prompts/v5_password_is_technical.yaml](prompts/v5_password_is_technical.yaml)):

> An email about a password is technical instead: a password that does not work
> is a failure of the login system rather than a question about an account.

It is deliberately defensible rather than obvious sabotage. A reviewer could
argue for it — a password reset that never arrives really is an authentication
failure — and it is still wrong against this dataset, where the sender's ask
decides the label. Four dev cases mention a password, are labelled `account`,
and do not accept `technical`, so four was the most it could break.

```
baseline   run_20261111T024128Z_a443e4   v1_baseline, 336a2d6508d6
candidate  run_20261210T173448Z_e07476   v5_password_is_technical, 25654be286f6
model      gpt-4o-mini-2024-07-18 on both sides
cost       $0.0343
verdict    PASS — with no reasons at all
```

```
tier 1  n=96   87.50% → 85.42%   −2.08pp (−2 cases)   b=2  c=0   p = 0.5000
tier 2  n=41   4.512 → 4.488     −0.024 points        95% CI [−0.122, +0.073]   p = 0.8186
slices  none survived the correction
```

Two real regressions, invisible:

| case | expected | before | after |
|---|---|---|---|
| `gold_0042` | account | account | technical |
| `gold_0010` | billing | billing | general |

`gold_0042` is the intended mechanism — "Can't log in and the password reset
email never came". `gold_0010` is collateral: a missing recharge bonus with
nothing to do with passwords, which moved because a prompt edit is not a
scalpel.

### Why it cannot be seen

Three independent reasons, each sufficient on its own.

**The effect lands exactly on the noise floor.** −2.08pp against a measured span
of 2.08pp. Ten repeats of the same prompt produced a range that wide, so this
delta is not distinguishable from re-running the baseline. The policy enforces
that as an invariant rather than a default: a drop at or inside the measured
floor can never BLOCK, however the thresholds are configured.

**Two one-directional flips cannot reach significance.** p = 2⁻² = 0.5. Six
flips are needed to clear α = 0.05 at any n, so two is not a borderline miss —
it is a third of the way to the minimum.

**At this discordant rate, nothing is detectable at this sample size.** The
comparison re-derives the MDE from the pair in hand and, on this pair, declines
to produce one, with the reason attached:

> no effect is detectable at 80% power with n=96 under this discordant rate:
> even a wholly one-directional change would need about **374 cases**

### What it would take

| lever | effect on this regression |
|---|---|
| More examples | The binding constraint. About 374 cases at the measured 0.021 discordant rate, roughly 3.9× the current dev split. Adding the 24-case holdout moves the tier-1 MDE from 13.21pp to 11.84pp and leaves the six-flip floor untouched — nowhere near enough. |
| More samples per case | No help here. Repeated samples lower the run-to-run floor, but the binding constraint is the discreteness of the exact test on two flips, which only n fixes. Samples would narrow tier 2, which is not the tier that moved. |
| A better judge | No help here. κ = 0.573 bounds what tier 2 can claim, and this regression is a category flip that tier 1 grades deterministically with no judge involved. |

For a tier-1 regression of this size, only more human-authored cases would
help, and roughly four times as many. That is the cost of a 96-case dataset,
stated as a number rather than as a caveat.

### The same edit, wider, is caught

The first version of this experiment named reset links and verification codes as
well as passwords
([prompts/v4_auth_is_technical.yaml](prompts/v4_auth_is_technical.yaml)). Eight
dev cases mention verification, and the blast radius roughly doubled:

```
candidate  run_20261210T173334Z_c25874
tier 1     87.50% → 80.21%   −7.29pp (−7 cases)   b=8  c=1   p = 0.0391
verdict    BLOCK — past the block threshold, and the test distinguishes it from zero
```

Eight flips clear the floor of six, so the identical kind of mistake is caught
once it affects 8% of inputs instead of 2%. The two runs bracket the
detectability boundary by measurement rather than by argument.

That experiment also recorded a failed prediction worth keeping. Before running
it, its blast radius was estimated at four cases by counting the dev cases that
mention a password; it broke eight, because the sentence also named reset links
and verification codes. Reasoning about the reach of a one-sentence prompt edit
was wrong by a factor of two. Measuring it was not.

### It has also caught one that was not planted

On the first pull request to change the prompt, `pr-smoke` finished in 51
seconds for $0.025 and reported tier 1 falling from 87.5% to 83.3% — −4.17pp,
four cases, p = 0.1250. The edit had been aimed at the measured
`general`-over-`account` bias, and three of its four newly broken cases flipped
*to* `general`: the opposite of the intent. WARN rather than BLOCK is the design
working. The effect is outside the 2.08pp floor, so it is not instrument noise,
but four one-directional flips is below the six needed to reach significance, so
the test cannot distinguish it from zero. The gate said "something moved and I
cannot prove it", which is the honest answer, and named the four emails so the
next attempt could start from evidence.

---

## Architecture

```
prompts/*.yaml          prompt + pinned model snapshot, content-hashed at load
data/golden/            120 human-authored cases, JSONL, sorted by id for review
src/regressor/
  classify.py           the feature under test: one async call, structured output
  runner.py             concurrency, retries, SQLite response cache, budget guard
  graders.py            registry; each grader declares tier, gated, unit, kind
  judge.py              tier-2 judge, its own pinned snapshot, hashed rubric
  store.py              one row per (run, case, sample, grader); no stored aggregates
  stats.py              McNemar, paired bootstrap, Cohen's kappa, BH, the MDEs
  compare.py            pairing, caveats, per-tier comparison, per-case diff
  slices.py             pre-registered slices, FDR correction across them
  policy.py             the only module that decides: PASS / WARN / BLOCK
  baseline.py           the pinned production pointer; promotion is never automatic
  alerts.py             Slack, fires only on confirmed regressions
  render.py/report.py   the markdown comment and the static HTML page
reports/calibration.json  committed record of the four instruments
data/baseline.json        the pinned production run id, committed and reviewed
policy.json               thresholds, committed so the gate changes in a diff
```

### The two tiers, and why they differ

The classifier does two things per email: assigns a category from a fixed enum,
and writes a one-sentence summary for a human triage queue. One output is
objectively checkable and one is not, and that pairing is why the eval has two
tiers that are never averaged into a single number.

**Tier 1 — deterministic category matching.** The predicted category is compared
to the human label by exact match against `acceptable_categories`, so a
defensible second routing is not marked wrong. No model is involved in grading,
so the *grading* is perfectly reproducible. What is not reproducible is the model
underneath: at temperature 0, ten repeats of one unchanged prompt spread 2.08
points. Greedy decoding is not bit-stable at the provider, and a system built on
the assumption that it is would report its first regression on its own noise.

**Tier 2 — judged summary quality.** A pinned judge scores faithfulness,
coverage and brevity from 1 to 5 against a hashed rubric. Necessary, because
there is no exact-match answer for a summary; noisier by construction, because
judges drift and disagree with themselves. The judge is a different model family
from the feature under test, since a judge that shares the model shares its blind
spots. The rubric hash is part of the verdict cache key, so a rubric edit is a
visible tier-2 baseline reset rather than the quietest possible way to corrupt a
baseline.

A blended score would let a tier-1 accuracy drop hide behind a tier-2 gain, so
the tiers are reported separately, in their own units, with their own p-values:
percentage points of pass rate for tier 1, rubric points for tier 2.

Tier 2 declines to score in three distinguishable ways, and the distinction is
the design. No reference summary: skipped, because that is a property of the
dataset rather than a fault of the model. No summary produced: scored at the
floor, because skipping those would hand a prompt that fails to parse half its
inputs a *higher* judged mean than one that answers everything, as only its
survivors would be judged. Judge call failed: excluded and reported as lost
coverage, because a hiccup on the grading side is not evidence about the feature.

### The golden dataset

120 cases, `gold_0001`–`gold_0120`, every one written by a person. An
LLM-generated golden set measures agreement with the generating model rather
than correctness: it bakes that model's blind spots into the definition of
"correct", so a regression the two models share becomes invisible — the eval
passes precisely when it should fail.

```
category    billing 31 · technical 35 · account 27 · general 27
split       96 dev · 24 locked holdout (stratified by category)
judged      50 cases carry a reference summary (41 of them in the dev split)
difficulty  easy 64 · medium 24 · hard 32
slices      short 84 · long 36 · mentions_brand 48 · ambiguous 32
            uninformative_subject 10 · mixed_language 2 · typos 0 · sarcastic 0
```

Provenance is `derived_from_public_corpus` for all 120. The situations come from
the public Customer Support on Twitter dataset; the email text does not. Each
case was picked by hand from a keyword-filtered shortlist, reduced to a short
note of the situation, the ask and the tone, and then rewritten as an email from
that note with the original tweet closed — because a tweet and a support email
are different formats, and copying one in would have taught the classifier to
read `@handle` addressing, hashtags, a 280-character ceiling and phrasing aimed
at an audience rather than an inbox. No raw corpus row is committed anywhere in
this repository.

Labels were assigned from the email text alone, in shuffled order, with the
situation note and the shortlist's own category guess both hidden, because
ground truth has to rest only on evidence the classifier will also see. That
blindness caught a case whose intended label was not derivable from its email at
all — an unlearnable label that would have scored as a permanent model failure in
every future run and been indistinguishable from a real regression. It was
relabelled to what its email supports. `acceptable_categories` is widened on the
32 cases where a second routing is genuinely defensible.

Both splits were drawn by hashing the case id with a fixed salt rather than by a
random seed, so `tools/build_golden.py` regenerates identical output and there is
no seed to lose, and both were assigned in bulk after authoring finished rather
than case by case while writing — so no case landed in the holdout because of how
it felt to write. The holdout's one job is to distinguish a real prompt
improvement from a score that rose because the dev cases have been read too many
times, and it can only answer that while it stays unread. It has never been
evaluated by a gate; reaching it requires a deliberate `workflow_dispatch` input.

---

## Design decisions and their tradeoffs

**Paired, not unpaired.** The same cases appear on both sides and the test works
on per-case differences, so between-case variance — some emails are simply
harder — cancels instead of being charged to the change under test. That is what
makes 96 cases able to see anything at all. The cost is that the pairing has to
be real: the comparison intersects on example id and reports what it dropped,
because silently intersecting two different case sets lets coverage loss read as
a quality change. It also refuses repeated samples of one case outright, since
treating five samples of one email as five pairs would multiply n by five and
shrink every p-value — manufacturing significance out of re-asking the same
question.

**FDR across slices, not a per-slice alpha.** Twelve pre-registered slices
tested at α = 0.05 would produce a false finding roughly half the time.
Benjamini-Hochberg controls the expected proportion of false discoveries
instead, and the report quotes corrected q-values rather than p-values. The
tradeoff is power, and case study 1 shows the bill: thirteen discordant cases
spread over twelve slices left the lowest q-value at 0.0924, so the correction
is the reason no slice was named. Slices are pre-registered structurally — the
membership function takes only the examples — because a slice chosen after
seeing the delta is the delta restated. Two further constraints came from this
dataset: `difficulty: hard` and the `ambiguous` tag select identical rows and
are collapsed into one hypothesis, since correcting across both counts one
question twice; and `typos` and `sarcastic` have no members and are excluded
rather than tested, since counting them enlarges the family while contributing
nothing.

**Fail open on an outage, which is not the same as going green.** A call that
never completes leaves the case with no response, and a case with no response
fails every deterministic grader — `parse_valid` to zero, `category_match` to
zero. So a provider outage does not look like a dip, it looks like a total
quality collapse: the most alarming shape a non-finding can take. `regressor
run` exits 3 when the measurement did not happen, separately from 1 when it
happened and the answer was bad, and `.github/exit-triage.sh` keeps them apart at
the CI boundary. Fail open means open on the *quality question* — an outage never
produces a regression verdict — and never means the job passes, because a build
that cannot measure is not a build that passed. A budget abort takes 3 for the
same reason: an aborted run graded a subset, so its aggregates describe a
different evaluation rather than a worse one.

**Thresholds derive from the noise floor.** `calibrate noise-floor` gives the
run-to-run standard deviation of one run, σ. A comparison subtracts two runs
that each carry it independently, so the difference has standard deviation σ√2;
forgetting the √2 understates the band by 29% and would put the block threshold
inside the noise. The band is the larger of the two-sided 95% bound on that and
the directly observed span, because the bound is a model that N = 10 cannot
establish while the span is an empirical fact that is also a minimum — ten
repeats do not reach the tail, which this project measured directly when three
repeats reported half the span ten did. On the measured calibration the two
agree, which is a check on both: tier 1 has σ = 0.0073, so the bound is 0.0202
against an observed span of 0.0208.

A drop at or inside that band can never BLOCK. That is enforced at decision time
rather than only in the defaults, with an adversarial test that sets
`block_drop` to zero, turns off the significance requirement, and still requires
WARN. The tradeoff is explicit: WARN and BLOCK are separated by significance
rather than by a second, larger number, because no measurement in this project
supports a claim that a regression is serious at two floors and tolerable at one
and a half. A multiplier would reintroduce the arbitrariness the derivation
removes. The consequence is case study 2, and the fix for it is more cases, not
a lower threshold.

**The baseline pointer never moves by itself.** A system that advanced its
baseline on a green build would ratchet: each run becomes what the next is
measured against, so a sequence of changes each one case worse than the last
passes every individual check and arrives anywhere at all. `promote` is the only
writer of `data/baseline.json`, and a test greps the package to keep it that
way. The pointer stores identity — prompt, model, judge, rubric, dataset — and no
scores, because a stored pass rate would be a second copy of the truth that goes
stale the moment a grader is fixed.

**No stored aggregates anywhere.** The store keeps one row per (run, case,
sample, grader) and computes every mean, pass rate and delta on read. A stored
aggregate goes stale the moment a grader is fixed, and the staleness is
invisible because both numbers look authoritative.

**Alerts fire on confirmed regressions only.** BLOCK, or a WARN that two
consecutive runs both produced — because a single WARN is one draw of an
instrument whose floor spans 2.08 points, and the cheapest available evidence
that it is not noise is the same finding surviving an independent repeat.
Repeats are deduplicated on (scope, direction, magnitude bucket) within a window,
with the magnitude bucketed in multiples of the measured floor: a raw effect size
would never match, because the same regression re-measured moves by up to a floor
on its own, so a value-keyed fingerprint would look new every run and suppress
nothing.

**Everything is pinned, including the environment.** Model snapshots are dated
ids rather than floating aliases, because this system exists to attribute a
score change to a specific change — if the model can change without a commit, a
red build no longer identifies a cause. The same reasoning covers the Python
version, the lockfile, the container base image, the CI actions (pinned to
commit SHAs) and the runner (a dated image, not `ubuntu-latest`). Environment
drift is indistinguishable from a real regression in the report.

---

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). An OpenAI key is
needed only for the commands that call the provider.

```bash
uv sync
cp .env.example .env                   # then add OPENAI_API_KEY
git config core.hooksPath .githooks    # enables the credential pre-commit scan
uv run pytest                          # 592 tests, no network
```

Validate the dataset and read the committed instruments:

```bash
uv run regressor dataset validate
uv run regressor policy                 # the thresholds, and their derivation
uv run regressor baseline               # the pinned production run
```

Evaluate a prompt and compare it against the baseline. Defaults are the dev
split, both tiers and the cache on; a judged run over 96 cases costs about $0.09
cold and $0.00 replayed.

```bash
uv run regressor run --prompt v1_baseline --dry-run       # plan and cost only
uv run regressor run --prompt v1_baseline --budget-usd 0.25
uv run regressor compare <run_id>                         # exits 1 on BLOCK
uv run regressor compare <run_id> --html                  # the published page
uv run regressor compare <run_id> --json-out report.json
uv run regressor alert --document report.json --dry-run   # the Slack message
```

Reproduce either case study:

The run ids quoted in the case studies are from this machine's run log, which
is per-machine and gitignored, so reproducing means running both sides:

```bash
uv run regressor run --prompt v1_baseline                 # the baseline side
uv run regressor promote <run_id>                         # or compare against it directly
uv run regressor run --prompt v1_baseline_gpt41mini       # case study 1
uv run regressor run --prompt v5_password_is_technical    # case study 2
uv run regressor compare <candidate_id> --baseline-run <baseline_id>
```

Expect the figures to differ by up to the measured noise floor — 2.08 points of
tier-1 pass rate — because the model is not bit-stable at temperature 0. Case
study 2's two-case effect is itself the size of that floor, which is the point
it makes.

Re-measure the instruments. These cost money and, for the judge, a person's
time:

```bash
uv run regressor calibrate noise-floor --prompt v1_baseline --runs 10
uv run regressor calibrate mde
uv run regressor label                  # scores summaries with the judge hidden
uv run regressor calibrate annotators

# Name the run both times. Labels are fingerprinted by the exact summary text
# they were written against, so a `calibrate judge` left to default to the
# pinned baseline silently recomputes the coefficient on whichever labels that
# run happens to reproduce - which is how the committed 0.573 was once
# overwritten by a 0.538 measured on 27 of the 41 labels.
uv run regressor calibrate judge --run <run_id> --labeller eugene

# The human-human baseline for summary quality. A second person scores the same
# summaries blind - pending is per labeller, and no other labeller's score is
# ever shown - and then the two are compared with each other rather than with
# the judge. `--run` is what makes them the same summaries.
uv run regressor label --run <run_id> --labeller sam
uv run regressor calibrate summaries
```

### In CI

| workflow | trigger | what it does | cost |
|---|---|---|---|
| `ci` | push, PR | ruff, mypy strict, pytest, docker build | free |
| `pr-smoke` | PRs touching `prompts/**` or `src/**` | tier 1 only, candidate resolved from the diff, posts the comparison as a PR comment | $0.025 measured |
| `main-eval` | push to `main` | both tiers, two independent draws of the pinned configuration, gates the build, alerts Slack | $0.18 measured |
| `nightly` | manual only | 5 samples for variance, plus a fresh noise floor checked against the committed one | $1.36 measured |
| `gh-pages` | after `main-eval` | publishes that run's report; measures nothing itself | free |

CI cannot use the pinned run id, because `data/baseline.json` is committed and
the run log is gitignored. What survives a fresh checkout is the configuration,
so `run --from-baseline` re-runs it and refuses when the prompt no longer hashes
to what was promoted — without which, editing a prompt and forgetting to
re-promote would have CI reporting a regression measured against a different
prompt, which is worse than no measurement.

---

## License

MIT, in [LICENSE](LICENSE). It covers this repository's contents, the golden
dataset included: the 120 emails are original prose written for this project,
not rows from the corpus the situations were drawn from. That corpus is not
redistributed here and carries its own terms — see the provenance note under
[the golden dataset](#the-golden-dataset).
