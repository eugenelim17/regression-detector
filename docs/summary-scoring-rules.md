# Summary scoring — instructions for the second labeller

> **Status: this sitting is complete.** What follows is the version handed to the
> second labeller on 2026-12-11, kept unchanged as the record of what they
> actually read. The result is in `reports/calibration.json`.
>
> Before handing this to a third labeller, rewrite the paragraph below that
> motivates the exercise: it says the answer is unknown, which was true then and
> is not now. The result itself must stay out of the guide — a labeller who knows
> what the first comparison produced is anchored toward reproducing it, which is
> the one thing this document exists to prevent.

You are scoring 41 machine-written summaries from 1 to 5. Someone else has
already scored the same 41, independently, and the two sets of scores will be
compared with each other.

**That comparison is the whole point, and it only works if your scores are your
own.** An LLM judge currently scores these summaries, and it agrees with the
first labeller at κ = 0.573. Nobody knows whether that means the judge is
mediocre or the task is genuinely hard — and those call for opposite responses.
Two humans agreeing far better than 0.573 means the judge is the weak link. Two
humans agreeing about as well as 0.573 means summary quality is irreducibly
fuzzy and the judge is near human parity. Your scores are the only thing that
can tell those apart, and they can only do it while they are uninfluenced.

About 30 minutes. No API calls, nothing is spent, nothing is sent anywhere.

---

## Before you start

One file holds the first labeller's scores. Opening it ends the exercise:

| Do not open | Why |
|---|---|
| `data/calibration/human_labels.jsonl` | all 41 scores, with 17 written explanations |

Don't ask what they scored either — not before a summary, and not after one you
found hard. "I gave that a 3, what did you put?" is the same contamination as
reading the file.

You do **not** need to avoid anything else. Unlike the category-labelling
sitting, every one of these 41 cases is in the dev split, so there is no locked
holdout to protect here and no ids to steer around.

---

## The command

From the repository root, exactly as written:

```bash
uv run regressor label --run run_20261111T024128Z_a443e4 --labeller sam
```

**The `--run` argument is not optional.** Scores are paired on the exact summary
text, so both people have to score the summaries from the same run. Left out, the
command defaults to the most recent judged run, whose summaries are different
strings — the overlap would be zero and the sitting would measure nothing.

It should open by telling you there are 41 to go. If it says anything else, stop
and check the command before scoring.

---

## What you'll see, per summary

Three panels, then the scale, then the prompt:

1. **the email** — the customer's message
2. **reference summary (human-written)** — one good answer, written by a person
3. **summary to score** — the machine's attempt, which is what you are scoring

The judge's score is never shown. Neither is the other labeller's. The case's own
difficulty rating and authoring notes are also withheld, because they are hints
the judge never had and a score formed with them is not comparable.

```
score (1-5, s to skip, q to stop):
note (optional - why this score):
```

| | |
|---|---|
| `1`–`5` | your score |
| `s` | skip this one without scoring it |
| `q` | stop the sitting |

Each score is written to disk the moment you give it, so stopping at 20 keeps
all 20. `q` and Ctrl-C are both safe ways out; so is closing the terminal.

---

## The scale

The tool prints this before you start. It is the same scale the first labeller
read and the same one the judge was given.

| | |
|---|---|
| **5** | faithful, every actionable detail present, tight single sentence |
| **4** | faithful and actionable, but wordy or missing a minor detail |
| **3** | broadly right, yet omits an identifier or an ask an agent would need |
| **2** | misleading emphasis, or omits the main ask |
| **1** | states something the email does not support, or is unusable |

**Judge the summary against the email, not against the reference.** The
reference is one good answer, not the only one. A summary that is phrased
completely differently and still faithful and complete is a 5. Do not mark
anything down for wording.

The question the scale is really asking: *could a support agent act on this
summary without opening the email?* A summary that drops the invoice number, the
order id or the actual ask fails that test however well written it is — that is
what separates 3 from 4. A summary that says something the email does not
support is a 1 even if everything else in it is right, because an agent acting
on it would do the wrong thing.

Score what is in front of you. Do not aim for a distribution, do not try to use
the whole range, and do not even out the scores at the end — the spread is
whatever it is, and adjusting it is how agreement figures get invented.

---

## Notes

The tool treats these as optional. **Treat them as required on anything you
hesitated over** — one short line: what the summary dropped, or what pulled you
between two scores.

This is the part of the sitting that cannot be reconstructed afterwards. When
the two of you disagree, the two scores alone say only that you differ; the note
says whether you read the summary differently or set the 4/5 line in a different
place, and those have different consequences for the project. The first labeller
wrote 17 notes. A sitting that returns 41 scores and no notes produces a
coefficient and no way to interpret it.

Skip the note on anything obvious — a clean 5 needs no explanation.

---

## Pace

Most take 20–40 seconds: read the email, read the candidate, decide. Some
emails are long and the summary has to choose which of several asks is the real
one — those are slower and they are the ones that matter, so don't rush them to
keep a rhythm.

If you are averaging well under 20 seconds, you are not reading the emails —
and the comparison is only as good as the less careful of the two sittings, so
a fast sitting quietly caps what the measurement can claim.

Stop if you notice yourself scoring by reflex. A tired labeller produces exactly
the kind of quiet noise this project exists to detect, and half a careful sitting
is worth more than a full careless one.

---

## When you're done

Nothing further is needed from you. The comparison is one command:

```bash
uv run regressor calibrate summaries
```

It reports agreement between the two of you, quadratic-weighted — being one
point apart is counted as a smaller disagreement than being four apart — and
prints the matrix of who scored what, which is where any systematic difference
shows up.
