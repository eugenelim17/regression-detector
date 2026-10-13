# Writing the 50 reference summaries

Fill the `reference_summary` column in `summaries-to-write.csv`. 50 rows, about
45 minutes. Everything else in the file is read-only.

---

## What a reference summary is

It is **the target output** — what a good one-sentence summary of that email
looks like. The judge compares the model's sentence against yours and scores
how close it got.

This is why the shape matters more than you'd expect. If your references are
systematically longer or more detailed than one sentence, every model output
looks incomplete, the judged score sits low for a reason that has nothing to do
with quality, and it stops moving when quality changes. A reference that doesn't
match the requested shape makes the whole tier insensitive.

The prompt already defines the shape precisely. From `prompts/v1_baseline.yaml`:

> The summary must be a single sentence that states the concrete ask or problem
> and keeps any identifier the sender gave, such as an invoice number, order id,
> or error code. Do not greet, do not restate the category, and do not speculate
> about a cause the email does not state.

And the two examples the model is shown:

> Customer was charged twice for March (INV-4417 and INV-4418, $49 each) and asks
> for a refund of the duplicate.

> Customer cannot sign in because the reset email has not arrived after four
> attempts in the last hour, while a teammate signs in normally.

24 and 23 words. That's your target.

---

## The rules

1. **One sentence.** Not two. No semicolon doing the work of a full stop.
2. **20–30 words.** If you're over 35, you're transcribing rather than
   summarising.
3. **Third person, starting with "Customer".** Not "They", not "The user", not
   "I". The two examples set this and consistency is what makes the set usable.
4. **State the concrete ask, or the problem if there's no explicit ask.** What
   does this person want to happen?
5. **Keep every identifier the email gives.** Amounts (`$150`), error codes
   (`CA201.1`, `error 14`), versions (`iOS 11.1.2`), dates (`Nov 28`), product
   names (`Note 8`, `Surface Pro 3`), counts (`7 supply drops`). These are the
   details a triage agent needs and the first thing a degraded model drops, so
   they're where your regression signal lives.
6. **No greeting, no sign-off, no "the customer writes that".**
7. **Never name the category.** Not "a billing issue". That's tier 1's job and
   restating it here lets a model score on tier 2 by guessing the category.
8. **No cause the email doesn't state.** If the customer *believes* a cause, you
   may attribute it to them — "which the customer attributes to the iOS 11
   update" — but never assert it yourself.
9. **Paraphrase, don't lift.** If your sentence is a copied clause from the
   email, you're rewarding extraction instead of summarisation.

## Emails with several asks

Your long rows often contain three or four questions. One sentence cannot carry
them all, so:

> **Name the primary ask, and signal that others exist rather than listing
> them.**

For example, for the Miles + Cash email: *"Customer asks whether the mileage
portion of a Miles + Cash fare is refunded if the price drops after booking, and
raises several related questions about timing and booking channel."*

Consistency beats completeness here. A set where you sometimes cram in every
sub-question and sometimes don't is a set where the judge's scores partly
measure your mood.

## One thing to deliberately not do

Don't mimic the phrasing of the two few-shot examples beyond the conventions
above. Capture **what information a good summary must contain**, in plain
neutral wording.

The reason is subtle and worth understanding: those two examples are *prompt
content*. If you calibrate your ground truth to the current prompt's style,
then a future prompt that produces differently-worded but equally good
summaries will score worse — and your pipeline will report a regression on an
improvement. The reference should pin down the information, and the judge's
rubric should score coverage and faithfulness rather than stylistic match.

---

## When you're done

Export to CSV and hand it back. I'll merge the summaries into
`data/golden/dataset.jsonl` by id, re-validate, and `validate` will then report
50 of 120 cases carrying a reference summary instead of 0.

Leave a row blank if you genuinely can't write a faithful summary of it — a
blank is a case scored on category alone, which is a valid state, and is far
better than a guess that becomes permanent ground truth. Tell me which ones and
why.
