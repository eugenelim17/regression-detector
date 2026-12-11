# Secondary annotation — instructions for the second annotator

You are labelling 21 emails that already have a label from the first annotator.
Your label is recorded independently and compared against theirs.

**The comparison is the whole point.** If your label is influenced by theirs,
the number it produces is a measure of how persuasive the first annotator was,
not of how reproducible the labels are — and a figure like that is worse than
no figure, because it will be believed. Everything below follows from that.

Roughly 20 minutes. No API calls, nothing is spent, nothing is sent anywhere.

---

## Before you start

Three files in this repository contain the first annotator's answers. Opening
any of them ends the exercise:

| Do not open | Why |
|---|---|
| `docs/pass3-labels.csv` | every category and difficulty for all 120 emails |
| `docs/pass3-summaries.csv` | the reference summaries |
| `data/golden/dataset.jsonl` | the dataset itself, labels included |

Don't ask what the first annotator put, either — not before a case, and not
after one you found hard. "I'd have said account, what did you say?" is the same
contamination as reading the file.

Read **§1 `expected_category`** of `docs/pass3-labeling-rules.md` before you
begin — the four category definitions and the two tests for choosing between
them. Those are the rules the first pass used, and you need to be labelling
against the same definitions, or the disagreement measures a difference of rules
rather than a genuinely ambiguous email. Ignore everything in that document
about columns, sheets and `label_order`; it was written for a spreadsheet, and
you are using the command line.

One convention differs between that document and this tool, and it matters:

- The spreadsheet's `acceptable_categories` held only the *extra* categories.
- This tool's `acceptable_categories` holds the **full set**, including the one
  you chose. It pre-fills with your choice, so pressing Enter is correct.

---

## The command

From the repository root:

```bash
uv run regressor dataset add --secondary --annotator sam --count 21
```

That runs 21 cases in one sitting. Each case is written to disk the moment you
confirm it, so you can stop whenever you like and nothing already entered is
lost. Ctrl-C is a safe way out.

---

## The 21 ids

The tool asks which id to annotate. Work down this list in order:

```
gold_0042  gold_0060  gold_0062  gold_0063  gold_0064  gold_0065  gold_0067
gold_0068  gold_0069  gold_0071  gold_0072  gold_0073  gold_0075  gold_0076
gold_0077  gold_0079  gold_0080  gold_0081  gold_0083  gold_0085  gold_0086
```

**Type each id. Never press Enter at that prompt.** The id prompt offers a
default, and the default is not from this list — it is the first unannotated
case in the whole dataset. Pressing Enter labels the wrong email.

**Never type any of these six ids:**

```
gold_0045  gold_0066  gold_0074  gold_0078  gold_0088  gold_0090
```

They belong to a locked holdout — 24 emails kept unread so they can answer one
question later: whether a score went up because the prompt genuinely improved,
or because the other cases had been looked at too many times. The tool will
accept those ids and print the email immediately, with no warning. It can't be
taken back: an email that has been read cannot be unread, and the holdout is a
budget that does not refill. If you land on one by accident, stop and say so
rather than quietly carrying on — which of them was seen is worth recording.

---

## What you'll be asked, per case

The email appears first — subject and body, the same text the classifier sees.
Then:

| Prompt | What to do |
|---|---|
| `expected_category` | **The judgement. This is the only field that is measured.** One of billing / technical / account / general |
| `acceptable_categories` | Enter to accept, unless another routing is genuinely defensible — then add it, comma separated, keeping your own choice in the list |
| `reference_summary` | **Enter to skip.** Not needed and not measured here |
| `difficulty` | Enter for `medium` unless you have a view |
| `slices` | Enter — blank |
| `notes` | Enter, or one short line if the case was hard and the reason isn't obvious |
| `annotator_id` | Enter — pre-filled as `sam` |
| `append this to the dataset?` | Enter for yes |

Only `expected_category` enters the agreement calculation. The other fields are
stored but unused in it, which is why most of them are a keystroke — spending
your attention on the category is the right trade.

Answering **n** at the final confirmation ends the entire sitting, not just that
case. So answer n only when you actually want to stop. If you confirm something
you'd like to change, don't try to fix it yourself — the file is sorted and
validated, and a hand edit is how it gets corrupted. Note the id and hand it
over.

---

## How to label

Label from the email alone. The subject and body are the only evidence allowed,
because they are the only evidence the classifier gets. No outside knowledge of
how a support desk is organised, no assumptions about what the first annotator
would have wanted.

Ask what the customer **wants done**, not what they mention. An email that
mentions a charge but asks how to log in is about logging in.

Pick a category even when it's close. `general` is for emails with no defect, no
money movement and no access problem — not for "I couldn't decide". If you're
torn between two of the other three, the answer is one of those two.

A disagreement is not a failure. Two careful people labelling the same ambiguous
email differently is exactly the thing being measured, and a sitting that
produces a few honest disagreements is more useful than one that produces none.
Don't second-guess yourself toward the answer you imagine is expected.

Most cases take 15–30 seconds. The hard ones take longer and they are the ones
that matter. Stop if you notice yourself answering by reflex — a tired labeller
produces precisely the kind of quiet noise this project exists to detect.

---

## When you're done

```bash
uv run regressor dataset validate --secondary
```

It should report 51 examples in the secondary file and no problems. Nothing else
is needed from you; the agreement figure is computed separately.
