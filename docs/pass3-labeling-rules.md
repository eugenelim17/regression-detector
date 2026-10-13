# Pass 3 — labelling rules

Label from the **email only**. The subject and body are what your classifier will see,
so they are the only evidence your ground truth is allowed to rest on.

Do not open `keepers.csv`, `pass2-writing-sheet.csv`, `pass3-worksheet.csv`, or the
triage tool while you do this. Your own situation notes and mood parentheticals are
not evidence either — they were written before the email existed.

Work down `label_order` 1 → 120. The order is shuffled on purpose, so you never see
a run of same-category emails and start guessing from the streak.

Four columns to fill. Everything right of `notes` is already computed — don't touch it.

---

## 1. `expected_category` — required, exactly one

One of: `billing` · `technical` · `account` · `general`

The question is **what team should receive this email**, not what the customer is upset
about.

| Category | Receives it when the request is about |
|---|---|
| `billing` | money that has moved or should move — a charge, a refund, a fee, a credit, a price, a statement |
| `technical` | something not working as designed — crashes, errors, bugs, failed updates, broken forms |
| `account` | who the customer is and what they can reach — login, lockout, verification, ownership, account state |
| `general` | everything else — product questions, policy, availability, "how do I", requests for a human |

**Two tests, in this order:**

1. **What does the customer want done?** Not what they mention. An email that mentions
   a charge but asks how to log in is `account`.
2. **If two teams could act, which one closes it?** A suspended account caused by a
   failed payment is closed by whoever restores the account.

`general` is the catch-all. Use it when the email has no defect, no money movement and
no access problem — not when you're unsure between the other three. If you're torn
between `billing` and `technical`, the answer is one of those two, not `general`.

---

## 2. `acceptable_categories` — optional, comma-separated

Fill this only when **a competent support agent could defensibly have routed it
elsewhere** and you would not call them wrong.

Do not include the category you already put in `expected_category`.

Leave it blank on most rows. If you find yourself filling it on more than about a third
of the set, you're recording your own uncertainty rather than real ambiguity — the test
is whether the other routing is *defensible*, not whether it *crossed your mind*.

This field is what stops the eval from punishing the model for being reasonable.

---

## 3. `difficulty` — required

One of: `easy` · `medium` · `hard`

**Difficulty is about how hard the category is to determine. Nothing else.**

It is *not* about:

- how long the email is (a 297-word email with one clear ask is `easy`)
- how angry the customer is
- how hard the underlying problem would be to actually solve
- how long you spent reading it

| | |
|---|---|
| `easy` | Category is obvious from the subject or the first sentence. One request. |
| `medium` | You had to read the whole email to be sure, or the surface vocabulary points one way and the actual request points another. |
| `hard` | A second category is genuinely defensible, **or** the email contains two real requests belonging to different categories, **or** the category depends on reading intent rather than keywords. |

**Consistency rule:** if you filled `acceptable_categories`, the row is almost certainly
`hard`. If you mark a row `hard` and leave `acceptable_categories` empty, put the reason
in `notes` — I'll check these two columns against each other afterwards, and
unexplained mismatches are the first sign that difficulty is drifting into "felt hard".

---

## 4. `notes` — optional

One short line, for your future self and for anyone reading the repo. Worth writing when:

- the row is `hard` and the reason isn't obvious
- you nearly picked a different category — say what pulled you
- something about the email is unusual (empty subject, two languages, references an
  attachment that isn't there)

Skip it on easy rows. Don't write "angry customer" — mood is not a label.

---

## What's already filled

| Column | Meaning |
|---|---|
| `source_row` | its row in `pass2-writing-sheet` — for reconciliation, ignore it |
| `word_count` | measured words in the body |
| `length_bin` | `short` ≤50 · `long` 51–200 · `xlong` >200 |
| `subject_informative` | your own TRUE/FALSE from pass 2 |
| `mentions_brand` | body names a real company or product |
| `provenance` | `derived_from_public_corpus`, same for all 120 |

---

## Pace

Most rows take 15–30 seconds. The `hard` ones take longer and they're the ones that
matter, so don't rush them to keep a rhythm. Two sittings of about 45 minutes is a
reasonable shape. Stop when you notice yourself labelling by reflex — a tired labeller
produces exactly the kind of quiet noise this whole project exists to detect.

Do not go back and "even out" the category counts at the end. The distribution is
whatever it is; forcing it to match a target is how ground truth gets invented.
