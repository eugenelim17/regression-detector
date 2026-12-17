# Regression detector V2: design

Date: 2026-12-17 · Owner: Eugene · Status: draft for Eugene's approval
Working name: **promptdiff** (placeholder; Claude's call, rename freely)

Decisions are marked **[Eugene]** where Eugene made them in the brainstorm and
**[Claude]** where they are Claude's proposal that Eugene can correct.

---

## 1. Intent

Teams change their AI prompts or models and don't notice when the answers get
worse. V2 is a tool that catches this before it reaches users: point it at the
old prompt, the new prompt and a small file of examples with correct answers,
and it shows which examples the change **broke** and which it **fixed**.

V1 (this repository) answered the same question, but it grew to ~13,500 lines
of code and ~11,000 of tests, most of its depth was statistics nobody could see
in a two-minute demo, and Eugene could not easily show it working. V2 keeps
V1's hand-made data and its hard-won lessons, and rebuilds the rest as a web
app a stranger can use and an interviewer can understand in two minutes.

### Why Eugene wants it

- A portfolio piece that lands a job: junior software developer, or data
  analyst / data scientist. It must look advanced and in-depth, not lazy.
  **[Eugene]**
- Something people can really use. **[Eugene]**
- Learning: more AI, deeper Python (Eugene is intermediate), and a real
  understanding of a full-stack app (Eugene has built only a few). **[Eugene]**
- Eugene must be able to understand and explain every part. **[Eugene]**

## 2. Who it's for

**Primary user [Eugene]:** a developer, solo or on a small team, with an AI
feature in their app whose prompt they keep editing. They have no good way to
tell whether an edit made things worse. They are not a testing or statistics
expert.

**Second audience [Eugene]:** an interviewer, who should get it within 2
minutes, from a link, with nothing to install.

## 3. Goals, non-goals, anti-goals

### Goals

1. Compare two prompt versions on the same examples and list every example
   that broke, got fixed, or gave unsteady answers. **[Eugene]**
2. Classification features only: the AI sorts text into a fixed set of
   categories, so every answer is checkably right or wrong. **[Eugene]**
3. A built-in demo on Eugene's support-email data that anyone can try at once,
   with no data and no API key of their own. **[Eugene]** No key needed: **[Claude]**
4. Say in one plain sentence how far to trust the result, without showing the
   user any statistics jargon. **[Claude]**
5. Built in layers (section 11), each of which leaves a finished, demoable
   project. **[Claude]**, agreed by Eugene.

### Non-goals (for this version)

- Grading summaries or any free-text output. Summaries are an optional later
  layer (layer 4). **[Eugene]**
- User accounts, logins, teams, permissions.
- Running live AI calls on the hosted server.
- Automatically promoting a "baseline". The user names both versions directly.
- Pull request bot (optional layer 4).

### Anti-goals (failure even if it technically works)

- **Becoming V1 again:** depth that can't be seen or explained. Every feature
  must be visible in the UI or explainable in two sentences.
- **A score without the list.** The changed examples are the headline, not a
  percentage. V1's model-switch case study broke 6 emails and fixed 7 while the
  score moved one case; only the list showed it.
- **Calling noise a regression.** If the tool's first "broke" is the AI's own
  randomness, users stop trusting it.
- **Showing "can't tell" as green.** A result too small to judge is not a pass.
- **Calling an outage a regression.** If the provider is down or the key is
  wrong, every example fails; that must read "couldn't run", never "broke".
- **Any AI-generated, AI-edited or AI-extended golden data.** **[Eugene]**
- **The hosted server holding a stranger's API key or spending Eugene's money.**
- **A half-finished big project.** A finished layer beats a started one.

## 4. Constraints

- **Human data is reused byte-for-byte [Eugene].** Never regenerated, edited or
  added to with AI. See section 10.
- **The 24 "holdout" emails are spent [Eugene]:** they are not unseen test data.
  V2's demo uses all 120 emails as one ordinary set. **[Claude]**
- **Budget:** about $10 of API usage in total. **[Claude]** assumption, Eugene did
  not object. A full demo comparison (120 emails × 3 runs × 2 versions = 720
  calls on gpt-4o-mini) costs roughly $0.08.
- **Model versions are pinned:** a prompt file names a dated model id. The tool
  warns (does not refuse) on a floating alias such as `gpt-4o-mini`. **[Claude]**
- **Stack [Eugene]:** Python for all logic; React + TypeScript for the screens
  only. Python 3.12 managed by uv, as in V1. **[Claude]** for the versions.
- **Explainability:** if a part can't be explained to an interviewer in two
  sentences, it is simplified or cut.

## 5. Approaches considered

| | A. Command-line tool | **B. Web app (picked)** | C. Pull request check |
|---|---|---|---|
| User sees | A table in the terminal + an HTML report | A page: upload, Run, rows fill in live, click any row | A bot comment on their GitHub pull request |
| Build size (rough) | ~1,000 lines, almost all Python | ~2,500 lines core: Python engine + FastAPI + React | ~1,500 lines + workflow setup |
| 2-min demo | Type a command, show the table | Send a link, click "Try the demo" | Show a PR where the bot commented |
| Teaches | Python | Python, full-stack, AI | Python, CI |
| Main cost | Closest to V1's hard-to-show experience; no full-stack | Most to build and explain | V1 already did it; hardest for non-engineers to follow |

All three share the same Python engine. **B was picked [Eugene]** because it is
the only one that fixes both things Eugene disliked about V1 (hard to demo,
too complex), covers all three learning goals, and fits both target roles: a
live tested app for developer roles, the analysis layer for analyst roles.
Streamlit was considered as a faster route to B and rejected **[Claude]**: it
hides how the web works, which is what Eugene wants to learn. HTMX with
Python-rendered pages was offered and Eugene chose React + TypeScript **[Eugene]**.

## 6. What the user sees and does

### Screens (layer 1)

1. **Start.** Two choices:
   - *Try the demo:* pick one of three prepared changes to the support-email
     classifier (section 9). No key, no upload.
   - *Use your own* (local only): upload or paste the old prompt file, the new
     prompt file, and an examples file. Choose runs per version (default 3).
2. **Results** (one page that fills in live):
   - A header naming the two versions and the number of examples.
   - A progress bar and a table whose rows appear as each example finishes.
   - When finished, a **verdict banner** at the top (section 7.4).
   - Filter chips: Broke · Fixed · Unstable · Still wrong · Still right ·
     Couldn't run, each with its count. Default filter after completion:
     Broke + Fixed + Unstable.
3. **Example detail** (side panel when a row is clicked): the input text, the
   expected answer (and other acceptable answers), each version's answers from
   every run, the second-opinion label if one exists (section 10), and any
   extra ungraded output (the demo's summary).

Sketch of the results page after a run (content, not final layout):

```
v1_baseline  →  v4_auth_is_technical          120 examples · each run 3×
┌──────────────────────────────────────────────────────────────────────┐
│ WORSE   8 broke, 1 fixed. An edit that changed nothing would split    │
│         this lopsidedly about 1 time in 26.                           │
└──────────────────────────────────────────────────────────────────────┘
[Broke 8] [Fixed 1] [Unstable 1] [Still wrong 13] [Still right 97] [Couldn't run 0]

 id         expected   old (3 runs)        new (3 runs)            outcome
 gold_0042  account    account ×3          technical ×3            BROKE
 gold_0063  account    account ×3          technical ×3            BROKE  · 2nd person said technical
 gold_0031  billing    billing ×2, general  billing ×3             UNSTABLE
 ...
```

(Numbers are illustrative. Real numbers come from the recorded demo runs.)

## 7. How it decides

### 7.1 Each run of one example

One call returns one of: a **label** in the prompt's allowed set; **invalid**
(the response arrived but is not a valid label or doesn't parse); or
**error** (the call failed after retries). Invalid is never retried: it is a
fact about the prompt, not the network (V1 rule, kept).

### 7.2 One example, one version, N runs (default 3)

A run is *right* if its label is in the example's acceptable answers, and
*wrong* if it is another label or invalid.

- Any run is **error** → *couldn't run*.
- Every run right → *steady right*. If the runs gave different acceptable
  labels, the row notes "answers varied".
- Every run wrong → *steady wrong*; shown as "invalid answer" if every run was
  invalid (V1 rule: a wrong category and an unparseable answer have different
  causes).
- Some runs right and some wrong → *unsteady*.

Steadiness is judged on right/wrong, not on the exact label **[Claude]**,
because the verdict is about right and wrong: an email that moves between two
acceptable answers is right every time and should not drop out of the verdict.
The exact answers from every run are always visible in the detail panel.

N = 1 is allowed, with a visible note that unsteady answers can't be detected.

### 7.3 One example, old vs new

| old | new | outcome |
|---|---|---|
| couldn't run on either side | | **Couldn't run** |
| unsteady on either side | | **Unstable** (shown, excluded from the verdict) |
| steady right | steady right | **Still right** (note if the answer moved between two acceptable answers) |
| steady wrong | steady wrong | **Still wrong** (note if the wrong answer changed) |
| steady right | steady wrong | **Broke** |
| steady wrong | steady right | **Fixed** |

Why 3 runs **[Claude]**: V1 measured that the same prompt at temperature 0
gives a different category on some emails between identical runs (`gold_0031`).
Without repeats, that randomness shows up as "broke" or "fixed".

### 7.4 The verdict: the coin-flip test

Only *broke* (b) and *fixed* (c) count. If the edit changed nothing, each
changed example would be a coin flip between broke and fixed. The tool computes
the exact two-sided chance of a split at least this lopsided:

`p = min(1, 2 · Σ_{k=0}^{min(b,c)} C(b+c, k) · 0.5^(b+c))`

(This is the exact McNemar test V1 used, under a plain name.)

| condition | banner | colour |
|---|---|---|
| any example couldn't run | **Incomplete:** N examples couldn't run (provider error / bad key / budget). No verdict. Results shown for what ran. | grey |
| b + c = 0 | **No change.** Every steady example gave the same verdict as before. | neutral |
| p < 0.05 and b > c | **Worse.** b broke, c fixed. An edit that changed nothing would split this lopsidedly about 1 time in round(1/p). | red |
| p < 0.05 and c > b | **Better.** (same wording) | green |
| otherwise | **Can't tell.** b broke, c fixed. Chance alone produces splits like this, so this run can't say whether the edit helped or hurt. Look at the broken examples anyway. | amber, never green |

Unstable count is always shown next to the banner.

### 7.5 Couldn't run, missing key, outage

- A missing, empty or whitespace-only API key stops the run **before any call**
  with a one-line message (V1 lesson: `cp .env.example .env` produces an empty
  key, and an empty key used to look like a provider outage).
- An authentication error (401) stops the run at once: it would fail every
  example the same way.
- Transient errors (429, 5xx, timeouts, connection errors) are retried with
  exponential backoff and jitter. Still failing → that example is *couldn't run*.

## 8. Inputs

### 8.1 Prompt file (YAML) [Claude]

```yaml
name: v4_auth_is_technical
model: gpt-4o-mini-2024-07-18       # dated id; alias → warning
temperature: 0
labels: [billing, technical, account, general]
label_field: category                # JSON field holding the answer
extra_fields: [summary]              # optional, requested and shown, never graded
system: |
  ...
input_template: |
  Subject: {subject}

  {body}
examples:                             # optional few-shot, in order
  - input: {subject: "...", body: "..."}
    output: {category: account, summary: "..."}
```

The tool asks the model for JSON (structured output) with `label_field`
constrained to `labels`, plus any `extra_fields`. Its identity for caching is a
hash of everything above except `name`.

The four demo prompt files are V1's `prompts/*.yaml` converted to this format
with their wording **unchanged**, including the summary request, and the
message layout reproduced exactly (V1 `classify.build_messages`: system, then
one user/assistant pair per few-shot example, then the email; V1
`render_email`: `Subject: (none)` when there is no subject). Reason: the demo
stories should reproduce V1's measured findings, and changing the wording
changes the prompt under test. **[Claude]**

Limitation, stated in the README: the tool tests the prompt through its own
structured-output wrapper, which may differ slightly from how the user's app
calls the model.

### 8.2 Examples file [Claude]

CSV or JSONL. Columns/keys:

- `id` (optional; generated `row_1`, `row_2`, … if absent)
- one column per `{placeholder}` in `input_template`
- `expected` (required; must be one of the prompt's labels)
- `also_acceptable` (optional; `;`-separated in CSV, list in JSONL)
- `second_opinion` (optional; another person's label, see 10.2)

Validation reports every problem at once (V1 rule), e.g. unknown label in row
14, missing placeholder column, duplicate id. Both prompts must share the same
label set; otherwise the comparison is refused with a message.

## 9. The built-in demo

- **Data:** V1's 120 emails, loaded straight from the unchanged
  `dataset.jsonl` through a small adapter (`email_subject`→`subject`,
  `email_body`→`body`, `expected_category`→`expected`,
  `acceptable_categories`→ acceptable set), with second opinions joined in from
  `annotations_secondary.jsonl`.
- **Three stories**, all against `v1_baseline`:
  1. *Reword the auth rule* (`v4_auth_is_technical`): V1 measured 8 broke,
     1 fixed on 96 emails ("Worse", p = 0.039). One case moving either way
     turns that into "Can't tell", so V2's recording may not repeat it.
  2. *Switch the model* (`v1_baseline_gpt41mini`, same wording on
     gpt-4.1-mini-2025-04-14): V1 measured 6 broke, 7 fixed, "Can't tell",
     and the list shows the swap.
  3. *Narrow password rule* (`v5_password_is_technical`): V1 measured 2 broke,
     0 fixed, a real regression too small for any test to confirm.
  V2's numbers on 120 emails will differ; the README quotes V2's own recorded
  numbers, never V1's.
- **Recorded answers [Claude]:** a script runs the four prompts × 120 emails ×
  3 runs once (~1,440 calls, roughly $0.20) and saves every response to a
  committed recordings file, keyed by prompt hash, model, rendered input and
  run index. These are model outputs, not golden data.
- **Record first, once [Claude]:** recording is the first demo task in layer 1,
  done after the prompt converter is frozen and before any story wording or demo
  script is written. Story titles only say what the edit does; the verdict and
  numbers on screen and in the README come from the recording and are never
  typed in. The recording is never repeated to get a different verdict, for the
  same reason V1 refused to re-run until a baseline read 87.5%. If a re-record
  is ever forced (a prompt hash changes), it is a fresh draw and the README
  quotes whatever it gives. If none of the three stories lands on "Worse", a
  fourth story is added: a deliberately broad edit written by hand and reviewed
  by Eugene (a prompt is not golden data), recorded the same way.
- **Replay:** a *recorded provider* implements the same interface as the live
  one and serves those answers, so the demo goes through the real engine. In
  replay the results stream at a steady pace (about 20 seconds for a run) so the
  viewer can watch rows arrive, under a visible "Replaying a recorded run"
  label. **[Claude]**
- **Hosted copy:** replay only. Live runs, uploads of own data and Slack are
  disabled there; the Start page says how to run it locally instead. No API key
  or webhook exists on the hosted server.

## 10. Reusing V1's human data

Copied into V2 **byte-for-byte**, with a test that checks each file's SHA-256
against the value recorded at copy time, so any edit fails the build.

| file | what it is | V2 use |
|---|---|---|
| `data/golden/dataset.jsonl` | 120 emails, Eugene's categories, 50 reference summaries | Demo examples (layer 1). Summaries unused until layer 4. |
| `data/golden/annotations_secondary.jsonl` | 51 second-opinion categories by Sam | Second opinions (10.2), label-agreement panel (layer 2) |
| `data/calibration/human_labels.jsonl` | 82 blind 1-5 summary scores (41 Eugene, 41 Sam) | Unused until layer 4. Each row stores the exact summary it scored (all 82 verified against their SHA-256), so V1's `runs.db` is not needed. Only valid with V1's judge rubric wording unchanged. |

### 10.1 What is not reused

V1's `runs.db`, `reports/calibration.json`, `data/baseline.json`,
`policy.json` and run ids. V2 measures its own numbers.

### 10.2 Second opinions [Claude]

Of the 51 second-opinion labels, 9 differ from Eugene's (4 of those are already
in the acceptable set). In the UI:

- An example whose second opinion differs shows "2nd person said X".
- A **broke** example whose new answer equals the second opinion is flagged
  "Broke, but a second person agreed with the AI's new answer", so the reader
  knows the break is debatable. The verdict still counts it as broke.

## 11. Layers

Each layer ends with a working, demoable project, the README updated, and tests
passing. Don't start the next layer until the current one is done.

### Layer 1: Core

- Engine: prompt and examples loading + validation, live OpenAI provider,
  recorded provider, fake provider for tests, async runner (8 concurrent calls,
  retries per 7.5), response cache, outcomes (7.1–7.3), coin-flip verdict
  (7.4), one **result document** (JSON) that every view reads.
- Backend (FastAPI): start a comparison, stream per-example results to the
  browser with Server-Sent Events, fetch a finished result. Serves the built
  frontend. Two modes: `local` (live allowed, key from `OPENAI_API_KEY` only,
  never from the browser) and `hosted` (replay only).
- Frontend (React + TypeScript, Vite): the three screens in section 6.
- Demo: converted prompts, recordings, replay.
- Deployed hosted copy.
- **Done when:** the hosted link replays all three stories; a local live run
  on a user's own CSV works with a key; engine and API tests pass with no
  network.

### Layer 2: Analysis (the data-analyst showcase)

- **Where answers moved:** a grid of old answer × new answer for changed steady
  examples, broke cells highlighted.
- **Right per category:** old vs new count for each label.
- **Detection limit**, shown on every "Can't tell": "At least 6 examples have
  to change, all in the same direction, before this test can ever say Worse."
  (2 × 0.5⁶ < 0.05; 2 × 0.5⁵ does not.)
- **Label agreement panel** (when the examples have second opinions): how often
  the two people agreed, Cohen's kappa (agreement beyond chance), n, and the
  list of disagreements. Computed from the files, not hard-coded; on the demo
  data it must reproduce V1's 0.739 over 51 examples.

### Layer 3: Engineering

- Run history in SQLite; a history page; compare any two past runs.
- Second provider: Anthropic, behind the same provider interface.
- Cost estimate shown before a run; optional budget cap that stops new calls
  and marks the run Incomplete.
- Floating-alias warning (4).
- **Slack:** when a local run finishes with at least one broke (toggle), or on
  a "Send to Slack" click, post: versions, counts, verdict sentence, up to five
  broken ids, and a link to the result page if `APP_BASE_URL` is set. Webhook
  read from `SLACK_WEBHOOK_URL` only: no flag, no UI field; never in logs, error
  messages or exception text; tests strip the variable so no test can post.
  Not available on the hosted copy. V1's two-runs-in-a-row rule, duplicate
  suppression and 24-hour window are dropped: they existed for unattended CI
  runs. **[Eugene]** to keep Slack, **[Claude]** for this shape.
- Small CLI over the same engine: `promptdiff compare old.yaml new.yaml
  --examples cases.csv` prints the summary; exit 0 for no change / better /
  can't tell, 1 for worse, 3 for couldn't run (V1's outage-vs-regression code).
- One-command local start (e.g. an installable package whose `promptdiff ui`
  opens the app with the frontend prebuilt). **[Claude]**
- Tests: Playwright end-to-end test that clicks through the demo; CI on GitHub
  Actions (ruff, mypy, pytest, ESLint, tsc, frontend build, e2e).
- Pre-commit secret scan (from V1's `.githooks`).

### Layer 4: Optional, later

- Summary grading with an AI judge, validated against the 82 human scores using
  V1's rubric verbatim.
- Pull request check reusing the engine and CLI.

## 12. Kept, simplified and dropped from V1

- **Kept:** the human data and its rules; same examples on both sides; broke
  and fixed listed side by side; pinned models; response cache; invalid ≠
  wrong; outage ≠ regression; blank-key check; "one document, many views";
  Slack (reshaped); secret scan.
- **Simplified:** 10-run paid noise study → N runs inside every comparison;
  statistics → one coin-flip test; baseline pointer + `promote` → the user names
  both versions; 5 CI workflows → 1.
- **Dropped:** LLM judge (until layer 4), slices + Benjamini-Hochberg, MDE,
  bootstrap, noise-floor calibration commands, policy file, nightly job,
  Docker, GitHub Pages report, holdout machinery.

## 13. The 2-minute demo

1. (0:00) Open the hosted link. "Teams edit prompts blind. This shows what an
   edit broke."
2. (0:15) Try the demo → *Reword the auth rule*. Rows fill in live.
3. (0:45) Verdict (expected: Worse, but whatever was recorded). Filter to
   Broke, click one: the old version said account three times, the new one
   says technical three times.
4. (1:15) Switch to *Switch the model*: the score barely moves, but the list
   shows examples swapping. "A score alone would call this free."
5. (1:40) *Narrow password rule*: Can't tell, plus the detection limit. "It's
   honest about what it can't see."

## 14. Repository [Claude]

A new repository for V2; V1 stays untouched as "the first version" and the V2
README links to it with a short "what I learned and changed" section. This
design doc moves there when it is created.

## 15. How it gets built

- **Claude writes the code and Eugene reviews it [Eugene].** Chosen over Eugene
  writing it with Claude tutoring (slowest) and a split where Eugene writes the
  decision logic.
- V1's weak spot was code Eugene couldn't explain, so three guards **[Claude]**:
  1. Work arrives as small pull requests, one task each, with a plain-English
     description of what it does and why. Eugene reviews and merges.
  2. Each layer ends with an explain-back quiz: Claude asks interview-style
     questions about the actual code and grades the answers against it. The
     next layer starts only once Eugene can explain the current one.
  3. Code is written to be read: plain libraries over clever ones, short
     modules, comments that say why, tests that read like examples.
- Logistics to settle in the plan **[Claude]** proposals:
  - The ~$0.20 recording run uses Eugene's OpenAI key, either on his Mac or
    with the key added to the cloud environment as a secret.
  - Claude creates the new repository when Eugene says so.
  - Eugene creates the free hosting account, since it is his to own.
  - Any deadline (for example, job applications going out) sets the pace and
    whether layer 3 fits before it.

## 16. Left to the builder

- Database and ORM library, CSS / component library, frontend state handling,
  exact API routes and payload shapes, chart approach for the grid.
- Hosting provider (one free or cheap service running FastAPI and serving the
  built frontend).
- Replay pacing detail, cache storage format, package and module layout.
- Exact wording of UI text, as long as section 7.4's meaning is kept.
