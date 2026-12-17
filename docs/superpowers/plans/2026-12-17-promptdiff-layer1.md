# promptdiff Layer 1 (Core) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build layer 1 of the design: a web app that runs two prompt versions over a set of labelled examples, streams which examples broke, got fixed or were unstable, gives a plain-language verdict, and ships with a hosted replay of three demo stories on Eugene's support-email data.

**Architecture:** A Python engine (`src/promptdiff/`) loads prompts and examples, calls the model N times per version through a swappable provider (live OpenAI, recorded replay, fake for tests), judges each example and the overall verdict, and emits events. A FastAPI app streams those events as Server-Sent Events from one POST request, with no server-side run state, so the same code runs locally and as a Vercel function. A React + TypeScript (Vite) frontend renders the stream and holds no logic of its own.

**Tech Stack:** Python 3.12, uv, Pydantic v2, PyYAML, FastAPI, uvicorn, openai SDK, pytest (+ pytest-asyncio, httpx), ruff, mypy strict; Node LTS, Vite, React, TypeScript, Vitest, Testing Library; Vercel (FastAPI runtime) for the hosted copy.

**Spec:** `docs/superpowers/specs/2026-12-17-regression-detector-v2-design.md` (section numbers below refer to it). Layers 2 and 3 get their own plans after this layer ships and its explain-back quiz passes (spec §11, §15).

**Repository:** a new repository, `promptdiff`, created by Claude when Eugene says so (spec §14), private at creation; Eugene can make it public. All paths below are relative to its root. This plan and the spec are copied into its `docs/superpowers/` in Task 1.

## Global Constraints

- Python for all logic; React + TypeScript for the screens only. The frontend never works anything out on its own. (§4)
- Python 3.12 managed by uv. Use `uv run <cmd>`, never bare `pip` or `python`.
- V1's human data is copied byte-for-byte and never regenerated, edited or added to with AI; a test checks each file's SHA-256. (§4, §10)
- The 24 V1 "holdout" emails are ordinary examples: the demo uses all 120 as one set. (§4)
- Budget: about $10 of API usage in total. The demo recording is ~1,440 calls, roughly $0.20. (§4, §9)
- The demo prompt files keep V1's wording unchanged, including the summary request; the summary is shown and never graded. (§8.1)
- The hosted copy only replays: no live calls, no uploads of own data, no API key or webhook on the server. (§9)
- The API key is read from `OPENAI_API_KEY` only, never from the browser. A missing, empty or whitespace-only key stops a run before any call. (§7.5, §11)
- An invalid answer is never retried. (§7.1)
- "Can't tell" is never shown in green. (§3, §7.4)
- The demo is recorded once, before any story wording is written; verdicts and numbers are never typed in; the recording is never repeated to get a different verdict. (§9)
- Code is written to be read: plain libraries, short modules, comments that say why, tests that read like examples. (§15)
- Work arrives as small pull requests with a plain-English description of what and why. Claude opens them; Eugene reviews and merges. PR groups are listed at the end. (§15)

## Review Focus

1. **A CSV exported from Excel** (UTF-8 byte-order mark, Windows line endings) loads exactly like a plain one. Test in Task 3.
2. **A label that differs only by case or spaces** (`"Billing "` vs `billing`) is reported with its row number and the closest real label, never silently counted wrong. Test in Task 3.
3. **Curly braces inside an example's text** (JSON pasted into an email) render unchanged and don't crash the template. Test in Task 2.
4. **The user closes the tab mid-run:** the server stops making paid calls. Test in Task 9.
5. **An empty examples file, or a header with no rows,** is a clear validation error, not a run of zero examples with a "No change" verdict. Test in Task 3.

---

### Task 1: Project skeleton and V1 data, byte-for-byte

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `.gitignore`, `.env.example`, `README.md` (one paragraph for now), `src/promptdiff/__init__.py`, `src/promptdiff/paths.py`
- Create: `data/v1/dataset.jsonl`, `data/v1/annotations_secondary.jsonl`, `data/v1/human_labels.jsonl`, `data/v1/prompts/{v1_baseline,v1_baseline_gpt41mini,v4_auth_is_technical,v5_password_is_technical}.yaml`, `data/v1/CHECKSUMS.sha256`, `data/v1/README.md`
- Create: `docs/superpowers/specs/2026-12-17-regression-detector-v2-design.md`, `docs/superpowers/plans/2026-12-17-promptdiff-layer1.md`
- Test: `tests/test_v1_data.py`

**Interfaces:**
- Produces: `promptdiff.paths.REPO_ROOT: Path` (`Path(__file__).resolve().parents[2]`), `V1_DIR = REPO_ROOT / "data" / "v1"`, `DEMO_DIR = REPO_ROOT / "demo"`.

- [ ] **Step 1: Create the repo and copy V1's files.** Copy the seven data/prompt files from `eugenelim17/regression-detector` at commit `574299a` with `cp` (no editor, no reformatting). Write `CHECKSUMS.sha256` with `sha256sum` output for those seven files. `data/v1/README.md` says where they came from, who wrote them (Eugene; secondary labels by Sam), and that they must never be edited.
- [ ] **Step 2: Set up `pyproject.toml`.** `requires-python = ">=3.12"`; dependencies `fastapi`, `uvicorn[standard]`, `pydantic>=2`, `pyyaml`, `openai`, `python-dotenv`; dev group `pytest`, `pytest-asyncio`, `httpx`, `ruff`, `mypy`, `types-PyYAML`; `[tool.pytest.ini_options] asyncio_mode = "auto"`; `[tool.mypy] strict = true`; `[tool.vercel] entrypoint = "promptdiff.api.app:app"`. `uv sync`. `.gitignore`: `.env`, `.venv/`, `.promptdiff/`, `public/`, `web/node_modules/`. `.env.example`: `OPENAI_API_KEY=`.
- [ ] **Step 3: Write the failing test** `tests/test_v1_data.py::test_v1_files_match_recorded_checksums`: for every line of `CHECKSUMS.sha256`, the file's current SHA-256 equals the recorded one; and the set of files listed equals the set of files under `data/v1/` other than `CHECKSUMS.sha256` and `README.md`.
- [ ] **Step 4: Run it.** `uv run pytest tests/test_v1_data.py -v` → FAIL until `paths.py` exists, then PASS once it does.
- [ ] **Step 5: Lint and type check.** `uv run ruff check . && uv run ruff format --check . && uv run mypy src` → clean.
- [ ] **Step 6: Commit.** `git add -A && git commit -m "Start promptdiff with V1's human data copied byte-for-byte"`

### Task 2: Prompt files

**Files:**
- Create: `src/promptdiff/models.py` (shared Pydantic models; later tasks add to it), `src/promptdiff/prompts.py`
- Create: `demo/prompts/v1_baseline.yaml`, `demo/prompts/v1_baseline_gpt41mini.yaml`, `demo/prompts/v4_auth_is_technical.yaml`, `demo/prompts/v5_password_is_technical.yaml`
- Test: `tests/test_prompts.py`

**Interfaces:**
- Produces in `models.py`:
  - `class FewShot(BaseModel): input: dict[str, str]; output: dict[str, str]`
  - `class PromptConfig(BaseModel): name: str; model: str; temperature: float = 0.0; labels: list[str]; label_field: str = "label"; extra_fields: list[str] = []; system: str; input_template: str; examples: list[FewShot] = []` with method `content_hash(self) -> str` (hex SHA-256 of `json.dumps(self.model_dump(exclude={"name"}), sort_keys=True, ensure_ascii=False)`).
- Produces in `prompts.py`:
  - `class PromptError(ValueError)`, carrying `problems: list[str]`
  - `load_prompt(text: str) -> PromptConfig` (YAML text in; raises `PromptError` listing every problem)
  - `placeholders(template: str) -> set[str]`
  - `render_input(template: str, values: dict[str, str]) -> str`
  - `build_messages(config: PromptConfig, values: dict[str, str]) -> list[dict[str, str]]`
  - `answer_schema(config: PromptConfig) -> dict[str, object]`

Rules `load_prompt` enforces, all reported together: `labels` non-empty and unique; `label_field` not in `extra_fields`; every few-shot `output` has `label_field` with a value in `labels` and every `extra_fields` key; every few-shot `input` covers `placeholders(input_template)`.

`render_input`: strip each value; an empty value renders as `(none)`; substitute with `str.format_map` on the template only (values are never re-parsed, so braces inside values survive; literal braces in a template are written `{{ }}`).

`build_messages`: `system`; then per few-shot, a `user` message `render_input(template, fs.input)` and an `assistant` message `json.dumps(fs.output, ensure_ascii=False, separators=(",", ": "))`; then the `user` message for `values`. This reproduces V1's `classify.build_messages` and `render_email`.

`answer_schema`: `{"type": "object", "properties": {label_field: {"type": "string", "enum": labels}, <each extra>: {"type": "string"}}, "required": [label_field, *extra_fields], "additionalProperties": False}`.

Demo prompt files: convert each V1 file in `data/v1/prompts/` by hand into the §8.1 format: `system` = V1 `system_prompt` verbatim, `labels: [billing, technical, account, general]`, `label_field: category`, `extra_fields: [summary]`, `input_template` as a `|-` block `Subject: {subject}` + blank line + `{body}`, few-shots as `input: {subject, body}` / `output: {category, summary}`, same `model` and `temperature`.

- [ ] **Step 1: Write the failing tests** in `tests/test_prompts.py`:
  - `test_hash_ignores_name`: two configs differing only in `name` share `content_hash()`; changing `model` changes it.
  - `test_load_reports_every_problem`: YAML with an empty `labels` and a few-shot missing `{body}` raises `PromptError` with both problems in `.problems`.
  - `test_render_empty_subject_as_none`: `render_input("Subject: {subject}\n\n{body}", {"subject": "", "body": " hi \n"}) == "Subject: (none)\n\nhi"`.
  - `test_braces_in_values_survive` (Review Focus 3): body `'{"order": 12}'` renders unchanged.
  - `test_demo_prompts_keep_v1_wording` (parametrized over the four files): loaded `system` equals V1 YAML's `system_prompt`; `model`, `temperature` equal; each few-shot's subject/body (V1 body `.strip()`ped) and category/summary equal V1's.
  - `test_messages_match_v1_layout`: for `v1_baseline` and values `{"subject": "", "body": "On November 28th I was added a token charge of $10 to my card which you still haven't refunded. When are you going to do that?"}`, messages are 6 long; roles `system,user,assistant,user,assistant,user`; message 2 content is `'{"category": "billing","summary": "Customer was charged twice for March (INV-4417 and INV-4418, $49 each) and asks for a refund of the duplicate."}'`; the last content starts with `"Subject: (none)\n\nOn November 28th"`.
  - `test_answer_schema_constrains_label`: enum equals the labels, `required == ["category", "summary"]`.
- [ ] **Step 2: Run.** `uv run pytest tests/test_prompts.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `models.py` (the two classes) and `prompts.py` (the six names above), then write the four demo YAML files.
- [ ] **Step 4: Run.** `uv run pytest tests/test_prompts.py -v` → PASS. `uv run mypy src` → clean.
- [ ] **Step 5: Commit.** `git commit -m "Load versioned prompt files and reproduce V1's message layout"`

### Task 3: Examples file

**Files:**
- Create: `src/promptdiff/examples.py`
- Modify: `src/promptdiff/models.py`
- Test: `tests/test_examples.py`

**Interfaces:**
- Consumes: `PromptConfig`, `placeholders` (Task 2).
- Produces in `models.py`: `class Example(BaseModel): id: str; inputs: dict[str, str]; expected: str; acceptable: list[str]; second_opinion: str | None = None` (`acceptable` always contains `expected`, first).
- Produces in `examples.py`:
  - `class ExamplesError(ValueError)`, carrying `problems: list[str]`
  - `load_examples(text: str, fmt: Literal["csv", "jsonl"], prompt: PromptConfig) -> list[Example]`
  - `check_same_labels(old: PromptConfig, new: PromptConfig) -> None` (raises `ExamplesError` naming the differing labels)

Columns per §8.2: optional `id` (else `row_1`, `row_2`, …), one column per placeholder, `expected`, optional `also_acceptable` (`;`-separated in CSV, list in JSONL), optional `second_opinion`. Problems name the row number (1-based, data rows) and are all reported together. Label values are whitespace-stripped; a remaining mismatch is reported as `row N: "Billing" is not a label; did you mean "billing"?` using `difflib.get_close_matches` (case-insensitive) when a close match exists. CSV is decoded with `utf-8-sig` and parsed with `csv.DictReader` over `io.StringIO(text, newline="")`.

- [ ] **Step 1: Write the failing tests:**
  - `test_csv_loads_with_generated_ids`: two rows without `id` → ids `row_1`, `row_2`; `acceptable == [expected]`.
  - `test_also_acceptable_csv_and_jsonl`: `"billing;general"` and `["billing", "general"]` both give `acceptable == ["account", "billing", "general"]` for `expected="account"`.
  - `test_excel_csv_with_bom_and_crlf` (Review Focus 1): `"\ufeffsubject,body,expected\r\nHi,Help,billing\r\n"` loads one example with `inputs == {"subject": "Hi", "body": "Help"}`.
  - `test_label_case_mismatch_is_named` (Review Focus 2): `expected="Billing "` → `ExamplesError` whose problems contain `'row 1: "Billing" is not a label; did you mean "billing"?'`.
  - `test_empty_file_is_an_error` (Review Focus 5): `""` and a header-only CSV both raise `ExamplesError` with `"no examples"` in a problem.
  - `test_all_problems_reported`: a file with a duplicate id, a missing placeholder column and an unknown `second_opinion` label raises once with all three.
  - `test_label_sets_must_match`: `check_same_labels` on prompts with `[a, b]` vs `[a, c]` raises naming `b` and `c`.
- [ ] **Step 2: Run.** `uv run pytest tests/test_examples.py -v` → FAIL.
- [ ] **Step 3: Implement** `Example` and `examples.py`.
- [ ] **Step 4: Run.** → PASS; `uv run mypy src` clean.
- [ ] **Step 5: Commit.** `git commit -m "Load CSV or JSONL examples and report every problem at once"`

### Task 4: Demo data and stories

**Files:**
- Create: `src/promptdiff/demo.py`
- Test: `tests/test_demo.py`

**Interfaces:**
- Consumes: `Example`, `load_prompt`, `PromptConfig`, `V1_DIR`, `DEMO_DIR`.
- Produces:
  - `load_v1_examples() -> list[Example]`: reads `data/v1/dataset.jsonl` unchanged, maps `email_subject`→`inputs["subject"]` (None → `""`), `email_body`→`inputs["body"]`, `expected_category`→`expected`, `acceptable_categories`→`acceptable` (expected first), and joins `second_opinion` from `annotations_secondary.jsonl` by `id`. Sorted by id.
  - `class Story(BaseModel): id: str; title: str; description: str; old_prompt_file: str; new_prompt_file: str`
  - `STORIES: list[Story]`, with ids and titles exactly: `auth_rule` "Reword the auth rule" (`v1_baseline.yaml` → `v4_auth_is_technical.yaml`), `model_switch` "Switch the model" (`v1_baseline.yaml` → `v1_baseline_gpt41mini.yaml`), `password_rule` "Narrow password rule" (`v1_baseline.yaml` → `v5_password_is_technical.yaml`). Descriptions say only what the edit does, never its result (§9).
  - `load_story_prompts(story: Story) -> tuple[PromptConfig, PromptConfig]`
  - `get_story(story_id: str) -> Story` (raises `KeyError`)

- [ ] **Step 1: Write the failing tests:**
  - `test_v1_examples_shape`: 120 examples; 32 with more than one acceptable answer; 51 with a `second_opinion`; 9 where `second_opinion != expected`; `gold_0001.inputs["subject"] == ""`.
  - `test_v1_examples_render_like_v1`: `render_input` of `v1_baseline`'s template on `gold_0002` equals `"Subject: Why are my account fees so high? Possible billing error\n\nAre there errors with account feed right now? I just got my invoice and cannot figure out why the hell it is so high."`.
  - `test_every_expected_is_a_demo_label`: every `expected` and `acceptable` value is in `v1_baseline`'s labels.
  - `test_stories_load_and_share_labels`: each story's two prompts load and pass `check_same_labels`.
  - `test_story_text_has_no_results`: no title or description contains a digit or any of `broke`, `fixed`, `worse`, `better`.
- [ ] **Step 2: Run.** `uv run pytest tests/test_demo.py -v` → FAIL.
- [ ] **Step 3: Implement** `demo.py`.
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Adapt V1's emails into demo examples and register three stories"`

### Task 5: Outcome rules

**Files:**
- Create: `src/promptdiff/outcomes.py`
- Modify: `src/promptdiff/models.py`
- Test: `tests/test_outcomes.py`

**Interfaces:**
- Produces in `models.py`:
  - `class RunAnswer(BaseModel): kind: Literal["label", "invalid", "error"]; label: str | None = None; extras: dict[str, str] = {}; detail: str | None = None; retryable: bool = False`
  - `class VersionState(StrEnum): STEADY_RIGHT = "steady_right"; STEADY_WRONG = "steady_wrong"; UNSTEADY = "unsteady"; COULDNT_RUN = "couldnt_run"`
  - `class VersionResult(BaseModel): answers: list[RunAnswer]; state: VersionState; all_invalid: bool; answers_varied: bool`
  - `class Outcome(StrEnum): BROKE = "broke"; FIXED = "fixed"; UNSTABLE = "unstable"; STILL_RIGHT = "still_right"; STILL_WRONG = "still_wrong"; COULDNT_RUN = "couldnt_run"`
  - `class ExampleResult(BaseModel): example: Example; old: VersionResult; new: VersionResult; outcome: Outcome; answer_changed: bool; second_opinion_agrees_with_new: bool`
- Produces in `outcomes.py`: `judge_version(answers: list[RunAnswer], acceptable: list[str]) -> VersionResult` and `compare_example(example: Example, old: VersionResult, new: VersionResult) -> ExampleResult`.

Rules are spec §7.2 and §7.3 exactly. `answers_varied`: more than one distinct `label` among label answers. `answer_changed`: both steady and the set of labels differs between versions. `second_opinion_agrees_with_new`: outcome is BROKE, `second_opinion` is set, and every new answer's label equals it.

- [ ] **Step 1: Write the failing tests** (one per row, table-driven where natural; `acc=["account"]`):
  - `test_error_in_any_run_is_couldnt_run`
  - `test_all_right_is_steady_right`, and `test_two_acceptable_labels_is_steady_right_and_varied` (`["billing","general","billing"]` with `acceptable=["billing","general"]` → STEADY_RIGHT, `answers_varied` True)
  - `test_mixed_wrong_and_invalid_is_steady_wrong` (`all_invalid` False) and `test_all_invalid_is_steady_wrong_invalid` (`all_invalid` True)
  - `test_right_and_wrong_mix_is_unsteady`
  - `test_compare_table`: (STEADY_RIGHT, STEADY_WRONG) → BROKE; (STEADY_WRONG, STEADY_RIGHT) → FIXED; (UNSTEADY, any) and (any, UNSTEADY) → UNSTABLE; (COULDNT_RUN, any) and (any, COULDNT_RUN) → COULDNT_RUN, which wins over UNSTABLE; both right → STILL_RIGHT; both wrong → STILL_WRONG.
  - `test_second_person_agreed_with_new`: expected `account`, second opinion `technical`, old 3× account, new 3× technical → BROKE and `second_opinion_agrees_with_new` True.
- [ ] **Step 2: Run.** `uv run pytest tests/test_outcomes.py -v` → FAIL.
- [ ] **Step 3: Implement** the models and the two functions.
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Decide broke, fixed, unstable and couldn't-run per example"`

### Task 6: The coin-flip verdict

**Files:**
- Create: `src/promptdiff/verdict.py`
- Modify: `src/promptdiff/models.py`
- Test: `tests/test_verdict.py`

**Interfaces:**
- Consumes: `ExampleResult`, `Outcome` (Task 5).
- Produces in `models.py`: `class Verdict(BaseModel): kind: Literal["incomplete", "no_change", "worse", "better", "cant_tell"]; title: str; sentence: str; broke: int; fixed: int; unstable: int; couldnt_run: int; p_value: float | None`
- Produces in `verdict.py`: `coin_flip_p(broke: int, fixed: int) -> float` (spec §7.4 formula; `math.comb`; returns 1.0 when both are 0) and `make_verdict(results: list[ExampleResult]) -> Verdict`.

Precedence and copy, from §7.4 (`{b}`, `{c}`, `{n}` filled in; `{one_in}` = `round(1 / p)`):
- incomplete — title `Incomplete`, sentence `{n} examples couldn't run, so there is no verdict. Results are shown for what ran.` (`p_value` None)
- no_change — `No change`, `Every steady example gave the same verdict as before.`
- worse — `Worse`, `{b} broke, {c} fixed. An edit that changed nothing would split this lopsidedly about 1 time in {one_in}.`
- better — `Better`, same sentence as worse.
- cant_tell — `Can't tell`, `{b} broke, {c} fixed. Chance alone produces splits like this, so this run can't say whether the edit helped or hurt. Look at the broken examples anyway.`

- [ ] **Step 1: Write the failing tests:**
  - `test_coin_flip_values`: `coin_flip_p(8, 1) == 0.0390625`; `coin_flip_p(6, 0) == 0.03125`; `coin_flip_p(5, 0) == 0.0625`; `coin_flip_p(0, 0) == 1.0`; `coin_flip_p(3, 3) == 1.0`.
  - `test_eight_broke_one_fixed_is_worse_one_in_26`: kind `worse`, sentence ends `about 1 time in 26.`
  - `test_five_one_way_is_cant_tell` and `test_six_one_way_is_worse`
  - `test_more_fixed_is_better` (0 broke, 6 fixed)
  - `test_no_changes_is_no_change` (unstable examples present still give `no_change`, with `unstable` counted)
  - `test_couldnt_run_beats_everything`: 8 broke, 0 fixed, 1 couldn't run → `incomplete`.
- [ ] **Step 2: Run.** `uv run pytest tests/test_verdict.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Turn broke and fixed counts into a plain-language verdict"`

### Task 7: Providers: interface, fake, recorded, recording

**Files:**
- Create: `src/promptdiff/providers/__init__.py`, `providers/base.py`, `providers/fake.py`, `providers/recorded.py`
- Test: `tests/test_providers.py`

**Interfaces:**
- Consumes: `PromptConfig`, `RunAnswer`.
- Produces in `providers/base.py`:
  - `class Provider(Protocol): replay: bool; async def answer(self, config: PromptConfig, messages: list[dict[str, str]], run_index: int) -> RunAnswer: ...`
  - `class AuthFailedError(Exception)` (raised by a provider when the key is rejected; the runner aborts on it)
  - `class MissingCredentialsError(Exception)`
  - `answer_key(config: PromptConfig, messages: list[dict[str, str]], run_index: int) -> str` = hex SHA-256 of `json.dumps({"prompt": config.content_hash(), "messages": messages, "run": run_index}, sort_keys=True, ensure_ascii=False)`
- Produces in `providers/fake.py`: `class FakeProvider` built from `script: Callable[[PromptConfig, list[dict[str, str]], int], RunAnswer]`; records `calls: list[tuple[str, int]]` (prompt name, run index); `replay = False`.
- Produces in `providers/recorded.py`:
  - `class RecordedProvider(path: Path)`: loads a JSONL of `{"key": str, "answer": RunAnswer}`; a missing key returns `RunAnswer(kind="error", detail="not in the recording")`; `replay = True`.
  - `class RecordingProvider(inner: Provider, path: Path)`: delegates, then appends `label` and `invalid` answers to `path` (never errors, so a later fill-in can record them); `replay = False`.
  - `recorded_keys(path: Path) -> set[str]`

- [ ] **Step 1: Write the failing tests:**
  - `test_answer_key_depends_on_prompt_messages_and_run`
  - `test_recording_round_trip`: a `RecordingProvider` around a `FakeProvider` writes two answers; a `RecordedProvider` on that file returns the same two answers.
  - `test_errors_are_not_recorded`
  - `test_missing_key_is_an_error_answer`
- [ ] **Step 2: Run.** `uv run pytest tests/test_providers.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add the provider interface with fake, recorded and recording providers"`

### Task 8: The live OpenAI provider

**Files:**
- Create: `src/promptdiff/providers/openai_live.py`
- Test: `tests/test_openai_live.py`

**Interfaces:**
- Consumes: `Provider`, `AuthFailedError`, `MissingCredentialsError`, `answer_schema`.
- Produces: `make_openai_client() -> AsyncOpenAI` (raises `MissingCredentialsError("OPENAI_API_KEY is not set. Add it to .env or your environment; it is never read from the browser.")` when the variable is unset, empty or whitespace) and `class OpenAIProvider(client: AsyncOpenAI)` with `replay = False`.

`answer` calls `client.chat.completions.create(model=config.model, temperature=config.temperature, messages=messages, response_format={"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": answer_schema(config)}})`. Mapping:
- `openai.AuthenticationError` → raise `AuthFailedError` (message composed here, with no key in it).
- `RateLimitError`, `InternalServerError`, `APITimeoutError`, `APIConnectionError` → `RunAnswer(kind="error", retryable=True, detail=<exception class name and status>)`.
- any other `openai.APIStatusError` → `RunAnswer(kind="error", retryable=False, detail=...)`.
- a refusal, unparseable JSON, or a label not in `config.labels` → `RunAnswer(kind="invalid", detail=...)`.
- otherwise → `RunAnswer(kind="label", label=..., extras={field: value for extra_fields})`.

- [ ] **Step 1: Write the failing tests** with a stub client object whose `chat.completions.create` is an `AsyncMock` (no network):
  - `test_missing_or_blank_key_raises` (parametrized: unset, `""`, `"   "`; use `monkeypatch`)
  - `test_label_and_summary_parsed`
  - `test_off_list_label_is_invalid` and `test_bad_json_is_invalid`
  - `test_rate_limit_is_retryable_error` and `test_bad_request_is_not_retryable`
  - `test_auth_error_raises_auth_failed`
  - `test_request_uses_strict_schema`: the call's `response_format["json_schema"]["strict"] is True`, and `model` and `temperature` come from the config.
- [ ] **Step 2: Run.** `uv run pytest tests/test_openai_live.py -v` → FAIL.
- [ ] **Step 3: Implement.** Build the `openai` exception instances in tests with `httpx.Request`/`httpx.Response` as the SDK requires.
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Call OpenAI with structured output and tell invalid answers from outages"`

### Task 9: The runner

**Files:**
- Create: `src/promptdiff/cache.py`, `src/promptdiff/runner.py`
- Modify: `src/promptdiff/models.py`
- Test: `tests/test_cache.py`, `tests/test_runner.py`

**Interfaces:**
- Consumes: everything from Tasks 2–8.
- Produces in `models.py`:
  - `class ComparisonResult(BaseModel): old_name: str; new_name: str; old_model: str; new_model: str; runs_per_version: int; replay: bool; results: list[ExampleResult]; verdict: Verdict`
  - Events, each with a literal `type`: `StartedEvent(type="started", total: int, total_calls: int, old_name, new_name, runs_per_version: int, replay: bool)`, `ExampleEvent(type="example", done: int, result: ExampleResult)`, `FinishedEvent(type="finished", result: ComparisonResult)`, `AbortedEvent(type="aborted", reason: str)`; `Event = StartedEvent | ExampleEvent | FinishedEvent | AbortedEvent`
- Produces in `cache.py`: `class ResponseCache(path: Path)` over SQLite (`answers(key TEXT PRIMARY KEY, answer TEXT)`): `get(key) -> RunAnswer | None`, `put(key, answer) -> None` (stores only `label` and `invalid`).
- Produces in `runner.py`:

```python
async def run_comparison(
    old: PromptConfig, new: PromptConfig, examples: list[Example], provider: Provider, *,
    runs: int = 3, cache: ResponseCache | None = None, concurrency: int = 8,
    pace_seconds: float = 0.0, max_attempts: int = 4,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncIterator[Event]
```

Also produces `async def call_with_retries(provider: Provider, config: PromptConfig, messages: list[dict[str, str]], run_index: int, *, max_attempts: int = 4, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> RunAnswer`, the one retry rule, reused by Task 10.

Behaviour: yield `StartedEvent` (`total_calls = len(examples) * runs * 2`); make every call under one `asyncio.Semaphore(concurrency)`; use the cache only when `not provider.replay`; retry `retryable` errors up to `max_attempts` total with full-jitter backoff `random.uniform(0, min(8.0, 0.5 * 2 ** attempt))` through `sleep`; never retry `invalid`. When `pace_seconds == 0`, yield each `ExampleEvent` as its example's six calls finish; when `pace_seconds > 0` (replay), yield in input order with `await sleep(pace_seconds)` between. Finish with `FinishedEvent` built from `make_verdict`. On `AuthFailedError`, yield `AbortedEvent("The API key was rejected (401). Check OPENAI_API_KEY.")` and stop. In a `finally`, cancel every pending task, so closing the generator stops further calls.

- [ ] **Step 1: Write the failing tests** (FakeProvider; `sleep` replaced by a no-op recorder):
  - `test_cache_stores_answers_not_errors` (in `test_cache.py`)
  - `test_events_in_order_and_counts`: 3 examples × runs=3 → `started` with `total_calls == 18`, three `example` events with `done` 1..3, then `finished`; the fake saw 18 calls.
  - `test_runs_per_version_and_run_indices`: each prompt saw run indices 0, 1, 2 per example.
  - `test_retry_then_success`: first call returns a retryable error, second a label → one result, 2 calls for that unit, one recorded sleep.
  - `test_invalid_is_not_retried`
  - `test_exhausted_retries_is_couldnt_run`: always retryable error → that example `COULDNT_RUN` and verdict `incomplete`.
  - `test_auth_failure_aborts`: the fake raises `AuthFailedError` → last event is `aborted`, no `finished`.
  - `test_cache_hit_skips_provider`: a second run over the same inputs with the same cache makes 0 provider calls; a replay provider never touches the cache.
  - `test_replay_paces_in_input_order`: `pace_seconds=0.1` → events in example order and sleep called once per example.
  - `test_closing_stops_paid_calls` (Review Focus 4): with a fake whose `answer` awaits an `asyncio.Event` that never fires, read the `started` event, `aclose()` the generator, and assert no task is left pending and no further calls were started.
- [ ] **Step 2: Run.** `uv run pytest tests/test_cache.py tests/test_runner.py -v` → FAIL.
- [ ] **Step 3: Implement** `cache.py`, the models and `runner.py`.
- [ ] **Step 4: Run.** → PASS; then the whole suite `uv run pytest` → PASS.
- [ ] **Step 5: Commit.** `git commit -m "Run both versions concurrently with retries, a cache and cancellation"`

### Task 10: Record the demo (first, once)

**Files:**
- Create: `src/promptdiff/record_demo.py`
- Create (by running it): `demo/recordings/answers.jsonl`
- Test: `tests/test_record_demo.py`

**Interfaces:**
- Consumes: `STORIES`, `load_story_prompts`, `load_v1_examples`, `RecordingProvider`, `RecordedProvider`, `recorded_keys`, `OpenAIProvider`, `make_openai_client`, `run_comparison`, `build_messages`, `answer_key`.
- Produces: `uv run python -m promptdiff.record_demo [--fill-gaps] [--summary]` and `async def record(provider: Provider, path: Path, *, fill_gaps: bool) -> int` (returns calls made).

`record` gathers the unique prompts across `STORIES` (four: `v1_baseline` once) and, for each prompt × 120 examples × runs 0–2, calls the provider through a `RecordingProvider` with `call_with_retries`, 8 at a time. It refuses to start if `path` exists, unless `fill_gaps`, in which case it only calls keys missing from `recorded_keys(path)` and never redraws an existing one. Before calling, it prints the number of calls and an estimate at gpt-4o-mini rates. `--summary` replays every story with `RecordedProvider` (`pace_seconds=0`) and prints a markdown table: story title, broke, fixed, unstable, couldn't run, verdict title, p-value. That table is the only source for numbers in the README and UI.

- [ ] **Step 1: Write the failing tests** with a FakeProvider and `tmp_path`:
  - `test_record_writes_every_key_once`: a two-example dataset monkeypatched in → `4 prompts × 2 × 3 = 24` lines; no duplicate keys.
  - `test_refuses_to_overwrite`: a second `record(..., fill_gaps=False)` raises without calling the provider.
  - `test_fill_gaps_only_calls_missing`: delete 3 lines, `fill_gaps=True` → exactly 3 calls.
- [ ] **Step 2: Run.** `uv run pytest tests/test_record_demo.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** → PASS.
- [ ] **Step 5: Real recording (uses Eugene's OpenAI key, about $0.20; run once).** `uv run python -m promptdiff.record_demo` → expect `1440 calls` and no errors left; if some errored after retries, run `--fill-gaps` (not a fresh recording). Then `uv run python -m promptdiff.record_demo --summary` and save the printed table into the PR description.
- [ ] **Step 6: Commit.** `git add src/promptdiff/record_demo.py tests/test_record_demo.py demo/recordings/answers.jsonl && git commit -m "Record the demo once: 4 prompts x 120 emails x 3 runs"`

### Task 11: The API

**Files:**
- Create: `src/promptdiff/api/__init__.py`, `src/promptdiff/api/app.py`, `src/promptdiff/api/sse.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Tasks 2–10.
- Produces:
  - `sse.encode(event: Event) -> str` = `f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"`
  - `class CompareRequest(BaseModel): story: str | None = None; old_prompt: str | None = None; new_prompt: str | None = None; examples: str | None = None; examples_format: Literal["csv", "jsonl"] = "csv"; runs: int = Field(3, ge=1, le=5)`
  - `create_app(mode: Literal["local", "hosted"], *, provider_factory: Callable[[], Provider] | None = None, recordings_path: Path = DEMO_DIR / "recordings" / "answers.jsonl", cache_path: Path | None = REPO_ROOT / ".promptdiff" / "cache.sqlite") -> FastAPI`
  - module-level `app = create_app(os.environ.get("PROMPTDIFF_MODE", "local"))`; in local mode it calls `dotenv.load_dotenv()` first.

Routes:
- `GET /api/health` → `{"ok": true, "mode": mode}`
- `GET /api/stories` → list of `{id, title, description, old_name, new_name}`
- `POST /api/compare`:
  - `story` set → unknown id: 404. Otherwise replay with `RecordedProvider(recordings_path)`, `runs=3`, `pace_seconds=20 / len(examples)`, no cache.
  - own data in hosted mode → 403 `{"detail": "This hosted copy only replays the demo. Run promptdiff on your own machine to test your own prompts."}`
  - own data in local mode → `load_prompt` ×2, `check_same_labels`, `load_examples` against the old prompt; any `PromptError`/`ExamplesError` → 422 `{"errors": [...]}` (every problem). Then `provider_factory()` (default `OpenAIProvider(make_openai_client())`); `MissingCredentialsError` → 400 `{"detail": <its message>}`. All of this happens before streaming starts.
  - success → `StreamingResponse(media_type="text/event-stream", headers={"Cache-Control": "no-cache"})` over `sse.encode` of `run_comparison`.
- Local mode only: if `REPO_ROOT / "public"` exists, mount it at `/` with `StaticFiles(html=True)` after the API routes. Hosted mode never mounts it (Vercel serves `public/` itself).

- [ ] **Step 1: Write the failing tests** with `httpx.AsyncClient(transport=ASGITransport(app))` and a small recordings fixture written by a FakeProvider + RecordingProvider in `tmp_path`:
  - `test_health_reports_mode`
  - `test_stories_listed`: three ids in order `auth_rule`, `model_switch`, `password_rule`.
  - `test_story_streams_started_examples_finished`: with `create_app("hosted", recordings_path=fixture)` and a story patched to two examples, the body parses into `started`, 2× `example`, `finished`, in that order.
  - `test_hosted_refuses_own_data` → 403 with the exact detail.
  - `test_validation_errors_are_422_with_all_problems`
  - `test_missing_key_is_400_before_streaming` (`monkeypatch.delenv("OPENAI_API_KEY")`, default factory)
  - `test_local_own_data_streams` with a FakeProvider factory and a 2-row CSV.
- [ ] **Step 2: Run.** `uv run pytest tests/test_api.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** → PASS. Manual check: `uv run uvicorn promptdiff.api.app:app --reload`, then `curl -N -X POST localhost:8000/api/compare -H 'content-type: application/json' -d '{"story":"auth_rule"}'` prints events for about 20 seconds.
- [ ] **Step 5: Commit.** `git commit -m "Stream comparisons as server-sent events from one request"`

### Task 12: Frontend skeleton and stream client

**Files:**
- Create: `web/` via `npm create vite@latest web -- --template react-ts`, then `web/vite.config.ts` (build `outDir: "../public"`, `emptyOutDir: true`; dev `server.proxy` `/api` → `http://127.0.0.1:8000`; Vitest `environment: "jsdom"`), `web/src/types.ts`, `web/src/api.ts`, `web/src/sse.ts`
- Test: `web/src/sse.test.ts`, `web/src/api.test.ts`

**Interfaces:**
- Consumes: the JSON shapes of Task 9's models and Task 11's routes.
- Produces:
  - `types.ts`: TypeScript mirrors of `RunAnswer`, `VersionResult`, `ExampleResult`, `Verdict`, `ComparisonResult`, the four events (`StreamEvent` union on `type`), `Story`, `CompareRequest`. Field names identical to the Python models.
  - `sse.ts`: `class SSEParser { push(chunk: string): StreamEvent[] }`, splitting on blank lines and joining `data:` lines, keeping partial input between pushes.
  - `api.ts`: `getHealth(): Promise<{ ok: boolean; mode: "local" | "hosted" }>`, `getStories(): Promise<Story[]>`, `streamCompare(body: CompareRequest, onEvent: (e: StreamEvent) => void, signal?: AbortSignal): Promise<void>` (a `fetch` POST; a non-OK response throws `ApiError { status: number; detail?: string; errors?: string[] }`; otherwise reads `response.body` through `TextDecoder` and `SSEParser`).
- Dev dependencies: `vitest`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`.

- [ ] **Step 1: Write the failing tests:**
  - `sse.test.ts`: one event split across three `push` calls at arbitrary byte offsets comes out exactly once; two events in one chunk come out in order.
  - `api.test.ts`: with `fetch` stubbed, a 422 response rejects with `ApiError` whose `errors` equals the body's list; a streamed body calls `onEvent` with `started`, `example`, `finished`.
- [ ] **Step 2: Run.** `npm --prefix web test -- --run` → FAIL.
- [ ] **Step 3: Implement.** Delete the Vite starter's demo content.
- [ ] **Step 4: Run.** `npm --prefix web test -- --run` → PASS; `npm --prefix web run build` → writes `public/`; `npx --prefix web tsc -b` clean.
- [ ] **Step 5: Commit.** `git commit -m "Add the React app shell and a streaming client for the API"`

### Task 13: Results page

**Files:**
- Create: `web/src/state.ts`, `web/src/format.ts`, `web/src/components/VerdictBanner.tsx`, `FilterChips.tsx`, `ResultsTable.tsx`, `ExampleDetail.tsx`, `web/src/pages/ResultsPage.tsx`, `web/src/styles.css`
- Test: `web/src/state.test.ts`, `web/src/format.test.ts`, `web/src/components/components.test.tsx`

**Interfaces:**
- Consumes: `types.ts`, `streamCompare`.
- Produces:
  - `state.ts`: `type RunState = { status: "idle" | "running" | "finished" | "aborted" | "error"; started?: StartedEvent; rows: ExampleResult[]; result?: ComparisonResult; message?: string; filter: Set<Outcome> }`; `initialState`; `resultsReducer(state: RunState, action: StreamEvent | { type: "error"; message: string } | { type: "toggle"; outcome: Outcome }): RunState`. On `finished`, `filter` becomes `{broke, fixed, unstable}`; before that it holds all six outcomes.
  - `format.ts`: `summarizeAnswers(answers: RunAnswer[]): string` (`"account ×3"`, `"billing ×2, general ×1"`, invalid shown as `"invalid"`, errors as `"error"`), `OUTCOME_LABELS: Record<Outcome, string>` (`Broke`, `Fixed`, `Unstable`, `Still right`, `Still wrong`, `Couldn't run`).
  - `VerdictBanner({ verdict })`: root element has class `verdict verdict-${kind}` (`kind` with `_` → `-`); CSS colours `worse` red, `better` green, `cant-tell` amber, `no-change` neutral, `incomplete` grey; shows `title` in bold, then `sentence`, then `"{unstable} unstable"`.
  - `FilterChips({ counts, filter, onToggle })`, `ResultsTable({ rows, filter, onSelect })` (columns per spec §6 sketch; notes `2nd person said X` when `second_opinion` is set and differs from `expected`, `answers varied` when either version's `answers_varied`, and `answer changed` when `answer_changed`), `ExampleDetail({ row, onClose })` (inputs, expected + other acceptable, each version's answers per run with extras under a "not graded" label, second opinion, and the sentence `Broke, but a second person agreed with the AI's new answer.` when `second_opinion_agrees_with_new`).
  - `ResultsPage({ request, onBack })`: starts `streamCompare` on mount (abort on unmount), shows the header, a progress bar `done / total`, the `Replaying a recorded run` label when `started.replay`, then the banner when finished, chips, table and detail panel.

- [ ] **Step 1: Write the failing tests:**
  - `state.test.ts`: `started` → `running`; two `example` events → 2 rows; `finished` → filter equals `{broke, fixed, unstable}`; `toggle` adds and removes.
  - `format.test.ts`: the three `summarizeAnswers` strings above.
  - `components.test.tsx`: `VerdictBanner` for `cant_tell` has class `verdict-cant-tell` and no class containing `better` or `green`; `ExampleDetail` shows the second-person sentence only when the flag is true; `ResultsTable` with filter `{broke}` renders only broke rows.
- [ ] **Step 2: Run.** `npm --prefix web test -- --run` → FAIL.
- [ ] **Step 3: Implement.** Plain CSS in `styles.css`; no component library.
- [ ] **Step 4: Run.** → PASS; `tsc -b` clean.
- [ ] **Step 5: Commit.** `git commit -m "Show results live: verdict banner, filters, table and detail panel"`

### Task 14: Start page and wiring

**Files:**
- Create: `web/src/pages/StartPage.tsx`
- Modify: `web/src/App.tsx`
- Test: `web/src/pages/StartPage.test.tsx`

**Interfaces:**
- Consumes: `getHealth`, `getStories`, `CompareRequest`, `ResultsPage`.
- Produces: `StartPage({ mode, stories, onStart: (req: CompareRequest) => void })`; `App` loads health and stories, shows `StartPage`, then `ResultsPage` for the chosen request with a Back button.

`StartPage` shows a "Try the demo" card per story (title + description, button `Run this demo`) and, only when `mode === "local"`, a "Use your own" form: old prompt and new prompt (file input or paste), examples file (file input or paste) with format `csv`/`jsonl` (preset from the file extension), runs per version 1–5 (default 3, with the note `With 1 run, unsteady answers can't be detected.` when 1). In hosted mode it shows instead: `This hosted copy replays recorded runs. To test your own prompts, run promptdiff on your own machine` with a link to the README's setup section. A 422 from the server shows every listed problem; a 400 shows its detail.

- [ ] **Step 1: Write the failing tests:**
  - `test hosted mode hides own-data form`: with `mode="hosted"`, no element labelled "Old prompt" and the hosted note is present.
  - `test demo button sends the story`: clicking `Run this demo` on `auth_rule` calls `onStart({ story: "auth_rule", runs: 3, examples_format: "csv" })`.
  - `test one run shows the note`
- [ ] **Step 2: Run.** `npm --prefix web test -- --run` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** → PASS. Manual check: `npm --prefix web run build`, `uv run uvicorn promptdiff.api.app:app`, open `http://127.0.0.1:8000`, run all three demos and one own-data run with a 5-row CSV.
- [ ] **Step 5: Commit.** `git commit -m "Add the start page: three demo stories and your own files"`

### Task 15: Deploy the hosted copy

**Files:**
- Create: `vercel.json`
- Modify: `README.md` (hosted link)

**Interfaces:**
- Consumes: the whole app; `PROMPTDIFF_MODE=hosted`.

- [ ] **Step 1: Eugene connects the repo to his Vercel account** (free Hobby plan) and sets the project environment variable `PROMPTDIFF_MODE=hosted`. No `OPENAI_API_KEY` is added there.
- [ ] **Step 2: Write `vercel.json`:** `buildCommand` `cd web && npm ci && npm run build` (output lands in `public/`, which Vercel serves from its CDN); the FastAPI function's `maxDuration` set to 60; make sure `data/v1/`, `demo/prompts/` and `demo/recordings/` are included in the function bundle (`includeFiles` if the default bundle leaves them out).
- [ ] **Step 3: Deploy a preview and check it.** `curl https://<preview>/api/health` → `{"ok":true,"mode":"hosted"}`; `curl -N -X POST https://<preview>/api/compare -H 'content-type: application/json' -d '{"story":"auth_rule"}'` → events arrive over about 20 seconds, ending in `finished`; an own-data POST → 403. Open the page and run all three demos.
- [ ] **Step 4: Promote to production** once the preview passes, and put the URL at the top of the README.
- [ ] **Step 5: Commit.** `git commit -m "Deploy a replay-only hosted copy on Vercel"`

### Task 16: README and the layer-1 gate

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Write the README:** what it is, in two sentences; the hosted link; the three stories with the numbers from Task 10's `--summary` table, pasted, never retyped; how the verdict works (the coin-flip test, the 6-flip limit); running it locally (`uv sync`, `cp .env.example .env`, add the key, `npm --prefix web ci && npm --prefix web run build`, `uv run uvicorn promptdiff.api.app:app`); the examples and prompt file formats (spec §8); what was kept, simplified and dropped from V1 (spec §12), with a link to V1; the structured-output limitation (spec §8.1).
- [ ] **Step 2: Full check.** `uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run mypy src && npm --prefix web test -- --run && npx --prefix web tsc -b && npm --prefix web run build` → all pass.
- [ ] **Step 3: Commit.** `git commit -m "Write the README for layer 1"`
- [ ] **Step 4: Layer-1 gate.** Claude quizzes Eugene on the layer-1 code, interview-style (explain-back), and grades the answers against the code. Layer 2's plan starts only after Eugene can explain layer 1 (spec §15).

---

## Pull requests

Each PR is one reviewable topic with a plain-English description. If the previous PR isn't merged yet, the next one is branched from it and says so.

| PR | Tasks | Topic |
|---|---|---|
| 1 | 1–4 | Project, V1 data, prompt and examples files, demo data |
| 2 | 5–6 | The decision logic: outcomes and the verdict |
| 3 | 7–9 | Providers and the runner |
| 4 | 10 | The demo recording (includes the `--summary` table) |
| 5 | 11 | The API |
| 6 | 12–14 | The frontend |
| 7 | 15–16 | Hosted copy and README |
