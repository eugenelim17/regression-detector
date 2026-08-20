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

Status: session 0 scaffold. No eval logic implemented yet.
