"""Suite-wide safety rails.

One rail, and it exists because the alternative was discovered the hard way.
`regressor alert` loads the gitignored `.env` on its delivery path, exactly as
`run` does for the provider key. On a developer's machine that file really
holds a Slack webhook - so a test that reached the delivery path without
isolating the environment would post to a real channel, and it would do it on
every `pytest` run rather than once.

The fixture below neutralises both halves of that for every test that is not
marked `live`: the loader cannot read `.env`, and the variable is empty unless
the test sets it deliberately. `live` tests are exempt because calling the real
provider is the whole point of them, and they are skipped by default.
"""

import pytest

from regressor.alerts import ENV_WEBHOOK


@pytest.fixture(autouse=True)
def no_real_webhook(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real Slack webhook out of every test that is not `live`."""
    if request.node.get_closest_marker("live") is not None:
        return
    monkeypatch.setattr("regressor.cli.load_dotenv", lambda **_: False)
    monkeypatch.delenv(ENV_WEBHOOK, raising=False)
