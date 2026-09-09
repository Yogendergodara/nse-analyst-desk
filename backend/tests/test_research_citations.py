"""Research citations must point at a real source (found 2026-09-08).

`_Provider.fetch()` in `api/app.py` discarded the real article URL that
`adapter.news()` already carries and fabricated `nseindia.com/{symbol}/{i}`
instead - a page that does not exist. Every citation in every research
dossier pointed nowhere real, and nothing tested it: the endpoint appeared
only in rate-limit/timeout contract tests, never invoked end-to-end.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


def _token(client, email: str) -> str:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    return client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]


def test_research_citations_carry_a_real_dereferenceable_url(client):
    token = _token(client, "research-cite@example.com")

    resp = client.post(
        "/api/stocks/TCS/research", headers={"Authorization": f"Bearer {token}"}
    )
    assert resp.status_code == 200
    dossier = resp.json()

    if not dossier["citations"]:
        pytest.skip("mock news generator produced zero headlines for TCS this run")

    for citation in dossier["citations"]:
        url = citation["source_url"]
        assert url, "a citation with no source URL is not a citation"
        assert "nseindia.com/TCS/" not in url, (
            "fabricated placeholder URL leaked through instead of the real one"
        )
        assert url.startswith("https://mock.local/announcements/TCS/")
