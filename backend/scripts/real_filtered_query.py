"""Run real filtered-Top-10 queries end to end: real market data, real model, real route.

    python scripts/real_filtered_query.py "top 10 chemical mid-tier" [out.json]
    python scripts/real_filtered_query.py "query one|query two|query three" [out_dir]

Several queries separated by "|" run in ONE process, so the whole-universe metrics walk (about
460 Yahoo calls) is paid once - running the script repeatedly is how the IP got rate-limited.

Needs network, a working model key, and MARKET_ADAPTER (defaults to yfinance here). Choose the
provider and models with environment variables so nothing secret is read or printed, e.g.

    LLM_PROVIDER=openrouter CHIEF_MODEL=nvidia/nemotron-3-super-120b-a12b:free \
    ANALYST_MODEL=... FALLBACK_MODEL=... RESEARCH_CONCURRENCY=2 python scripts/real_filtered_query.py ...

Prints each result; optionally writes JSON (a file for one query, a directory for several). This is
the "verified against a real model" run: it shows one query on one day, not that the model is good.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MARKET_ADAPTER", "yfinance")

from fastapi.testclient import TestClient  # noqa: E402

from alphadesk.api import app as app_module  # noqa: E402
from alphadesk.security.auth import Role  # noqa: E402


def run_one(client, headers: dict, query: str) -> dict | None:
    started = time.perf_counter()
    response = client.post("/api/picks/filtered", json={"query": query}, headers=headers, timeout=900)
    elapsed = time.perf_counter() - started
    body = response.json()

    # A partial answer finishes behind the request; wait for it (bounded).
    request_id = body.get("request_id")
    deadline = time.time() + 900
    while body.get("status") == "partial" and time.time() < deadline:
        time.sleep(3)
        body = client.get(f"/api/picks/filtered/{request_id}", headers=headers).json()

    print(f"\n=== {query!r}\nHTTP {response.status_code} in {elapsed:.1f}s  |  status={body.get('status')}")
    if response.status_code != 200:
        print(json.dumps(body, indent=2)[:1500])
        return None

    read = body["read_as"]
    print(f"read as: {read['text']!r}  source={read['source']}  sources={read.get('sources')}")
    print(f"filters: {read['filters']}")
    if read["ignored"]:
        print("ignored:", read["ignored"])
    if body.get("size_bands"):
        print("size   :", body["size_bands"].get("label"), "|", body["size_bands"].get("warning"))
    print("label  :", body["label"])
    print("message:", body["message"])
    print("meta   :", body["meta"])
    for row in body["rows"]:
        verdict = row["research"]
        concerns = "; ".join(f"{c['claim']} {c['cites']}" for c in verdict["concerns"])
        print(f"  {row['rank']:>2} (algo {row['algo_rank']:>2}) {row['symbol']:<12} "
              f"{row['action']:<17} research={verdict['verdict']:<11} {concerns[:110]}")
    for row in body["rejected"]:
        print(f"  REJECTED (algo {row['algo_rank']}) {row['symbol']}: {row['reason'][:90]} "
              f"{[c['cites'] for c in row['concerns']]}")
    closest = body["closest"]
    if closest["options"]:
        print("closest matches (NOT matching the query):", closest["emptied_by"])
        for option in closest["options"]:
            print(f"  - {option['label']}: {option['count']} names {option['symbols'][:12]}")
    if body["unrankable"]:
        print("matched but unrankable:", body["unrankable"])
    return body


def _use_stored_files() -> None:
    """On a machine with no Postgres the stored tags and facts live in JSON files
    (`tag_companies_run.py`, `tag_company_facts_run.py`). Point the startup loaders at them with
    ALPHADESK_TAGS_FILE / ALPHADESK_FACTS_FILE so they are in place before the first walk."""
    tags_file, facts_file = os.environ.get("ALPHADESK_TAGS_FILE"), os.environ.get("ALPHADESK_FACTS_FILE")
    if tags_file:
        from alphadesk.data.company_tags import CompanyTags

        async def load_tags(self) -> int:
            return self.load_file(tags_file)
        CompanyTags.load = load_tags
    if facts_file:
        from alphadesk.data.company_facts import CompanyFactsIndex

        async def load_facts(self) -> int:
            return self.load_file(facts_file)
        CompanyFactsIndex.load = load_facts


def _count_model_calls() -> dict:
    """Which model actually answered: the fallback ladder hides it (a verdict's `model` field is the
    configured one, not the one that replied), so count every call by model and outcome."""
    from alphadesk.agents.base import LLMClient

    tally: dict[str, dict[str, int]] = {}
    original = LLMClient._openai_compat_call

    async def counted(self, http_base, http_key, model, *args, **kwargs):
        slot = tally.setdefault(model, {"ok": 0, "failed": 0})
        try:
            text = await original(self, http_base, http_key, model, *args, **kwargs)
        except BaseException:
            slot["failed"] += 1
            raise
        slot["ok"] += 1
        return text

    LLMClient._openai_compat_call = counted
    return tally


def main(queries: list[str], out: str | None) -> None:
    _use_stored_files()
    tally = _count_model_calls()
    password = "Str0ng!Passphrase42"
    with TestClient(app_module.app) as client:
        email = "real-run@example.com"
        client.post("/api/auth/register", json={"email": email, "password": password})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = client.post("/api/auth/login", json={"email": email, "password": password}
                            ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        for index, query in enumerate(queries, start=1):
            body = run_one(client, headers, query)
            if body is not None and out:
                target = Path(out)
                if len(queries) > 1:
                    target.mkdir(parents=True, exist_ok=True)
                    target = target / f"q{index:02d}.json"
                target.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print("\nmodel calls (every call, by the model that was asked):", json.dumps(tally))


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else "top 10 chemical companies"
    main([q.strip() for q in raw.split("|") if q.strip()], sys.argv[2] if len(sys.argv) > 2 else None)
