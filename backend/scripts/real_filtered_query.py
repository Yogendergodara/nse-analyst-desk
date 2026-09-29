"""Run one real filtered-Top-10 query end to end: real market data, real model, real route.

    python scripts/real_filtered_query.py "top 10 chemical mid-tier" [out.json]

Needs network, a working model key, and MARKET_ADAPTER (defaults to yfinance here). Choose the
provider and models with environment variables so nothing secret is read or printed, e.g.

    LLM_PROVIDER=openrouter CHIEF_MODEL=nvidia/nemotron-3-super-120b-a12b:free \
    ANALYST_MODEL=... FALLBACK_MODEL=... RESEARCH_CONCURRENCY=2 python scripts/real_filtered_query.py ...

Prints the result; optionally writes it as JSON. This is the "verified against a real model"
run; it proves one query on one day, not that the model is good.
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


def main(query: str, out_path: str | None) -> None:
    password = "Str0ng!Passphrase42"
    with TestClient(app_module.app) as client:
        email = "real-run@example.com"
        client.post("/api/auth/register", json={"email": email, "password": password})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = client.post("/api/auth/login", json={"email": email, "password": password}
                            ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        started = time.perf_counter()
        response = client.post("/api/picks/filtered", json={"query": query}, headers=headers,
                               timeout=600)
        elapsed = time.perf_counter() - started
        body = response.json()

        # A partial answer finishes behind the request; wait for it (bounded).
        request_id = body.get("request_id")
        deadline = time.time() + 600
        while body.get("status") == "partial" and time.time() < deadline:
            time.sleep(3)
            body = client.get(f"/api/picks/filtered/{request_id}", headers=headers).json()

        print(f"HTTP {response.status_code} in {elapsed:.1f}s  |  status={body.get('status')}")
        if response.status_code != 200:
            print(json.dumps(body, indent=2)[:1500])
            return
        read = body["read_as"]
        print(f"read as: {read['text']!r}  source={read['source']}  filters={read['filters']}")
        if read["ignored"]:
            print("ignored:", read["ignored"])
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

        if out_path:
            Path(out_path).write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
            print("written:", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "top 10 chemical companies",
         sys.argv[2] if len(sys.argv) > 2 else None)
