# Working on AlphaDesk

Read this before touching the code. It is short on purpose, and everything in
it was learned by getting it wrong here first.

---

## The one rule that matters

**Algorithms produce every number. The LLM produces judgement and prose.**

No model scores a stock, orders a list, or invents a ticker. If you are about to
ask a model for something that ends up in a recommendation, stop — it belongs in
`algo/` as arithmetic, or it does not belong.

The corollary bites often: a model asked for "ten chemical stocks" returns
plausible symbols that do not exist or were delisted. A recommendation for an
unbuyable stock is worse than no recommendation. **Filter the real universe;
never generate from it.**

---

## Implemented ≠ wired

The most expensive mistake made here: eleven modules were written, unit tested,
reported as done — and imported by nothing. They were correct code that never
ran, including two security controls reported as closed.

Unit tests cannot catch this. They import the module themselves, so they pass
whether or not the product uses it.

- Before claiming anything is done, **find its caller.**
- `tests/test_no_dead_modules.py` walks the import graph and fails if a
  load-bearing module loses its caller. Add to `LOAD_BEARING` when you add one.
- It also holds `PUBLIC_ROUTES`. A new endpoint with no auth dependency fails
  the suite until someone deliberately allowlists it. That is the point.

---

## Tests: fewer, and about behaviour

Do not write a test per function. Write a test per **thing that can break and
would matter**. A good test names the failure in its docstring:

```python
def test_a_disabled_trigger_is_not_delivered():
    """The headline failure: a user turns off stop-loss alerts and receives
    them anyway."""
```

Worth writing:
- **The null.** Run the estimator on data with nothing in it and require it to
  say so. Two estimators shipped badly calibrated here — the Hurst bands
  labelled 53% of random walks as trending, CUSUM false-alarmed on 59%. Only a
  null test finds that.
- **Published constants.** Beneish weights, Altman coefficients, t-distribution
  critical values. A transcription error still looks plausible.
- **The refusal.** That too little data returns "cannot say" rather than a
  confident number.
- **Isolation.** One user must not see another's anything.

Not worth writing: getters, `to_dict`, a test that restates the implementation,
a second test of the same branch with different numbers.

**Tests must be hermetic.** `tests/conftest.py` forces the in-process store, so
the suite does not depend on whether a database happens to be running locally.
Opt into Postgres explicitly with `ALPHADESK_TEST_POSTGRES=1`.

---

## Token discipline

The suite takes ~6.5 minutes. Reading files you already read costs more than
the edit.

- **Never re-read a file you just edited.** `Edit`/`Write` error if they fail.
- **Grep for the line, not the file.** `grep -n "def thing" -A 8` beats reading
  400 lines.
- **Run the full suite in the background** (`run_in_background: true`) and do
  other work while it runs. Run one test file in the foreground.
- **Batch independent commands** into one call.
- Trust `ruff check` over reading for style.

---

## Editing traps in this repo

These cost real time. All three are live.

**1. Source files are CRLF.** A multi-line `str.replace()` in a Python patch
script silently matches nothing and reports success. Symptom: "my change had no
effect."

> Use the `Edit` tool, or splice by line number:
> ```python
> lines = path.read_text(encoding="utf-8").split("\n")
> lines[start:end] = new_lines
> ```

**2. Heredocs mangle regex escapes.** `\\b` inside `<<'PY'` arrives as `\b` or
vanishes. Word boundaries disappear and the logic quietly changes meaning.

> Build them: `B = chr(92) + "b"`. Or write the patch script with the `Write`
> tool instead of a heredoc.

**3. Stale `__pycache__` masks edits.** `inspect.getsource` reads the updated
`.py` while Python executes old bytecode, so the code you are reading is not the
code that ran.

> `find . -type d -name __pycache__ -prune -exec rm -rf {} +`

---

## Running it

Everything is containerised. No local Python or Node needed.

```bash
make stack        # build + run: db, redis, migrate, api, ui
make logs         # follow
make typecheck    # frontend tsc, in a container
make stack-down
```

- UI `http://localhost:5173` · API `http://localhost:8000/docs`
- The app runs **without** Postgres or Redis — it falls back to in-process and
  says so in the logs. Do not add a hard dependency on either.
- `migrate` is a gate: the API waits for it, so a fresh volume comes up
  migrated instead of crashing on the first query that touches a table.
- Both bind mounts need **polling** to reload — a Windows filesystem does not
  deliver inotify events to Linux containers. `WATCHFILES_FORCE_POLLING` for
  uvicorn, `usePolling` for Vite. Without them you edit files and serve stale
  code.

**Schema changes** go in a new `db/migrations/00N_*.sql`, always idempotent,
always ending with the `schema_migrations` insert. Never edit an applied one.

---

## Honesty rules

This product tells people where to put money. These are not style preferences.

**Say what you did not do.** "Implemented and tested" and "runs" are different
claims. Only the second is worth anything.

**`None` is not `0.0`.** `0.0` reads as "measured, and found nothing". `None`
says "did not measure". Confusing them turns a data outage into a confident
opinion — a missing filing became a bankruptcy call that way.

**Refuse rather than widen.** A query matching nothing must return nothing and
say which filter emptied the list. Returning the whole universe and labelling it
a result is the worst available outcome. Below ~15 names there is no
cross-sectional ranking; say so instead of calling ten-of-twelve a Top 10.

**Correct for multiple testing.** Seven factors tested together means a p-value
of 0.045 is exactly what noise produces. `algo/ic.py` has Benjamini-Hochberg —
use it. A negative IC is *inverted*, not weak, and that is the louder finding.

**Do not fit to the mock.** Every number in this repo came from synthetic data.
If a result looks good, that is not evidence. Never tune a threshold to make the
mock happy.

**Never attach fabricated distress to a real company.** The synthetic
bad-books fixtures are `ZZINSOLV` / `ZZAGGRES` for a reason. A made-up fraud
signal on a real name is defamatory the moment it reaches a screenshot.

**Advisory only.** There is no order-placement path and there never will be.
`tests/test_architecture.py` enforces it — a new adapter method must be
allowlisted after someone confirms it is read-only.

---

## Where things live

```
backend/alphadesk/
  algo/        the arithmetic — factors, ranking, risk, IC, portfolio, signals
  agents/      the LLM layer — evidence packs in, cited prose out
  compute/     indicators, patterns, regime, screener
  services/    cycle (the spine), portfolio, backtest, search, themes
  data/        store, corporate actions, lifecycle, retention, ingest quality
  api/         routes, middleware, websocket
frontend/src/  pages, components, lib (auth, http, ws)
docs/          PROJECT_SPEC · GAPS · ALGORITHMS · COMPLIANCE
```

`services/cycle.py` is the spine: 500 → screen → rank → analysts → chief →
gates → book. Read it first.

---

## The standing caveat

**Nothing in this system has touched real market data.** Every accuracy number,
learned weight and calibration curve came from a synthetic feed. Honest
readiness is ~3/10, and only real data moves it — not more algorithms.

The IC framework already reports that **no factor survives correction for
multiple testing** on this data. Build accordingly.
