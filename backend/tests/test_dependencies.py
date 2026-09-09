"""requirements.txt and pyproject.toml must agree on what's installed.

The Docker build installs from `pyproject.toml` alone (`Dockerfile`: "There is
no requirements.txt"). `requirements.txt` exists only for tooling that expects
it and is kept in step "by hand" per its own header comment - which is exactly
how `yfinance` ended up listed in `requirements.txt` with a comment claiming it
backs `MARKET_ADAPTER=yfinance`, while `pyproject.toml` never listed it at all.
Nothing failed until someone actually set `MARKET_ADAPTER=yfinance` in
production and the container crash-looped on `ModuleNotFoundError` at import
time - the exact "implemented and tested, wired to nothing" failure mode
CLAUDE.md warns about, just at the packaging layer instead of the code layer.
"""

from __future__ import annotations
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def _package_name(spec: str) -> str | None:
    spec = spec.split("#", 1)[0].strip()
    if not spec or spec.startswith("-"):
        return None
    match = _NAME.match(spec)
    return match.group(0).lower().replace("_", "-") if match else None


def _requirements_packages() -> set[str]:
    text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    names = (_package_name(line) for line in text.splitlines())
    return {n for n in names if n}


def _pyproject_packages() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    specs = list(data["project"]["dependencies"])
    for extra in data["project"]["optional-dependencies"].values():
        specs.extend(extra)
    # `[extra]` markers (e.g. "uvicorn[standard]") and version pins both sit
    # after the bare name, and `_package_name` already strips them.
    names = (_package_name(re.sub(r"\[[^\]]*\]", "", s)) for s in specs)
    return {n for n in names if n}


def test_every_requirements_txt_package_is_actually_installed_by_pyproject():
    """A package can live in requirements.txt "for tooling" only if the real
    build - pyproject.toml - installs it too. One listed nowhere the Docker
    build reads is a dependency that silently isn't there."""
    missing = _requirements_packages() - _pyproject_packages()

    assert not missing, (
        f"in requirements.txt but not installed by pyproject.toml: {sorted(missing)} - "
        "the Docker image never gets these; add them to [project.dependencies] "
        "or [project.optional-dependencies] in pyproject.toml"
    )
