"""Readable text from a fetched web page (G7).

`fetch_document` returns the page as text with the injection scan already applied and an
untrusted-data wrapper around it - but for HTML that text is the raw markup: on real pages 250 KB
to 1.2 MB, almost all of it scripts, styles and navigation. A model shown the first 600 characters
sees only the wrapper. This keeps the visible text and its block structure and nothing else.

Deterministic, standard library only. It does not decide what is relevant and it does not
summarise; it removes markup. What the model concludes from the text is the model's job, and is
cited.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from alphadesk.security.fetch import UNTRUSTED_FOOTER, UNTRUSTED_HEADER

MAX_READABLE_CHARS = 8000
MIN_LINE_CHARS = 25
MIN_LINE_WORDS = 3

_SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "head", "nav", "footer", "form"}
_BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
          "table", "ul", "ol", "dd", "dt", "blockquote", "pre", "header", "main", "aside"}


class _Extract(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.in_title = False
        self.title: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in _SKIP:
            self.skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.skip:
            self.parts.append(data)


def unwrap(text: str) -> str:
    """Drop the untrusted-data wrapper `fetch_document` adds (it is re-applied at render time)."""
    inner = text
    if inner.startswith(UNTRUSTED_HEADER):
        inner = inner[len(UNTRUSTED_HEADER):]
        if inner.startswith("SOURCE:"):
            inner = inner.split("\n", 1)[1] if "\n" in inner else ""
    if inner.rstrip().endswith(UNTRUSTED_FOOTER.strip()):
        inner = inner.rstrip()[: -len(UNTRUSTED_FOOTER.strip())]
    return inner


def readable(text: str, limit: int = MAX_READABLE_CHARS) -> str:
    """The visible text of `text` (HTML or plain), title first, boilerplate lines dropped."""
    body = unwrap(text)
    if "<" not in body or not re.search(r"<(html|body|div|p|table|script)\b", body, re.I):
        lines = body.splitlines()                      # already plain text (a filing, a PDF)
        title = ""
    else:
        parser = _Extract()
        try:
            parser.feed(body)
            parser.close()
        except Exception:
            pass                                        # take whatever was parsed
        title = re.sub(r"\s+", " ", "".join(parser.title)).strip()
        lines = "".join(parser.parts).splitlines()

    kept: list[str] = [title] if title else []
    previous = ""
    for raw in lines:
        line = re.sub(r"[ \t ]+", " ", raw).strip(" |")
        if len(line) < MIN_LINE_CHARS or len(line.split()) < MIN_LINE_WORDS or line == previous:
            continue
        kept.append(line)
        previous = line
    out = "\n".join(kept)
    return out[:limit]
