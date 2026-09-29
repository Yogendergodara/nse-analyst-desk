"""Readable text from a fetched page (G7).

`fetch_document` returns raw markup for HTML: on real pages 250 KB to 1.2 MB, almost all scripts,
styles and navigation. A model shown the first characters sees only the wrapper. `readable` keeps
the visible text and its block structure and nothing else. Deterministic; no model.
"""

from __future__ import annotations

from alphadesk.agents.readable import MAX_READABLE_CHARS, readable
from alphadesk.security.fetch import wrap_untrusted


def test_html_becomes_visible_text_without_scripts_or_styles():
    page = (
        "<html><head><title>Navin Fluorine Results</title><style>.x{color:red}</style></head>"
        "<body><script>var secret='TRACKING';</script><nav>Home About Contact us today</nav>"
        "<div><p>Revenue grew 18 percent year on year in the June quarter.</p>"
        "<p>The board approved a capacity expansion at the Dahej site.</p></div></body></html>"
    )
    out = readable(page)

    assert out.splitlines()[0] == "Navin Fluorine Results"
    assert "Revenue grew 18 percent" in out and "capacity expansion" in out
    assert "TRACKING" not in out and "color:red" not in out and "Home About Contact" not in out


def test_table_rows_stay_on_one_line():
    page = (
        "<html><body><table>"
        "<tr><td>Net profit margin quarter</td><td>12.4%</td><td>11.9%</td></tr>"
        "<tr><td>Interest coverage ratio quarter</td><td>8.1</td><td>7.7</td></tr>"
        "</table></body></html>"
    )
    assert "Net profit margin quarter | 12.4% | 11.9%" in readable(page)


def test_short_boilerplate_lines_and_repeats_are_dropped():
    page = ("<html><body><div>Login</div><div>Login</div>"
            "<div>Results were announced on Tuesday evening.</div></body></html>")
    assert readable(page) == "Results were announced on Tuesday evening."


def test_plain_text_is_left_alone_and_the_wrapper_is_removed():
    wrapped = wrap_untrusted("The company reported a qualified audit opinion for the year.",
                             source="https://x")
    assert readable(wrapped) == "The company reported a qualified audit opinion for the year."


def test_the_output_is_capped():
    body = "".join(f"<p>Sentence number {i} about the business results.</p>" for i in range(2000))
    assert len(readable(f"<html><body>{body}</body></html>")) <= MAX_READABLE_CHARS


def test_broken_markup_does_not_raise():
    assert isinstance(readable("<div><p>unclosed <b>tags and <script>"), str)
    assert readable("") == ""
