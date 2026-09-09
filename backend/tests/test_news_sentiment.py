"""algo/news_sentiment.py — the lexicon scorer that replaces `None` with a real
(if crude) measurement for real-adapter headlines."""

from alphadesk.algo.news_sentiment import score_headline


def test_an_unrecognised_headline_stays_unmeasured():
    """The headline failure this module exists to avoid in the other
    direction: a headline matching nothing in the lexicon must not be called
    neutral. `None` here is what lets services/portfolio.py skip it rather
    than average in an invented zero."""
    sentiment, materiality = score_headline("Company opens new regional sales office")
    assert sentiment is None
    assert materiality is None


def test_a_positive_result_scores_positive_and_material():
    sentiment, materiality = score_headline("Firm beats estimates, posts record profit")
    assert sentiment > 0
    assert materiality >= 4


def test_a_distress_signal_scores_negative_and_highly_material():
    sentiment, materiality = score_headline("Company under investigation for accounting fraud")
    assert sentiment < -0.5
    assert materiality == 5


def test_score_is_bounded():
    sentiment, _ = score_headline(
        "fraud fraud fraud accounting fraud insolvency bankruptcy default"
    )
    assert -1.0 <= sentiment <= 1.0


def test_empty_text_is_unmeasured():
    assert score_headline("") == (None, None)
    assert score_headline(None) == (None, None)  # type: ignore[arg-type]
