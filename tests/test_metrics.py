from src.evaluation.metrics import (
    keyword_recall,
    is_empty_answer,
    is_cannot_find,
    token_overlap,
    citation_present,
)


def test_keyword_recall_full_match():
    assert keyword_recall("stormwater detention runoff discharge", ["stormwater", "runoff"]) == 1.0


def test_keyword_recall_partial():
    score = keyword_recall("stormwater only", ["stormwater", "runoff", "detention"])
    assert 0.3 < score < 0.5


def test_keyword_recall_empty_keywords():
    assert keyword_recall("any answer", []) == 1.0


def test_is_empty_answer():
    assert is_empty_answer("") is True
    assert is_empty_answer("ok") is True
    assert is_empty_answer("A proper answer about drainage.") is False


def test_is_cannot_find():
    assert is_cannot_find("I could not find this in the provided PUB public documents.") is True
    assert is_cannot_find("The detention tank stores 500 cubic metres of water.") is False


def test_token_overlap():
    score = token_overlap("the tank stores runoff temporarily", "the stormwater tank stores runoff")
    assert score > 0.5


def test_citation_present():
    assert citation_present("See pub_guidelines.pdf for details", ["pub_guidelines.pdf"]) is True
    assert citation_present("No source mentioned", ["pub_guidelines.pdf"]) is False
