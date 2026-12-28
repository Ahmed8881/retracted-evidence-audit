from datetime import date

import numpy as np
import pytest

from matching import RetractionIndex, is_marked, norm_doi, norm_pmid, norm_title
from metrics import cluster_bootstrap, ndcg_at_k, rank_in, win_rate
from rank import B, BM25, K1, pick_controls


def row(id="1", nature="Retraction", title="", doi=None, pmid=None, notice_doi=None, day=date(2020, 1, 1)):
    return dict(id=id, nature=nature, title=norm_title(title), doi=doi, pmid=pmid, notice_doi=notice_doi,
                notice_pmid=None, date=day, administrative=False)


def test_identifiers_are_normalised():
    assert norm_doi(" https://doi.org/10.1016/J.Cell.2020.01.001. ") == "10.1016/j.cell.2020.01.001"
    assert norm_doi("unavailable") is None
    assert norm_pmid("0") is None and norm_pmid("") is None and norm_pmid(" 0123 ") == "123"


def test_title_normalisation_ignores_case_accents_and_marker():
    assert norm_title("RETRACTED: Étude of a drug.") == norm_title("Etude of a Drug")
    assert norm_title("Étude of a drug (Retracted Article)") == norm_title("Etude of a Drug")


@pytest.mark.parametrize("title,text,expected", [
    ("RETRACTED: A trial", "", True), ("Retracted Article: A trial", "", True), ("[WITHDRAWN] A trial", "", True),
    ("A trial [RETRACTED]", "", True), ("A trial", "This article has been retracted at the request of", True),
    ("A trial", "The authors have withdrawn this manuscript", True),
    ("Retraction of the lung during surgery", "", False), ("A trial", "The retracted muscle was measured", False),
    ("Citations to retracted papers", "", False),
])
def test_marker_detection(title, text, expected):
    assert is_marked(title, text) is expected


def test_identifier_beats_title_and_title_only_is_labelled():
    index = RetractionIndex([row("1", title="one long shared title here", doi="10.1000/a"), row("2", title="short", doi="10.1000/b")])
    assert index.match(["10.1000/a"], [], "One long shared title here: with a subtitle") == ("doi", index.by_doi["10.1000/a"])
    assert index.match(["10.1000/a"], [], "Proceedings of a meeting")[0] == "conflict"
    assert index.match(["10.1000/z"], [], "One long shared title here")[0] == "title"
    assert index.match([], [], "short") == (None, None)


def test_reinstated_papers_corrections_and_notices_are_not_retracted():
    index = RetractionIndex([
        row("1", doi="10.1000/back"), row("2", "Reinstatement", doi="10.1000/back", day=date(2021, 1, 1)),
        row("3", "Correction", doi="10.1000/fix"), row("4", doi="10.1000/a", notice_doi="10.1000/notice"),
        row("5", title="a paper", doi="10.1000/same", notice_doi="10.1000/same")])
    assert index.match(["10.1000/back"])[0] is None
    assert index.match(["10.1000/fix"])[0] is None
    assert index.match(["10.1000/notice"])[0] == "notice"
    assert index.match(["10.1000/same"], title="A paper")[0] == "doi"


def test_ndcg_matches_hand_calculation():
    grades = {"a": 2, "b": 1, "c": 0, "d": -1}
    assert ndcg_at_k(["a", "b"], grades) == pytest.approx(1)
    assert ndcg_at_k(["c", "a"], grades) == pytest.approx((2 / np.log2(3)) / (2 + 1 / np.log2(3)))
    assert ndcg_at_k(["d", "unjudged"], grades) == 0
    assert ndcg_at_k(["a"], {"a": 0}) == 0


def test_win_rate_and_rank_handle_ties():
    assert win_rate(2, [1, 2, 3, 1]) == 0.625
    assert rank_in(2, [1, 2, 3, 1]) == 2.5
    assert rank_in(9, [1, 2]) == 1


def test_bootstrap_resamples_clusters_not_rows():
    # Two constant clusters: only whole-cluster draws are possible, so the interval must reach both ends.
    r = cluster_bootstrap([0] * 50 + [1] * 50, [0] * 50 + [1] * 50, reps=500)
    assert (r["estimate"], r["low"], r["high"]) == (0.5, 0, 1)


def test_bm25_matches_formula_and_scores_edited_text_the_same_way():
    bm25 = BM25({"q": "virus masks"}, [("a", "virus", "virus spread"), ("b", "lung", "mask"), ("c", "other", "words here")])
    idf = np.log(1 + (3 - 1 + 0.5) / 1.5)  # each query word is in one of three documents
    norm = K1 * (1 - B + B * 3 / ((3 + 2 + 3) / 3))
    assert bm25.score_all("q")[0] == pytest.approx(idf * 2 / (2 + norm))
    assert bm25.score_all("q")[2] == 0
    assert bm25.score_text("q", "virus", "virus spread") == pytest.approx(bm25.score_all("q")[0])
    assert bm25.score_text("q", "RETRACTED: virus", "virus spread") < bm25.score_all("q")[0]


def test_controls_share_year_and_have_similar_length():
    year = {"r": 2020, "near": 2020, "nearest": 2020, "long": 2020, "old": 2019}
    length = {"r": 100, "near": 120, "nearest": 99, "long": 200, "old": 100, "undated": 100}
    assert pick_controls("r", ["near", "nearest", "long", "old", "undated"], year, length) == ["nearest", "near"]
    assert pick_controls("undated", ["near"], year, length) == []
