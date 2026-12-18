import pytest

from outline_search.fusion import reciprocal_rank_fusion


def test_item_in_both_lists_beats_single_list_items():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d"]], k=60)
    assert fused[0][0] == "c"
    assert fused[0][1] == pytest.approx(1 / 63 + 1 / 61)


def test_scores_and_order():
    fused = dict(reciprocal_rank_fusion([["x", "y"], ["y", "x"]], k=1))
    assert fused["x"] == pytest.approx(1 / 2 + 1 / 3)
    assert fused["y"] == pytest.approx(1 / 3 + 1 / 2)


def test_tie_break_is_deterministic_best_rank_then_first_seen():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    # equal scores, equal best rank (1) -> first appearance wins
    assert [item for item, _ in fused] == ["a", "b"]


def test_empty_and_single_rankings():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert [i for i, _ in reciprocal_rank_fusion([[3, 1, 2]])] == [3, 1, 2]


def test_duplicates_within_a_ranking_count_once():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 63)
