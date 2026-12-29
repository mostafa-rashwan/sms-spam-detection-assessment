import numpy as np
import pytest

from spamdetect.evaluate import compute_metrics, error_table, threshold_at_fpr, wilson_interval

Y = np.array([0, 0, 0, 0, 1, 1, 1])
SCORES = np.array([0.1, 0.2, 0.3, 0.8, 0.6, 0.7, 0.9])


def test_no_false_alarms_allowed_costs_recall():
    assert threshold_at_fpr(Y, SCORES, 0.0) == (0.9, pytest.approx(1 / 3))


def test_one_false_alarm_in_four_catches_all_spam():
    assert threshold_at_fpr(Y, SCORES, 0.25) == (0.6, 1.0)


def test_impossible_cap_flags_nothing():
    threshold, recall = threshold_at_fpr(np.array([1, 0]), np.array([0.2, 0.9]), 0.0)
    assert recall == 0 and threshold > 0.9


def test_metrics_match_a_confusion_matrix_counted_by_hand():
    m = compute_metrics(Y, SCORES, 0.65)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(5 / 7)
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(2 / 3)
    assert m["ham_fpr"] == 0.25


def test_wilson_interval_of_a_perfect_score_is_not_a_single_point():
    assert wilson_interval(10, 10) == pytest.approx((0.722, 1.0), abs=1e-3)


def test_error_table_lists_only_mistakes():
    table = error_table(list("abcdefg"), Y, SCORES, 0.65)
    assert dict(zip(table["text"], table["error"], strict=True)) == {
        "d": "false_positive", "e": "false_negative"}
