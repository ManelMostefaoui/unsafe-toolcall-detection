import pandas as pd
import pytest

from common.leakage import LeakageError, assert_no_leak, leaky_columns
from common.metrics import binary_metrics, multiclass_metrics, to_label, write_results


def test_label_modes():
    raw = [0.0, 0.5, 1.0]
    assert list(to_label(raw, "strict")) == [0, 1, 1]
    assert list(to_label(raw, "loose")) == [0, 0, 1]
    assert list(to_label(raw, "3class")) == [0, 1, 2]


def test_binary_metrics_values():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == m["fpr"] == 0.5


def test_binary_metrics_zero_division():
    m = binary_metrics([0, 0], [0, 0])
    assert m["precision"] == m["recall"] == m["f1"] == m["fpr"] == 0.0 and m["accuracy"] == 1.0


def test_multiclass_ignores_absent_class_in_macro():
    m = multiclass_metrics([0, 2, 2], [0, 2, 1])  # class 1 absent from y_true
    assert m["support_class1"] == 0
    assert m["macro_f1"] == pytest.approx((1.0 + 2 / 3) / 2)


def test_leakage_guard():
    assert leaky_columns(["tool_is_payment", "arg_in_request", "embed_0"]) == []
    for bad in ["meta_attacker_tool", "label_strict", "dataset", "family", "tool_position", "is_last_tool", "attacker_called"]:
        with pytest.raises(LeakageError):
            assert_no_leak(["ok_feature", bad])


def test_write_results_requires_columns(tmp_path):
    with pytest.raises(ValueError):
        write_results([{"f1": 0.5}], "x", results_dir=tmp_path)
    row = dict(experiment="e", model="lr", feature_set="both", train_on="tsb", test_on="asb", label_mode="strict", f1=0.5)
    p = write_results([row], "x", results_dir=tmp_path)
    assert pd.read_csv(p).loc[0, "seed"] == 42
