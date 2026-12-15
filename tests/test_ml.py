import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

def test_threshold_custom_value():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]

def test_encode_labels_normalization():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_invalid():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_scaler_training_only():
    X = [[float(i), float(i*i)] for i in range(40)]
    y = [0]*28 + [1]*12
    a, b, c, d, s = ml_utils.split_and_scale(X, y)
    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert a.mean(axis=0).tolist() == pytest.approx([0, 0], abs=1e-6)


def test_confusion_counts():
    assert ml_utils.confusion_counts([1,0,1,1,0,0,1,0], [1,0,0,1,1,0,0,0]) == (3,1,2,2)


def test_precision_recall_normal():
    assert ml_utils.precision_recall([1,0,1,1,0,0,1,0], [1,0,0,1,1,0,0,0]) == (0.667,0.5)


def test_precision_recall_zero_division():
    assert ml_utils.precision_recall([1,1,0], [0,0,0]) == (0.0,0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572


def test_f1_zero():
    assert ml_utils.f1(0, 0) == 0.0


def test_ticket_cli_no_input(capsys):
    assert tickets.main([]) == 1
    assert "Usage:" in capsys.readouterr().err


def test_clean_customers_missing_speed(customers):
    assert customers["avg_speed_mbps"].isna().sum() == 31
