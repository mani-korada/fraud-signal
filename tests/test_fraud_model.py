"""Regression checks for actual model behavior, not benchmark thresholds."""
import numpy as np
import pandas as pd
import pytest

from fraud_model import SOURCE_DEMO, SOURCE_PAYSIM, drift, feature_frame, make_demo, train


@pytest.fixture(scope="module")
def model():
    return train()


def test_chronological_evaluation(model):
    assert model.report["data_source"] == SOURCE_DEMO
    parts = model.report["split"]
    assert len(parts) == 4
    assert all(a["end"] < b["start"] for a, b in zip(parts, parts[1:]))
    assert sum(x["rows"] for x in parts) == 12000
    assert model.report["training_positive_weight"] > 1
    assert 0 <= model.report["average_precision"] <= 1


def test_tree_shap_reconstructs_calibrated_prediction(model):
    rec = make_demo().iloc[-1].to_dict()
    result = model.score(rec)
    assert 0 < result["risk_score"] < 1
    assert result["flagged"] == (result["risk_score"] >= result["threshold"])
    assert result["contributions"]
    assert np.isclose(result["explanation_baseline"] +
                      sum(k["effect"] for k in result["contributions"]),
                      result["log_odds"], atol=1e-4)
    assert np.isclose(1 / (1 + np.exp(-result["log_odds"])), result["risk_score"])


def test_label_and_post_transaction_values_are_ignored(model):
    rec = make_demo().iloc[-1].to_dict()
    before = model.score(rec)
    after = model.score(dict(rec, isFraud=1-rec["isFraud"], isFlaggedFraud=1,
                             nameOrig="redacted", newbalanceOrig=0, newbalanceDest=90000))
    assert before == after


def test_invalid_transactions_fail_closed(model):
    with pytest.raises(ValueError, match="amount"):
        model.score(dict(step=1, type="PAYMENT", amount=-1))
    with pytest.raises(ValueError, match="type"):
        model.score(dict(step=1, type="OTHER", amount=1))


def test_shift_sensibility(model):
    rows = make_demo().tail(300)
    assert drift(model, [])["status"] == "insufficient_data"
    nominal = drift(model, rows.to_dict("records"))
    stressed = drift(model, rows.assign(amount=rows.amount*100, type="TRANSFER").to_dict("records"))
    assert stressed["drift_detected"]
    assert stressed["features"]["amount"]["value"] > nominal["features"]["amount"]["value"]
    assert set(nominal["features"]) == {"amount", "oldbalanceOrg", "oldbalanceDest", "type"}


def test_csv_source_and_positive_labels(tmp_path):
    file = tmp_path / "mock-paysim.csv"
    make_demo().assign(isFlaggedFraud=999).to_csv(file, index=False)
    assert train(str(file)).report["data_source"] == SOURCE_PAYSIM
    pd.DataFrame([dict(step=1, type="TRANSFER", amount=1, isFraud=3)]).to_csv(file, index=False)
    with pytest.raises(ValueError, match="confirmed binary"):
        train(str(file))

