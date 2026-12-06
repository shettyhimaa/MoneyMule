"""Comprehensive FastAPI backend API, schema, CORS, and edge-case tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.data_loader import BackendDataStore, get_data_store, set_data_store
from backend.main import app


@pytest.fixture(autouse=True)
def reset_store():
    """Ensure singleton BackendDataStore is restored after tests that override it."""
    yield
    set_data_store(None)
    get_data_store()


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_root_and_swagger_docs(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["message"] == "Money Mule Detection API is running"
    assert body["accounts_loaded"] == 20000
    assert body["transactions_loaded"] == 118874
    assert body["pipeline_health"]["models_available"]["best"] is True

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200
    openapi_res = client.get("/openapi.json")
    assert openapi_res.status_code == 200
    assert "/accounts/{account_id}/risk" in openapi_res.json()["paths"]


def test_accounts_list_filter_and_schema(client: TestClient):
    res = client.get("/accounts?limit=10")
    assert res.status_code == 200
    accounts = res.json()
    assert len(accounts) == 10

    required_keys = {
        "account_id",
        "name",
        "account_type",
        "risk_score",
        "risk_category",
        "investigation_status",
        "total_volume",
        "transaction_count",
    }
    for acc in accounts:
        assert required_keys.issubset(acc.keys())
        assert "isFraud" not in acc
        assert "fraudStep" not in acc
        assert 0.0 <= acc["risk_score"] <= 100.0

    # Search and risk_category filter
    top_id = accounts[0]["account_id"]
    search_res = client.get(f"/accounts?search={top_id}")
    assert search_res.status_code == 200
    assert any(a["account_id"] == top_id for a in search_res.json())

    cat_res = client.get("/accounts?risk_category=Critical%20Risk&limit=5")
    assert cat_res.status_code == 200
    assert all(a["risk_category"] == "Critical Risk" for a in cat_res.json())


def test_single_account_and_invalid_ids(client: TestClient):
    top_id = client.get("/accounts?limit=1").json()[0]["account_id"]

    ok_res = client.get(f"/accounts/{top_id}")
    assert ok_res.status_code == 200
    assert ok_res.json()["account_id"] == top_id

    missing_res = client.get("/accounts/NONEXISTENT_999999")
    assert missing_res.status_code == 404
    assert missing_res.json()["detail"] == "Account not found"

    blank_res = client.get("/accounts/%20%20")
    assert blank_res.status_code == 400


def test_transactions_and_account_transactions(client: TestClient):
    tx_res = client.get("/transactions?limit=5")
    assert tx_res.status_code == 200
    txs = tx_res.json()
    assert len(txs) == 5
    for tx in txs:
        assert {"transaction_id", "date", "sender", "receiver", "amount", "transaction_type"}.issubset(tx.keys())

    top_id = client.get("/accounts?limit=1").json()[0]["account_id"]
    acct_tx_res = client.get(f"/accounts/{top_id}/transactions?limit=20")
    assert acct_tx_res.status_code == 200
    acct_txs = acct_tx_res.json()
    assert len(acct_txs) > 0
    assert all(t["transaction_type"] in {"Incoming", "Outgoing"} for t in acct_txs)

    in_only = client.get(f"/accounts/{top_id}/transactions?transaction_type=Incoming")
    assert in_only.status_code == 200
    assert all(t["transaction_type"] == "Incoming" for t in in_only.json())

    bad_type = client.get(f"/accounts/{top_id}/transactions?transaction_type=InvalidType")
    assert bad_type.status_code == 400

    missing_acct_tx = client.get("/accounts/UNKNOWN_999999/transactions")
    assert missing_acct_tx.status_code == 404


def test_account_features_and_risk_endpoints(client: TestClient):
    top_id = client.get("/accounts?limit=1").json()[0]["account_id"]

    feat_res = client.get(f"/accounts/{top_id}/features")
    assert feat_res.status_code == 200
    feat_body = feat_res.json()
    assert feat_body["account_id"] == top_id
    assert "isFraud" not in feat_body["features"]
    assert "fraudStep" not in feat_body["features"]

    risk_res = client.get(f"/accounts/{top_id}/risk")
    assert risk_res.status_code == 200
    risk_body = risk_res.json()
    assert risk_body["account_id"] == top_id
    assert 0.0 <= risk_body["risk_score"] <= 100.0
    assert risk_body["risk_category"] in {"Low Risk", "Medium Risk", "High Risk", "Critical Risk"}
    assert "ml_prediction" in risk_body
    assert "fraud_probability" in risk_body["ml_prediction"]
    assert len(risk_body["important_contributing_features"]) > 0
    assert len(risk_body["reasons"]) > 0
    assert "isFraud" not in risk_body["behavioural_features"]
    assert "fraudStep" not in risk_body["behavioural_features"]

    assert client.get("/accounts/UNKNOWN_999999/features").status_code == 404
    assert client.get("/accounts/UNKNOWN_999999/risk").status_code == 404


def test_stats_and_network_endpoints(client: TestClient):
    stats_res = client.get("/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert stats["total_accounts"] == 20000
    assert stats["total_transactions"] == 118874
    assert sum(stats["risk_distribution"].values()) == 20000
    assert len(stats["activity_buckets"]) > 0

    top_id = client.get("/accounts?limit=1").json()[0]["account_id"]
    net_res = client.get(f"/accounts/{top_id}/network?limit=10")
    assert net_res.status_code == 200
    net = net_res.json()
    assert net["account_id"] == top_id
    assert net["node_count"] >= 1
    assert "sankey" in net and "links" in net["sankey"]

    gs_res = client.get("/graph/summary")
    assert gs_res.status_code == 200
    gs = gs_res.json()
    assert "label_alignment_diagnostic" not in gs["summary"]
    assert len(gs["top_flagged_accounts"]) > 0


def test_validation_and_empty_dataset_handling(client: TestClient, tmp_path: Path):
    assert client.get("/accounts?limit=0").status_code == 422
    assert client.get("/accounts?offset=-1").status_code == 422

    # Switch singleton store to an empty temp directory
    empty_store = BackendDataStore(data_dir=tmp_path, reports_dir=tmp_path)
    empty_store.load()
    set_data_store(empty_store)

    assert client.get("/accounts").json() == []
    assert client.get("/transactions").json() == []
    empty_stats = client.get("/stats").json()
    assert empty_stats["total_accounts"] == 0
    assert empty_stats["total_transactions"] == 0
    assert client.get("/accounts/10").status_code == 404


def test_cors_preflight_and_headers(client: TestClient):
    for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
        preflight = client.options(
            "/accounts",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Accept",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == origin

        patch_preflight = client.options(
            "/accounts/9996/status",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert patch_preflight.status_code == 200
        assert patch_preflight.headers.get("access-control-allow-origin") == origin

        get_res = client.get("/accounts?limit=1", headers={"Origin": origin})
        assert get_res.status_code == 200
        assert get_res.headers.get("access-control-allow-origin") == origin

    disallowed = client.get("/accounts?limit=1", headers={"Origin": "http://untrusted.example.com"})
    assert disallowed.headers.get("access-control-allow-origin") is None


def test_patch_account_status_persists_across_reload(client: TestClient, tmp_path: Path):
    import pandas as pd

    # Create isolated processed CSVs in tmp_path so real data/processed/ is untouched
    pd.DataFrame([
        {
            "nodeid": 101,
            "outgoing_count": 5,
            "incoming_count": 4,
            "total_sent": 1000.0,
            "total_received": 1100.0,
            "total_transaction_count": 9,
            "total_transaction_value": 2100.0,
            "connected_accounts": 6,
            "suspicious_pattern_count": 2,
        }
    ]).to_csv(tmp_path / "account_features.csv", index=False)

    pd.DataFrame([
        {
            "nodeid": 101,
            "ml_probability": 0.88,
            "final_risk_score": 76.5,
            "risk_category": "Critical Risk",
            "investigation_status": "Pending Review",
            "suspicious_pattern_count": 2,
        }
    ]).to_csv(tmp_path / "account_risk_assessments.csv", index=False)

    store = BackendDataStore(data_dir=tmp_path, reports_dir=tmp_path)
    store.load()
    set_data_store(store)

    # Update status via PATCH
    patch_res = client.patch(
        "/accounts/101/status",
        json={"status": "Confirmed Suspicious", "note": "Rapid pass-through confirmed"},
    )
    assert patch_res.status_code == 200
    patch_body = patch_res.json()
    assert patch_body["persisted"] is True
    assert patch_body["investigation_status"] == "Confirmed Suspicious"
    assert patch_body["note"] == "Rapid pass-through confirmed"
    assert (tmp_path / "investigation_statuses.json").exists()

    # Simulate backend restart / fresh store load from same directory
    reloaded_store = BackendDataStore(data_dir=tmp_path, reports_dir=tmp_path)
    reloaded_store.load()
    set_data_store(reloaded_store)

    acct_res = client.get("/accounts/101")
    assert acct_res.status_code == 200
    assert acct_res.json()["investigation_status"] == "Confirmed Suspicious"
    assert acct_res.json()["investigation_note"] == "Rapid pass-through confirmed"

    reviewed_res = client.get("/accounts?reviewed_only=true")
    assert reviewed_res.status_code == 200
    assert len(reviewed_res.json()) == 1
    assert reviewed_res.json()[0]["account_id"] == "101"

    stats_res = client.get("/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["reviewed_accounts"] == 1

    # Validation & error handling
    assert client.patch("/accounts/101/status", json={"status": "InvalidStatus"}).status_code == 422
    assert client.patch("/accounts/UNKNOWN_999/status", json={"status": "Cleared"}).status_code == 404
    assert client.patch("/accounts/%20%20/status", json={"status": "Cleared"}).status_code == 400
