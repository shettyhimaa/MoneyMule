"""Dataset loading and indexing service for the MoneyMule FastAPI backend."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ALLOWED_INVESTIGATION_STATUSES = (
    "Pending Review",
    "Under Review",
    "Confirmed Suspicious",
    "Cleared",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.getenv("MONEYMULE_DATA_DIR", str(PROJECT_ROOT / "data" / "processed")))
DEFAULT_REPORTS_DIR = Path(os.getenv("MONEYMULE_REPORTS_DIR", str(PROJECT_ROOT / "reports")))


class BackendDataStore:
    """Loads and caches real processed accounts, transactions, and graph outputs."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    ):
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)
        self.accounts_df: pd.DataFrame = pd.DataFrame()
        self.accounts_by_id: Dict[str, Dict[str, Any]] = {}
        self.ordered_accounts: List[Dict[str, Any]] = []
        self.transactions: List[Dict[str, Any]] = []
        self.txns_by_account: Dict[str, List[Dict[str, Any]]] = {}
        self.graph_summary: Dict[str, Any] = {}
        self.activity_buckets: List[Dict[str, Any]] = []
        self.status_overrides: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    @property
    def status_file_path(self) -> Path:
        return self.data_dir / "investigation_statuses.json"

    def _load_status_overrides(self) -> Dict[str, Dict[str, Any]]:
        if not self.status_file_path.exists() or self.status_file_path.stat().st_size == 0:
            return {}
        try:
            with open(self.status_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_status_overrides(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.status_file_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.status_overrides, f, indent=2)
        os.replace(tmp_path, self.status_file_path)

    def update_account_status(
        self,
        account_id: str,
        status: str,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update investigation status in memory and persist to disk storage."""
        if status not in ALLOWED_INVESTIGATION_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Allowed: {ALLOWED_INVESTIGATION_STATUSES}"
            )
        if account_id not in self.accounts_by_id:
            raise KeyError(f"Account '{account_id}' not found")

        updated_at = datetime.now(timezone.utc).isoformat()
        entry: Dict[str, Any] = {
            "investigation_status": status,
            "updated_at": updated_at,
        }
        if note is not None and note.strip():
            entry["note"] = note.strip()

        self.status_overrides[account_id] = entry
        self._save_status_overrides()

        account = self.accounts_by_id[account_id]
        account["investigation_status"] = status
        account["status_updated_at"] = updated_at
        if "note" in entry:
            account["investigation_note"] = entry["note"]
        else:
            account.pop("investigation_note", None)

        return {
            "account_id": account_id,
            "investigation_status": status,
            "updated_at": updated_at,
            "note": entry.get("note"),
            "persisted": True,
            "account": account,
        }

    def load(self, force_reload: bool = False) -> None:
        """Load processed CSV/JSON files safely, handling empty or missing datasets."""
        if self._loaded and not force_reload:
            return

        self.accounts_df = pd.DataFrame()
        self.accounts_by_id = {}
        self.ordered_accounts = []
        self.transactions = []
        self.txns_by_account = {}
        self.graph_summary = {}
        self.activity_buckets = []
        self.status_overrides = self._load_status_overrides()

        features_path = self.data_dir / "account_features.csv"
        assessments_path = self.data_dir / "account_risk_assessments.csv"
        graph_path = self.data_dir / "graph_indicators.csv"
        txns_path = self.data_dir / "clean_transactions.csv"
        graph_summary_path = self.reports_dir / "graph_analysis_summary.json"

        if features_path.exists() and features_path.stat().st_size > 0:
            try:
                feat_df = pd.read_csv(features_path)
            except pd.errors.EmptyDataError:
                feat_df = pd.DataFrame()
        else:
            feat_df = pd.DataFrame()

        if not feat_df.empty and "nodeid" in feat_df.columns:
            feat_df["account_id"] = feat_df["nodeid"].astype(str)

            if assessments_path.exists() and assessments_path.stat().st_size > 0:
                try:
                    assess_df = pd.read_csv(assessments_path)
                    if not assess_df.empty and "nodeid" in assess_df.columns:
                        assess_df["account_id"] = assess_df["nodeid"].astype(str)
                        feat_df = feat_df.merge(
                            assess_df[
                                [
                                    "account_id",
                                    "ml_probability",
                                    "final_risk_score",
                                    "risk_category",
                                    "investigation_status",
                                ]
                            ],
                            on="account_id",
                            how="left",
                        )
                except pd.errors.EmptyDataError:
                    pass

            if graph_path.exists() and graph_path.stat().st_size > 0:
                try:
                    gdf = pd.read_csv(graph_path)
                    if not gdf.empty and "nodeid" in gdf.columns:
                        gdf["account_id"] = gdf["nodeid"].astype(str)
                        extra_cols = [
                            c
                            for c in (
                                "is_suspicious_fan_in",
                                "is_suspicious_fan_out",
                                "is_suspicious_cycle",
                                "is_rapid_mover",
                                "graph_risk_score",
                            )
                            if c in gdf.columns
                        ]
                        feat_df = feat_df.merge(
                            gdf[["account_id"] + extra_cols],
                            on="account_id",
                            how="left",
                        )
                except pd.errors.EmptyDataError:
                    pass

            # Ensure defaults without fabricating ground-truth fraud labels
            if "final_risk_score" not in feat_df.columns:
                feat_df["final_risk_score"] = 0.0
            feat_df["final_risk_score"] = feat_df["final_risk_score"].fillna(0.0).astype(float)

            if "risk_category" not in feat_df.columns:
                feat_df["risk_category"] = "Low Risk"
            feat_df["risk_category"] = feat_df["risk_category"].fillna("Low Risk").astype(str)

            if "investigation_status" not in feat_df.columns:
                feat_df["investigation_status"] = "Pending Review"
            feat_df["investigation_status"] = feat_df["investigation_status"].fillna("Pending Review").astype(str)

            if "ml_probability" not in feat_df.columns:
                feat_df["ml_probability"] = 0.0
            feat_df["ml_probability"] = feat_df["ml_probability"].fillna(0.0).astype(float)

            feat_df = feat_df.sort_values(
                by=["final_risk_score", "total_transaction_count"],
                ascending=[False, False],
                kind="mergesort",
            ).reset_index(drop=True)
            self.accounts_df = feat_df

            for row in feat_df.to_dict(orient="records"):
                aid = str(row["account_id"])
                override = self.status_overrides.get(aid)
                resolved_status = (
                    str(override["investigation_status"])
                    if override and override.get("investigation_status") in ALLOWED_INVESTIGATION_STATUSES
                    else str(row.get("investigation_status", "Pending Review"))
                )
                record = {
                    "account_id": aid,
                    "name": f"Account {aid}",
                    "account_type": "Transaction Account",
                    "risk_score": round(float(row.get("final_risk_score", 0.0)), 2),
                    "risk_category": str(row.get("risk_category", "Low Risk")),
                    "investigation_status": resolved_status,
                    "ml_probability": round(float(row.get("ml_probability", 0.0)), 4),
                    "total_volume": round(float(row.get("total_transaction_value", 0.0)), 2),
                    "transaction_count": int(row.get("total_transaction_count", 0)),
                    "incoming_amount": round(float(row.get("total_received", 0.0)), 2),
                    "outgoing_amount": round(float(row.get("total_sent", 0.0)), 2),
                    "connected_accounts": int(row.get("connected_accounts", 0)),
                    "suspicious_pattern_count": int(row.get("suspicious_pattern_count", 0)),
                }
                if override:
                    if override.get("updated_at"):
                        record["status_updated_at"] = override["updated_at"]
                    if override.get("note"):
                        record["investigation_note"] = override["note"]
                self.accounts_by_id[aid] = record
                self.ordered_accounts.append(record)

        if txns_path.exists() and txns_path.stat().st_size > 0:
            try:
                tx_df = pd.read_csv(txns_path)
            except pd.errors.EmptyDataError:
                tx_df = pd.DataFrame()

            if not tx_df.empty:
                # Build real time-window buckets across the dataset (7 equal windows)
                min_t = int(tx_df["time"].min())
                max_t = int(tx_df["time"].max())
                span = max(1, max_t - min_t + 1)
                bucket_size = max(1, (span + 6) // 7)
                buckets: Dict[int, Dict[str, Any]] = {}
                for b_idx in range(7):
                    start_step = min_t + b_idx * bucket_size
                    end_step = min(max_t, start_step + bucket_size - 1)
                    buckets[b_idx] = {
                        "label": f"Steps {start_step}-{end_step}",
                        "transaction_count": 0,
                        "total_amount": 0.0,
                    }

                tx_records = tx_df.to_dict(orient="records")
                for idx, row in enumerate(tx_records, start=1):
                    src = str(int(row["sourceNodeId"])) if isinstance(row["sourceNodeId"], (int, float)) else str(row["sourceNodeId"])
                    dst = str(int(row["targetNodeId"])) if isinstance(row["targetNodeId"], (int, float)) else str(row["targetNodeId"])
                    amt = round(float(row["value"]), 2)
                    step = int(row["time"])
                    tx_id = f"TXN-{idx:06d}"

                    tx_obj = {
                        "transaction_id": tx_id,
                        "date": f"Step {step}",
                        "timestamp": step,
                        "sender": src,
                        "receiver": dst,
                        "amount": amt,
                        "transaction_type": "Transfer",
                    }
                    self.transactions.append(tx_obj)
                    self.txns_by_account.setdefault(src, []).append({
                        **tx_obj,
                        "transaction_type": "Outgoing",
                    })
                    self.txns_by_account.setdefault(dst, []).append({
                        **tx_obj,
                        "transaction_type": "Incoming",
                    })

                    b_idx = min(6, (step - min_t) // bucket_size)
                    buckets[b_idx]["transaction_count"] += 1
                    buckets[b_idx]["total_amount"] = round(buckets[b_idx]["total_amount"] + amt, 2)

                self.activity_buckets = [buckets[i] for i in range(7) if buckets[i]["transaction_count"] > 0 or min_t == max_t]

        if graph_summary_path.exists() and graph_summary_path.stat().st_size > 0:
            try:
                with open(graph_summary_path, "r", encoding="utf-8") as f:
                    raw_summary = json.load(f)
                # Strip label diagnostics before serving externally
                raw_summary.pop("label_alignment_diagnostic", None)
                self.graph_summary = raw_summary
            except (json.JSONDecodeError, OSError):
                self.graph_summary = {}

        self._loaded = True


_DATA_STORE: Optional[BackendDataStore] = None


def get_data_store() -> BackendDataStore:
    """Return lazily loaded singleton data store."""
    global _DATA_STORE
    if _DATA_STORE is None:
        _DATA_STORE = BackendDataStore()
    _DATA_STORE.load()
    return _DATA_STORE


def set_data_store(store: Optional[BackendDataStore]) -> None:
    """Override the singleton data store (useful for isolated unit testing)."""
    global _DATA_STORE
    _DATA_STORE = store
