"""FastAPI runtime for the synthetic FraudLens investigation lab."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from threading import Event, RLock, Thread
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

LOGGER = logging.getLogger("fraudlens")
APP_ROOT = Path(__file__).resolve().parent
ALLOWED_TYPES = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
BOOT_ROWS = int(os.getenv("FRAUD_TRAIN_ROWS", "12000"))
DB_PATH = os.getenv("FRAUD_DB_PATH", str(APP_ROOT / "runtime-data" / "alerts.sqlite3"))
FEEDBACK_KEY = os.getenv("FRAUD_FEEDBACK_KEY", "")
RETRAIN_INTERVAL = max(10, int(os.getenv("FRAUD_RETRAIN_INTERVAL", "60")))
MAX_WINDOW = 500
MIN_LABELS = 240
MIN_POSITIVES = 18
MAX_LEDGER = 12000


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    step: Annotated[int, Field(ge=1, le=10_000_000)]
    type: ALLOWED_TYPES
    amount: Annotated[float, Field(gt=0, le=1_000_000_000)]
    oldbalanceOrg: Annotated[float, Field(ge=0, le=10_000_000_000)] = 0
    oldbalanceDest: Annotated[float, Field(ge=0, le=10_000_000_000)] = 0


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_id: Annotated[str, Field(min_length=1, max_length=80)]
    isFraud: Literal[0, 1]


def clean(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if hasattr(value, "item"):
        return clean(value.item())
    return str(value)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from fraud_model import make_demo, train

    state = Runtime(DB_PATH)
    state.migrate()
    state.bundle = await asyncio.to_thread(train, os.getenv("FRAUD_DATASET") or None,
                                           BOOT_ROWS, 42)
    state.replay = await asyncio.to_thread(
        lambda: make_demo(1200, 422)
        [["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]]
        .sort_values("step").to_dict("records")
    )
    app.state.runtime = state
    state.launch()
    await asyncio.to_thread(log_experiment, state.bundle.report, "baseline", state.version)
    try:
        yield
    finally:
        state.stop.set()
        for worker in state.workers:
            await asyncio.to_thread(worker.join, 3)


app = FastAPI(title="FraudLens API", version="1.0.0", lifespan=lifespan)


def get_state() -> Runtime:
    return app.state.runtime


@dataclass
class Runtime:
    db_path: str
    lock: RLock = field(default_factory=RLock, repr=False)
    stop: Event = field(default_factory=Event, repr=False)
    workers: list[Thread] = field(default_factory=list, repr=False)
    bundle: object | None = None
    version: str = "baseline"
    replay: list[dict] = field(default_factory=list)
    replay_index: int = 0
    retrain: dict = field(default_factory=lambda: {"status": "waiting_for_drift_and_verified_labels"})
    last_attempt_label: str = ""

    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def migrate(self):
        from contextlib import closing
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events(
                  seq INTEGER PRIMARY KEY AUTOINCREMENT,
                  id TEXT NOT NULL UNIQUE,
                  flagged INTEGER NOT NULL,
                  payload TEXT NOT NULL,
                  label INTEGER DEFAULT NULL,
                  label_at TEXT DEFAULT NULL
                );
                CREATE INDEX IF NOT EXISTS flagged_seq ON events(flagged, seq);
            """)

    def score(self, transaction: Transaction, source: str, event_id: str | None = None):
        from contextlib import closing
        event_id = event_id or uuid4().hex
        txn = transaction.model_dump()
        with self.lock, closing(self.connect()) as db, db:
            row = db.execute("SELECT payload FROM events WHERE id=?", (event_id,)).fetchone()
            if row:
                return json.loads(row["payload"])
            result = clean(self.bundle.score(txn))
            payload = {
                **result, "transaction_id": event_id, "transaction": txn, "source": source,
                "received_at": datetime.now(timezone.utc).isoformat(), "model_version": self.version
            }
            cur = db.execute("INSERT INTO events(id,flagged,payload) VALUES (?,?,?)",
                             (event_id, int(result["flagged"]), json.dumps(payload, allow_nan=False)))
            if cur.lastrowid % 100 == 0:
                db.execute("DELETE FROM events WHERE seq <= ?", (cur.lastrowid - MAX_LEDGER,))
            return payload

    def recent(self, limit: int, flagged: bool = False):
        from contextlib import closing
        with closing(self.connect()) as db:
            query = "SELECT payload FROM events WHERE flagged = 1 ORDER BY seq DESC LIMIT ?" if flagged else "SELECT payload FROM events ORDER BY seq DESC LIMIT ?"
            return [json.loads(row["payload"]) for row in db.execute(query, (limit,))]

    def counts(self, flagged_only: bool = False):
        from contextlib import closing
        with closing(self.connect()) as db:
            row = db.execute("SELECT COUNT(*) total, COALESCE(SUM(flagged),0) flagged FROM events").fetchone()
            return {"seen": row["total"], "flagged": row["flagged"]}

    def monitor(self):
        from fraud_model import drift
        with self.lock:
            bundle, version, status = self.bundle, self.version, self.retrain.copy()
        recent = [x["transaction"] for x in self.recent(MAX_WINDOW)]
        snapshot = drift(bundle, recent) if len(recent) >= 60 else {
            "status": "warming_up", "samples": len(recent), "required": 60, "drift_detected": False
        }
        return clean({"drift": snapshot, "model": bundle.report, "counts": self.counts(),
                      "retraining": status, "model_version": version,
                      "history_limit": MAX_LEDGER, "dataset": os.getenv("FRAUD_DATASET_LABEL", "PaySim-shaped synthetic lab")})

    def launch(self):
        monitor = Thread(target=self.retrain_loop, name="drift-retrain", daemon=True)
        self.workers.append(monitor)
        if os.getenv("KAFKA_BOOTSTRAP_SERVERS"):
            self.workers.append(Thread(target=self.consume, name="kafka-ingest", daemon=True))
        for worker in self.workers:
            worker.start()

    def consume(self):
        from fraud_stream import run_consumer
        run_consumer(self.stop, lambda payload, event_id: self.score(
            Transaction.model_validate(payload), "kafka", event_id))

    def retrain_loop(self):
        while not self.stop.wait(RETRAIN_INTERVAL):
            try:
                self.maybe_retrain()
            except Exception:
                LOGGER.exception("Retraining failed; incumbent remains active")
                with self.lock:
                    self.retrain = {"status": "error_incumbent_retained"}

    def maybe_retrain(self):
        from contextlib import closing
        import pandas as pd
        from sklearn.metrics import average_precision_score
        from fraud_model import train_frame

        monitor = self.monitor()
        report = monitor["drift"]
        if not FEEDBACK_KEY or not (report.get("drift_detected") or
                                    report.get("status") in ("drift", "drift_detected", "alert")):
            return
        with closing(self.connect()) as db:
            rows = db.execute("""
              SELECT id, payload, label, label_at FROM events
              WHERE label IS NOT NULL ORDER BY seq DESC LIMIT ?
            """, (MAX_WINDOW,)).fetchall()
        positives = sum(row["label"] for row in rows)
        if len(rows) < MIN_LABELS or min(positives, len(rows) - positives) < MIN_POSITIVES:
            with self.lock:
                self.retrain = {"status": "drift_detected_waiting_for_verified_labels",
                                "verified_labels": len(rows), "required_labels": MIN_LABELS,
                                "minimum_per_class": MIN_POSITIVES}
            return
        latest_label = max(row["label_at"] for row in rows if row["label_at"])
        if latest_label == self.last_attempt_label:
            return
        self.last_attempt_label = latest_label
        data = pd.DataFrame([{
            **json.loads(row["payload"])["transaction"],
            "isFraud": row["label"]
        } for row in rows]).sort_values("step", kind="stable")
        boundary = data["step"].iloc[int(len(data) * 0.75)]
        past, holdout = data[data["step"] < boundary], data[data["step"] >= boundary]
        if (len(past) < 120 or len(holdout) < 40 or
                past.isFraud.value_counts().reindex([0, 1], fill_value=0).min() < 12 or
                holdout.isFraud.value_counts().reindex([0, 1], fill_value=0).min() < 5):
            with self.lock:
                self.retrain = {"status": "waiting_for_temporally_distinct_verified_labels",
                                "verified_labels": len(rows)}
            return
        with self.lock:
            incumbent = self.bundle
            self.retrain = {"status": "training_candidate", "verified_labels": len(rows)}
        candidate = train_frame(past, source="Verified feedback; temporal split")
        examples = holdout.drop(columns=["isFraud"]).to_dict("records")
        y_true = holdout.isFraud.tolist()
        incumbent_ap = average_precision_score(y_true, [incumbent.score(x, explain=False)["risk_score"] for x in examples])
        candidate_ap = average_precision_score(y_true, [candidate.score(x, explain=False)["risk_score"] for x in examples])
        version = "verified-" + uuid4().hex[:8]
        promoted = bool(candidate_ap >= incumbent_ap + 0.01)
        record = {"status": "promoted" if promoted else "candidate_rejected",
                  "holdout_count": len(holdout), "candidate_average_precision": float(candidate_ap),
                  "incumbent_average_precision": float(incumbent_ap), "candidate_version": version}
        log_experiment({**candidate.report, "promotion_gate": record}, "candidate", version)
        with self.lock:
            if promoted:
                self.bundle, self.version = candidate, version
            self.retrain = record


def log_experiment(report, role, version):
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("FraudLens")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({"role": role, "version": version})
            mlflow.log_dict(clean(report), "report.json")
            def walk(prefix, value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        yield from walk(prefix + "_" + str(key) if prefix else str(key), item)
                elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    yield prefix, float(value)
            import re
            metrics = {}
            for key, value in walk("", clean(report)):
                key = re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:240]
                if key:
                    metrics[key] = value
            if metrics:
                mlflow.log_metrics(metrics)
    except Exception:
        LOGGER.exception("Could not log experiment; API and model are unaffected")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(APP_ROOT / "dashboard" / "index.html", media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ready", "model_version": get_state().version}


@app.post("/api/score")
def score(body: Transaction):
    return get_state().score(body, "manual")


@app.get("/api/alerts")
def alerts(limit: Annotated[int, Query(ge=1, le=500)] = 75, flagged: bool = False):
    state = get_state()
    counts = state.counts()
    return {"items": state.recent(limit, flagged), "total": counts["flagged" if flagged else "seen"]}


@app.post("/api/replay")
def replay():
    state = get_state()
    with state.lock:
        raw = state.replay[state.replay_index % len(state.replay)]
        state.replay_index += 1
    return state.score(Transaction.model_validate(raw), "synthetic_replay")


@app.get("/api/monitor")
def monitor():
    return get_state().monitor()


@app.post("/api/feedback")
def feedback(body: Feedback, x_feedback_key: Annotated[str | None, Header()] = None):
    from contextlib import closing
    if not FEEDBACK_KEY or not x_feedback_key or not hmac.compare_digest(
            x_feedback_key.encode(), FEEDBACK_KEY.encode()):
        raise HTTPException(403, "Verified feedback requires an operator key")
    with closing(get_state().connect()) as db, db:
        row = db.execute("SELECT label FROM events WHERE id=?", (body.transaction_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Transaction not found")
        if row["label"] == body.isFraud:
            return {"transaction_id": body.transaction_id, "verified": True}
        db.execute("UPDATE events SET label=?, label_at=? WHERE id=?",
                   (body.isFraud, datetime.now(timezone.utc).isoformat(), body.transaction_id))
    return {"transaction_id": body.transaction_id, "verified": True}

