# Fraud Signal API and streaming lab

This lab scores simulated transactions to flag them for investigation. It is not
a payment blocker or a production financial decision system. Do not enter
personal information or point the lab at production bank traffic.

## Run the API locally

From the project directory:

```sh
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-runtime.txt
python -m uvicorn fraud_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the investigation desk and http://127.0.0.1:8000/docs
for interactive API documentation. The app trains at startup; readiness usually
follows after the baseline fit. The database is local and bounded. Don't use
multiple API workers in this lab, because candidate promotion and replay
position are maintained in one process. To fit an official PaySim file you
obtained separately, set `FRAUD_DATASET` to its absolute CSV path before running
the API. Set `FRAUD_DATASET_LABEL` if desired. The manual and Kafka replay always
use intentionally synthetic examples.

## Run the full stack

With Docker and its Compose plugin:

```sh
docker compose up --build -d
docker compose logs api
docker compose exec api python fraud_stream.py --rows 30 --interval .25
```

Open the same investigation desk; Kafka-scored events appear in the timeline.
MLflow's experiment UI is on http://127.0.0.1:5000, and the broker's loopback
port is 19092. The stack uses a Kafka API-compatible local Redpanda broker.
The score/alert rows and broker data are kept in named volumes. Stop it with
`docker compose down`; named volumes are deliberately not removed by that command.

Kafka records go to `fraudlens.transactions`. A validated event is stored in
SQLite before its offset is acknowledged; a replayed offset has the same
transaction identifier and is deduplicated within the retention window.
Invalid payloads are sent to `fraudlens.invalid` with reason and offset metadata
only. A failed write or offset acknowledgement leaves the record eligible for
retry. This is local at-least-once processing, not a claim of global exactly-once
delivery. Restrict deployment to a private network or add identity-aware
access, rate limits, durable model storage, authenticated Kafka TLS/SASL and
operational monitoring before hosting anything beyond the synthetic demo.
Vercel or Streamlit can host a review UI; keep Kafka consumers and re-training
in an always-on service. The standalone FastAPI app also runs on a Docker web
service without Kafka configured.

## Monitoring and verified feedback

- `GET /api/monitor`: baseline model report, recent input drift and action so far.
- `POST /api/score`: score a validated PaySim-shape record with a TreeSHAP-based
  log-odds explanation. Enter synthetic examples only.
- `POST /api/replay`: advance the synthetic feed by one event.
- `GET /api/alerts?flagged=true`: recent flagged records; unset the query for all.
- `POST /api/feedback`: operator-confirmed ground truth, not a score or flag.
  Set a strong `FRAUD_FEEDBACK_KEY` as a server-side secret to enable this endpoint
  and send its value in the `X-Feedback-Key` header with JSON
  `{"transaction_id":"…","isFraud":1}`. Never place it in frontend code.

The scheduled job checks for drift. Without enough verified labels from both
classes and different time steps, it keeps the baseline; it does not train from
its own predictions. Once the gate is met, it fits a candidate on earlier labels
and promotes it in memory only if average precision improves by at least
0.01 on the same later labeled holdout. MLflow records the evaluation metrics
and report when configured. Process restart returns to the reproducible baseline;
persisted alerts preserve their model version. A feature distribution shift is
not itself proof of accuracy degradation.

## API tests

```sh
python -m pip install httpx
python -m unittest discover -s tests -p test_runtime.py -v
```

These tests use the real model and an isolated SQLite file. Kafka broker and
MLflow smoke checks require the full stack.

