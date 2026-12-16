# Fraud Signal

[**Live demo on Vercel**](https://manikanta-fraud-signal.vercel.app/) · [Jupyter notebook with results](fraud_detection_executed.ipynb)

The public demo replays model-scored PaySim transactions. Run the Python app locally for fresh scoring, and use the Docker setup for Kafka and MLflow.

An educational suspicious-transaction investigation project. Replay a transaction stream, inspect calibrated risk estimates, and review which features raised or lowered the model score. A flag is a signal to investigate, not a fraud verdict.

## Run the Jupyter notebook

From the project directory in a Python environment:

```sh
python -m pip install -r requirements-notebook.txt
python -m jupyter notebook fraud_detection.ipynb
```

Run all cells to fit and compare the models, evaluate on a temporal holdout, inspect a TreeSHAP explanation, and run a drift check. By default the notebook runs without downloading data. To run with the official PaySim sample instead, download it from [the dataset publisher](https://www.kaggle.com/ealaxi/paysim1), extract the CSV, and configure the dataset path in the notebook. The original [PaySim project](https://github.com/EdgarLopezPhD/PaySim) documents its origin. Do not use real customer records in this demo.

## Run the local dashboard and API

```sh
python -m pip install -r requirements-runtime.txt
python -m uvicorn fraud_api:app
```

Open http://127.0.0.1:8000/, or http://127.0.0.1:8000/docs for the API. **Start replay** generates demonstration transactions for the API to score; choose **Flagged only** or select a transaction for its explanation. The event list also refreshes as events arrive from Kafka, if connected. The API ledger is bounded and stored in SQLite.

## Run the streaming stack

```sh
docker compose up --build
```

This adds a Kafka-compatible Redpanda broker and an MLflow tracking service at http://127.0.0.1:5000/. Publish PaySim-format JSON events to the `fraudlens.transactions` topic using a Kafka producer. The API streams them into its ledger and routes malformed messages to `fraudlens.invalid`. The Compose services are bound to local host interfaces; they are not for internet exposure as configured.

Retraining is disabled until an operator configures `FRAUD_FEEDBACK_KEY`. Only a trusted operator should provide confirmed labels via `POST /api/feedback` with the matching `X-Feedback-Key`. Drift alone never becomes a training label. If there are sufficient verified labels and a distinct later test period, the system trains a candidate and compares it to the incumbent before promotion. MLflow records the outcome if configured. This is a single-instance demonstration, not a resilient production deployment.

## How scoring works

- XGBoost and LightGBM use positive-class weighting. Isolation Forest learns normal patterns from labeled nonfraud training rows. A logistic calibrator combines all three outputs using a separate time window.
- Threshold tuning and final evaluation use two further, nonoverlapping time windows. Report average precision, precision and recall rather than relying on accuracy alone.
- Features use transaction type, amount, initial balances and hour. Post-transaction balance, account IDs and fraud labels are excluded from inference.
- Native TreeSHAP values aggregate into log-odds contributions for both tree models. The Isolation Forest term is shown separately within the additive score explanation.
- Population Stability Index and total variation measure shifts in the input distribution. They do not prove that accuracy changed.

## Hosted replay demo

The hosted dashboard replays 140 fixed transactions scored from a chronological holdout. The training and evaluation run used a seeded 5% sample of the official PaySim archive (317,851 sampled transactions). The replay intentionally includes extra rare cases for inspection, so its flag rate is not a dataset prevalence estimate. Python, Kafka, API scoring, MLflow and online retraining are not running in the static review. The shifted replay window demonstrates drift monitoring on deliberate synthetic changes. To regenerate the official-data preview, download the PaySim ZIP from its publisher and run:

```sh
python export_preview.py --paysim-zip /path/to/paysim1.zip --sample-fraction .05 --output dashboard/preview-data.json
```

Omit the archive flag for a separately generated synthetic fallback; results will differ. The archive and account IDs are not included. Check the dashboard’s evaluation section for the exact source used. These results describe a simulator, not bank performance. See [runtime notes](RUNTIME.md) for operator feedback, deployment constraints, and retraining limits.

## Checks

```sh
python -m pip install -r requirements-model-test.txt -r requirements-runtime.txt
python -m pip install httpx
python -m pytest -q
```

The source bundle also includes `fraud_detection_executed.ipynb` with the official
PaySim sample evaluation already displayed. To reproduce it, set `PAYSIM_ZIP`
in the notebook to your own downloaded archive path. The adjacent
[dataset notice](DATA-NOTICE.md) covers the replay data license.

Verified in the review environment: 12 automated tests including a real model
fit, FastAPI scoring and feedback checks, and a Kafka mock-broker roundtrip.
MLflow artifact and metric logging were checked locally. The full Docker
Compose stack was not run in the review environment.
