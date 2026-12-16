import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import fraud_api
from fraud_stream import decode


class RuntimeIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.replacements = patch.multiple(
            fraud_api, DB_PATH=os.path.join(cls.tmp.name, "events.db"),
            FEEDBACK_KEY="integration-only-key", RETRAIN_INTERVAL=3600
        )
        cls.replacements.start()
        cls.context = TestClient(fraud_api.app)
        cls.http = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)
        cls.replacements.stop()
        cls.tmp.cleanup()

    def test_dashboard_health_and_real_model(self):
        self.assertEqual(self.http.get("/").status_code, 200)
        self.assertEqual(self.http.get("/health").json()["status"], "ready")
        result = self.http.post("/api/score", json={
            "step": 42, "type": "TRANSFER", "amount": 91000,
            "oldbalanceOrg": 500, "oldbalanceDest": 0
        })
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertGreaterEqual(payload["risk_score"], 0)
        self.assertLessEqual(payload["risk_score"], 1)
        self.assertAlmostEqual(payload["explanation_baseline"] +
                               sum(x["effect"] for x in payload["contributions"]),
                               payload["log_odds"], places=4)
        item_id = payload["transaction_id"]
        self.assertEqual(self.http.post("/api/feedback", json={
            "transaction_id": item_id, "isFraud": 1
        }).status_code, 403)
        self.assertEqual(self.http.post("/api/feedback", json={
            "transaction_id": item_id, "isFraud": 1
        }, headers={"X-Feedback-Key": "integration-only-key"}).status_code, 200)
        listed = self.http.get("/api/alerts").json()["items"]
        self.assertIn(item_id, {item["transaction_id"] for item in listed})

    def test_bad_input_replay_and_monitor(self):
        invalid = self.http.post("/api/score", json={
            "step": 0, "type": "WIRE", "amount": -10,
        })
        self.assertEqual(invalid.status_code, 422)
        first = self.http.post("/api/replay").json()
        second = self.http.post("/api/replay").json()
        self.assertEqual(first["source"], "synthetic_replay")
        self.assertNotEqual(first["transaction_id"], second["transaction_id"])
        monitor = self.http.get("/api/monitor").json()
        self.assertGreaterEqual(monitor["counts"]["seen"], 2)
        self.assertIn("average_precision", monitor["model"])
        self.assertIn("retraining", monitor)

    def test_ingest_dedupes_a_redelivered_offset(self):
        txn = fraud_api.Transaction(step=55,type="PAYMENT",amount=1000)
        rt = fraud_api.get_state()
        before = rt.counts()["seen"]
        original = rt.score(txn, "kafka", "kafka-test-offset")
        retry = rt.score(txn, "kafka", "kafka-test-offset")
        self.assertEqual(original, retry)
        self.assertEqual(rt.counts()["seen"], before + 1)

    def test_retraining_refuses_to_promote_without_verified_sample(self):
        rt = fraud_api.get_state()
        with patch.object(rt, "monitor", return_value={
            "drift": {"drift_detected": True, "status": "shift_detected"}
        }):
            rt.maybe_retrain()
        self.assertEqual(rt.retrain["status"], "drift_detected_waiting_for_verified_labels")
        self.assertEqual(rt.version, "baseline")

    def test_kafka_decoder(self):
        self.assertEqual(decode(b'{"amount":10}'), {"amount": 10})
        for invalid in (b'', b'[]', b'{}' * 10000, b'\x80'):
            with self.assertRaises((ValueError, UnicodeError)):
                decode(invalid)


if __name__ == "__main__":
    unittest.main()

