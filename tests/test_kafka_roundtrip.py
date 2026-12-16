"""Optional integration smoke test with Confluent's in-process Kafka broker."""
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import fraud_api
from fraud_stream import TRANSACTIONS_TOPIC, INVALID_TOPIC, deliver

try:
    from confluent_kafka import Consumer, Producer
except ImportError:
    Consumer = Producer = None


@unittest.skipIf(Producer is None, "Install requirements-streaming.txt for Kafka roundtrip")
class KafkaRoundtrip(unittest.TestCase):
    def test_api_consumes_and_invalid_events_route_to_metadata_only(self):
        mock = Producer({"bootstrap.servers": "unused:1", "test.mock.num.brokers": 1})
        nodes = mock.list_topics(timeout=5).brokers.values()
        endpoint = ",".join(f"{node.host}:{node.port}" for node in nodes)
        for topic in (TRANSACTIONS_TOPIC, INVALID_TOPIC):
            mock.list_topics(topic=topic, timeout=3)
        with tempfile.TemporaryDirectory() as root, patch.multiple(
            fraud_api, DB_PATH=root + "/events-db.sqlite", RETRAIN_INTERVAL=3600
        ), patch.dict(os.environ, {
            "KAFKA_BOOTSTRAP_SERVERS": endpoint,
            "FRAUD_KAFKA_GROUP": "fraud-runtime-mock-e2e",
            "MLFLOW_TRACKING_URI": "",
        }), TestClient(fraud_api.app) as http:
            deliver(mock, TRANSACTIONS_TOPIC, {
                "step": 32, "type": "TRANSFER", "amount": 42000, "oldbalanceOrg": 200})
            deliver(mock, TRANSACTIONS_TOPIC, {
                "step": 32, "type": "NOT_VALID", "amount": 42000})
            records = []
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                records = http.get("/api/alerts").json()["items"]
                if records:
                    break
                time.sleep(.2)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source"], "kafka")
            self.assertEqual(records[0]["transaction"]["amount"], 42000)
            reader = Consumer({"bootstrap.servers": endpoint, "group.id": "fraud-mock-invalid-check",
                               "auto.offset.reset": "earliest"})
            try:
                reader.subscribe([INVALID_TOPIC])
                for _ in range(15):
                    message = reader.poll(1)
                    if message is not None and not message.error():
                        self.assertIn(b'"reason": "invalid_transaction_schema"', message.value())
                        self.assertNotIn(b'42000', message.value())
                        break
                else:
                    self.fail("Invalid event was not received from the dead-letter topic")
            finally:
                reader.close()


if __name__ == "__main__":
    unittest.main()

