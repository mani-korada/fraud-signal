"""Kafka-compatible transaction consumer and synthetic replay producer."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time

LOGGER = logging.getLogger("fraudlens.kafka")
TRANSACTIONS_TOPIC = os.getenv("FRAUD_TRANSACTIONS_TOPIC", "fraudlens.transactions")
INVALID_TOPIC = os.getenv("FRAUD_INVALID_TOPIC", "fraudlens.invalid")
MAX_MESSAGE_BYTES = 16_384


def broker_options():
    return {"bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
            "socket.timeout.ms": 5_000}


def deliver(producer, topic, payload, key=None):
    errors = []
    producer.produce(topic, key=key, value=json.dumps(payload, allow_nan=False),
                     on_delivery=lambda error, message: errors.append(error) if error else None)
    if producer.flush(8) or errors:
        raise RuntimeError(f"Kafka delivery was not acknowledged for {topic}")


def decode(value):
    if not value or len(value) > MAX_MESSAGE_BYTES:
        raise ValueError("empty_or_oversized")
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("expected_JSON_object")
    return payload


def run_consumer(stop, process):
    from confluent_kafka import Consumer, KafkaException, Producer
    from pydantic import ValidationError

    while not stop.is_set():
        consumer = Consumer({**broker_options(), "group.id": os.getenv(
            "FRAUD_KAFKA_GROUP", "fraudlens-investigator-v1"),
            "auto.offset.reset": "earliest", "enable.auto.commit": False,
            "enable.auto.offset.store": False})
        producer = Producer({**broker_options(), "enable.idempotence": True})
        try:
            consumer.subscribe([TRANSACTIONS_TOPIC])
            while not stop.is_set():
                msg = consumer.poll(1.0)
                if msg is None:
                    continue
                if msg.error():
                    raise KafkaException(msg.error())
                location = f"{msg.topic()}:{msg.partition()}:{msg.offset()}"
                event_id = "kafka-" + hashlib.sha256(location.encode()).hexdigest()[:28]
                try:
                    payload = decode(msg.value())
                except (ValueError, UnicodeError, RecursionError):
                    reason = "invalid_json_or_size"
                else:
                    reason = None
                    try:
                        process(payload, event_id)
                    except ValidationError:
                        reason = "invalid_transaction_schema"
                if reason:
                    # Deliberately avoid sending invalid transaction body or identifiers.
                    deliver(producer, INVALID_TOPIC, {"location": location, "reason": reason}, event_id)
                committed = consumer.commit(message=msg, asynchronous=False)
                for partition in committed or []:
                    if partition.error:
                        raise KafkaException(partition.error)
        except Exception:
            LOGGER.exception("Kafka processing paused; uncommitted message will be retried")
            stop.wait(3)
        finally:
            consumer.close()


def publish_synthetic(rows, interval):
    from confluent_kafka import Producer
    from fraud_model import make_demo

    selected = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
    producer = Producer({**broker_options(), "enable.idempotence": True})
    records = make_demo(max(rows, 1200), seed=25).sort_values("step")[selected].to_dict("records")
    for row in records[:rows]:
        deliver(producer, TRANSACTIONS_TOPIC, row)
        if interval:
            time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish synthetic transactions to Kafka")
    parser.add_argument("--rows", type=int, default=20, choices=range(1, 1001), metavar="1–1000")
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    publish_synthetic(args.rows, max(0.0, args.interval))

