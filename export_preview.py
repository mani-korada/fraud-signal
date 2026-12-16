"""Export reproducible scored synthetic holdout rows for a static owner review."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_model import BASE_COLUMNS, SOURCE_DEMO, drift, make_demo, train_frame


def sample_official(archive: Path, fraction: float, seed: int) -> tuple[pd.DataFrame, int]:
    """Uniform Bernoulli sample of all periods; labels play no part in sampling."""
    if not 0 < fraction <= 1:
        raise ValueError("sample fraction must be in (0,1]")
    rng = np.random.default_rng(seed)
    columns = [*BASE_COLUMNS, "isFraud"]
    total = 0
    frames = []
    with zipfile.ZipFile(archive) as z:
        choices = [x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith(".csv")]
        if len(choices) != 1 or choices[0].file_size > 1_000_000_000:
            raise ValueError("Expected the original one-CSV PaySim archive")
        with z.open(choices[0]) as stream:
            for data in pd.read_csv(stream, usecols=columns, chunksize=200_000):
                frames.append(data.loc[rng.random(len(data)) < fraction])
                total += len(data)
    return pd.concat(frames, ignore_index=True), total


def export(path: Path, rows: int = 12000, seed: int = 42,
           paysim_zip: Path | None = None, fraction: float = .05) -> None:
    if paysim_zip:
        population, original_rows = sample_official(paysim_zip, fraction, seed)
        source = f"Official PaySim (Kaggle); {fraction:.1%} seeded uniform sample"
        origin_url = "https://www.kaggle.com/datasets/ealaxi/paysim1"
    else:
        population = make_demo(rows, seed)
        original_rows, source, origin_url = len(population), SOURCE_DEMO, None
    bundle = train_frame(population, source=source, seed=seed)
    min_step = bundle.report["split"][-1]["start"]
    holdout = population.loc[population.step >= min_step]
    # Enrich the investigation tray to ensure examples of rare confirmed cases;
    # this does not affect model fitting, testing, performance or the drift windows.
    positives = holdout.loc[holdout.isFraud == 1]
    highlights = positives.sample(n=min(12, len(positives)), random_state=seed)
    rest = holdout.drop(index=highlights.index)
    review_stream = rest.sample(n=min(140-len(highlights), len(rest)), random_state=seed)
    demo = pd.concat([highlights, review_stream]).sort_values("step")
    records = demo.to_dict("records")
    examples = [{"id": f"SIM-{k:03}", "transaction": {key: val for key, val in rec.items() if key != "isFraud"}, **rec, **bundle.score(rec)}
                for k, rec in enumerate(records, start=1)]
    nominal = holdout.tail(250).to_dict("records")
    shifted = holdout.tail(250).assign(amount=lambda d: d.amount * 80, type="TRANSFER").to_dict("records")
    attribution = {"title": "Synthetic Financial Datasets For Fraud Detection",
                   "creator": "Edgar Lopez-Rojas",
                   "version": 2,
                   "source_url": origin_url,
                   "license": "CC BY-SA 4.0",
                   "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                   "changes": "Seeded uniform sample, selected pre-authorization fields, "
                              "enriched holdout replay, scores and explanations added."} if paysim_zip else None
    payload = {"source": bundle.report["data_source"], "seed": seed,
               "data_origin": origin_url, "original_rows": original_rows,
               "attribution": attribution,
               "replay_note": "Includes up to 12 intentionally selected positive examples; do not infer prevalence from the replay.",
               "report": bundle.report, "transactions": examples,
               "drift": {"nominal": drift(bundle, nominal), "stress_test": drift(bundle, shifted)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=None),
                    encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=Path("preview-data.json"))
    cli.add_argument("--rows", type=int, default=12000)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--paysim-zip", type=Path)
    cli.add_argument("--sample-fraction", type=float, default=.05)
    args = cli.parse_args()
    export(args.output, args.rows, args.seed, args.paysim_zip, args.sample_fraction)

