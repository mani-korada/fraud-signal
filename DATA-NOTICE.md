# Dataset attribution and license

The optional PaySim input and PaySim-derived replay data in
`dashboard/preview-data.json` use **Synthetic Financial Datasets For Fraud
Detection** (PaySim, Kaggle dataset version 2) by **Edgar Lopez-Rojas**:
https://www.kaggle.com/datasets/ealaxi/paysim1.

The original data is available under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
The PaySim replay data, and any displayed rows reproduced from that replay, are
provided under the same license. That data license is separate from the
license for the original project software.

Changes for the preview: a seeded 5% uniform sample was drawn from the whole
archive; only pre-authorization transaction fields and a historical label were
retained, with account identifiers and post-transaction values excluded;
training, calibration, threshold tuning, and evaluation use non-overlapping
chronological windows; the replay includes a small, intentionally enriched
selection of rare positive cases from the untouched holdout. Scores and
explanations were added by the project. The replay is not a prevalence estimate.

The original CSV/ZIP is not included. To reproduce the review snapshot after
obtaining the original archive:

```sh
python export_preview.py --paysim-zip /path/to/paysim1.zip \
  --sample-fraction .05 --seed 42 --output dashboard/preview-data.json
```

PaySim is a simulator; this project does not use real customer transactions or
establish performance on any financial institution's data.
