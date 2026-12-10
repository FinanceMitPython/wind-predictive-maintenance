# Wind turbine predictive maintenance

[![CI](https://github.com/FinanceMitPython/wind-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/FinanceMitPython/wind-predictive-maintenance/actions/workflows/ci.yml)

Early fault detection on wind turbine SCADA data. A normal behaviour model learns
how the sensors of a turbine relate to each other during normal operation. A large
deviation from that model is flagged as an anomaly. The models are evaluated on the public
[CARE to Compare](https://doi.org/10.5281/zenodo.14006163) benchmark using the CARE score
from the dataset paper.

The project compares three detectors that share the same preprocessing and thresholding:

| Detector | Idea |
|---|---|
| Z-score baseline | Root mean square of standardised sensor values. Looks at every sensor on its own. |
| PCA reconstruction | Reconstruction error of a linear model (components explaining 95 % of the variance). |
| Autoencoder (NBM) | Reconstruction error of a small fully connected autoencoder, `64-16-64`, tanh. |

## Results

Wind farms A and B, 37 event datasets (17 with a labelled anomaly before a fault,
20 normal). The autoencoder is trained with three seeds; the table shows the mean
and, for the CARE score, the standard deviation. The z-score and PCA detectors are
deterministic. All numbers come from `reports/results/` and can be reproduced with the
commands below.

![CARE score by detector and wind farm](reports/figures/care_by_model.png)

| Wind farm | Detector | CARE | Coverage | Accuracy | Reliability | Earliness | Detected anomalies | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Z-score baseline | 0.556 | 0.229 | 0.988 | 0.526 | 0.048 | 2 / 11 | 0 / 11 |
| A | PCA reconstruction | 0.560 | 0.242 | 0.987 | 0.526 | 0.055 | 2 / 11 | 0 / 11 |
| A | Autoencoder (NBM) | 0.572 ± 0.014 | 0.263 | 0.986 | 0.568 | 0.059 | 2.33 / 11 | 0 / 11 |
| B | Z-score baseline | 0.517 | 0.076 | 0.989 | 0.500 | 0.032 | 1 / 6 | 0 / 9 |
| B | PCA reconstruction | 0.534 | 0.123 | 0.994 | 0.500 | 0.061 | 1 / 6 | 0 / 9 |
| B | Autoencoder (NBM) | 0.589 ± 0.015 | 0.129 | 0.985 | 0.794 | 0.050 | 2.67 / 6 | 0 / 9 |

"Detected anomalies" and "False alarms" count events where the criticality reached the
threshold before the end of the event window (mean over seeds for the autoencoder).

### Example: generator bearing failure

![Anomaly score and criticality for event 40 of wind farm A](reports/figures/example_event.png)

Event 40 of wind farm A ends with a generator bearing failure. The autoencoder (seed 0)
first reaches the criticality threshold 18.1 days before the end of the anomaly window.
About nine days before the fault the anomaly score stays above the threshold
for several days. This event was chosen as the clearest detection: among the detected
anomaly events of seed 0 it has the highest Earliness. It is not a typical case.
Across seeds the autoencoder detects 2 to 3 of 11 anomaly events in wind farm A.

Detections of the autoencoder, seed 0:

| Wind farm | Event | Recorded cause | Detected before end of window |
|---|---:|---|---:|
| A | 40 | Generator bearing failure | 18.1 days |
| A | 73 | Hydraulic group | 0.3 days |
| B | 7 | High temperature | 7.0 days |
| B | 53 | Rotor bearing 2 damage | 19.7 days |
| B | 77 | Rotor bearing damage, standstill | 28.7 days |

### Event-wise decision

![Maximum criticality per event](reports/figures/event_overview.png)

No normal event reaches the threshold, while most anomaly events stay below it as
well. The detector is conservative: Accuracy on normal events is about 0.99, and Coverage
and Earliness are low.

### Threshold sensitivity

The anomaly threshold is the 99 % quantile of the scores on held-out normal training
data. This value was fixed before the first evaluation run and is used for the results
above. The table below shows the CARE score for other quantiles. It was computed on the
same events, so it must not be used to pick a "best" setting.

| Quantile | Z-score A | PCA A | Autoencoder A | Z-score B | PCA B | Autoencoder B |
|---:|---:|---:|---:|---:|---:|---:|
| 0.95 | 0.529 | 0.620 | 0.602 | 0.610 | 0.669 | 0.611 |
| 0.975 | 0.524 | 0.577 | 0.608 | 0.569 | 0.653 | 0.586 |
| 0.99 | 0.556 | 0.560 | 0.572 | 0.517 | 0.534 | 0.589 |
| 0.995 | 0.557 | 0.514 | 0.542 | 0.512 | 0.522 | 0.557 |
| 0.999 | 0.549 | 0.500 | 0.500 | 0.508 | 0.000 | 0.551 |

A lower threshold detects more anomaly events at the cost of some false alarms. At the
95 % and 97.5 % quantiles PCA scores higher than the autoencoder in wind farm B. At
95 % it is also higher in wind farm A. The ranking of the two relation-based models
therefore depends on the threshold. At the strictest quantiles (99.5 % and 99.9 %) the
z-score baseline scores highest in wind farm A: it keeps detecting the same two events,
while the other detectors detect one or two (autoencoder mean 1.67 at 99.5 %).

### Interpretation and limitations

- The differences between the detectors are small compared with the number of events
  (11 and 6 anomaly events). One more or one fewer detected event changes Reliability
  noticeably.
- The models are deliberately simple and not tuned on the evaluation data. Hyperparameters,
  the 99 % quantile and the one-hour smoothing were set beforehand. The CARE settings
  (criticality threshold 72, weights 1/2/1/1) follow the paper.
- Wind farm C (957 features, 4.9 GB) was not evaluated. The downloader supports it with
  `--farms C`.
- The numbers are not directly comparable to the results in the dataset paper, which uses
  different models, preprocessing and threshold selection.

## Method

1. **Data**: one model per event dataset, trained on the dataset's own training section
   (about one year of 10-minute data). Only rows with status 0 (normal operation) or
   2 (idling) are used for training.
2. **Features**: 10-minute averages of all sensors except cumulative counters. Angles are
   encoded as sine and cosine. Features with more than 5 % missing values or fewer than 10
   distinct values in the training data are dropped. This leaves 48 features for wind
   farm A and 62 for wind farm B.
3. **Training and threshold**: the normal training rows are split in time. The first 80 %
   fit the model. The last 20 % set the threshold to the 99 % quantile of their smoothed
   scores. Inputs are clipped to the 0.1–99.9 % range of the fit data (fit data only) and
   standardised.
4. **Score**: root mean square of the reconstruction error, or of the standardised values
   for the baseline, smoothed with a causal one-hour rolling mean.
5. **Evaluation**: the CARE score as defined by Gück et al. (2024), implemented in
   [`src/windpm/care.py`](src/windpm/care.py) following the authors' reference
   implementation in [EnergyFaultDetector](https://github.com/AEFDI/EnergyFaultDetector)
   (MIT):
   - *Coverage*: point-wise F0.5 score on anomaly events
   - *Accuracy*: point-wise accuracy on normal events (weight 2)
   - *Reliability*: event-wise F0.5 score. An event counts as detected when a criticality
     counter (+1 per anomalous point, −1 per normal point) reaches 72 before the end of
     the event window.
   - *Earliness*: share of detected points in the anomaly window, weighted towards the
     beginning of the window

   As recommended by the dataset authors, status labels are used to mask point-wise
   metrics in wind farm B but not in wind farm A.

## Data and licences

The code in this repository is licensed under the [MIT licence](LICENSE).

The dataset is **not** part of this repository. It is published under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) by Fraunhofer IEE:

> Gück, C., & Roelofs, C. (2024). *Wind Turbine SCADA Data For Early Fault Detection*
> (Version 6) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14006163

Wind farm A is derived from the EDP open data platform. The result tables, figures and
`export/website.json` contain values derived from this dataset and are shared under the
same licence (CC BY-SA 4.0).

When using the dataset or the CARE score, cite the paper:

> Gück, C., Roelofs, C. M. A., & Faulstich, S. (2024). CARE to Compare: A Real-World
> Benchmark Dataset for Early Fault Detection in Wind Turbine Data. *Data*, 9(12), 138.
> https://doi.org/10.3390/data9120138

```bibtex
@article{gueck2024care,
  title   = {CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data},
  author  = {G{\"u}ck, Christian and Roelofs, Cyriana M. A. and Faulstich, Stefan},
  journal = {Data},
  volume  = {9},
  number  = {12},
  pages   = {138},
  year    = {2024},
  doi     = {10.3390/data9120138}
}
```

## Usage

Requires Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"

windpm-download                 # wind farms A and B, about 550 MB download, 2 GB unpacked
windpm-evaluate                 # about 2.5 minutes on 14 CPU cores
windpm-plots                    # figures in reports/figures/
windpm-export                   # export/website.json
pytest && ruff check .
```

The Zenodo archive is 5.5 GB, most of it wind farm C. `windpm-download` reads the
archive's table of contents with HTTP range requests and only downloads the parts for
the requested wind farms. It checks their CRC32 checksums before extracting them.

The exploratory analysis is in
[`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb): event datasets,
sensors, operating states, and the generator bearing failure of event 0 over time.

## Project structure

```
src/windpm/
  download.py   partial download from Zenodo via HTTP range requests
  data.py       loading, feature selection, train/prediction split
  models.py     z-score baseline, PCA and autoencoder detectors
  care.py       CARE score (Coverage, Accuracy, Reliability, Earliness)
  evaluate.py   runs all detectors on all events, writes reports/results/
  plots.py      README figures
  export.py     export/website.json
notebooks/      exploratory analysis
reports/        result tables and figures (generated)
export/         JSON for the project website (generated)
tests/          unit tests on synthetic data, no download needed
```

## Website export

`export/website.json` holds the metrics from the table above and the example event as a
downsampled time series (291 points, 170-minute bins, maximum per bin so threshold
crossings remain visible). Time is given in hours relative to the end of the anomaly
window because the timestamps in the dataset are anonymised.

```jsonc
{
  "metrics": [{ "model": "autoencoder", "farm": "A", "care": 0.5724, ... }],
  "example": {
    "threshold": 0.2064,              // anomaly score threshold
    "criticality_threshold": 72,
    "event_window_h": [-757.0, 0.0],  // labelled anomaly window
    "first_detection_h": -434.67,     // criticality reaches 72
    "series": { "t_h": [...], "score": [...], "criticality": [...], "in_event": [...] }
  }
}
```
