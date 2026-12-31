# DriftGuard

**Evaluating the reliability of unsupervised anomaly detection under concept drift**

DriftGuard is a collaborative empirical research project by **Annesha Chakraborty** and **Ayan Chatterjee**. It investigates how unsupervised anomaly detectors behave when the distribution of normal observations changes over time, and how statistical drift detectors can identify those changes.

The current implementation establishes reproducible synthetic experiments, static anomaly-detection baselines, a controlled model comparison, and streaming drift-detection experiments.

> **Scope:** The current benchmark uses synthetic sensor-like data. It is not a real industrial dataset, and the reported results are not evidence of performance in an industrial deployment.

## Research problem

An anomaly detector trained on an initial operating distribution may start treating valid observations as anomalies when normal operating conditions change. This can cause false alarms, missed events, and reduced trust in the detector.

DriftGuard investigates:

1. How does a static unsupervised anomaly detector behave when the normal-data distribution shifts?
2. How do statistical drift detectors identify such changes, and how quickly do they raise an alarm?
3. How might drift alarms support future model adaptation while controlling contamination and preserving reliability?

Automatic model recovery, retraining, and state-aware adaptation are **future work**; they are not implemented in the current pipeline.

## Implemented components

- **Synthetic stream generation:** Multivariate sensor-like data with abrupt, gradual, incremental, and recurring changes in normal operating conditions.
- **Distribution analysis:** Per-sensor descriptive statistics, Kolmogorov–Smirnov tests, and Wasserstein distances.
- **Isolation Forest baseline:** Static unsupervised anomaly detection and offline evaluation.
- **PyTorch Autoencoder:** Encoder–decoder with a two-dimensional bottleneck, training pipeline, reconstruction-error scoring, and calibration.
- **Detector comparison:** Isolation Forest and Autoencoder evaluated with aligned chronological splits, shared preprocessing, and equivalent percentile-based calibration.
- **Streaming drift detection:** Independent River ADWIN and Page-Hinkley detectors for each sensor, processing observations sequentially.

## Experimental design

### Synthetic benchmark

The main experiment uses:

| Property | Configuration |
|---|---:|
| Observations | 6,000 |
| Sensor features | 4 |
| Injected point anomalies | 60 (1%) |
| Random seed | 42 |
| Supported drift types | Abrupt, gradual, incremental, recurring |

The generated CSV contains `time_index`, four sensor features, `anomaly_label`, and `regime_id`. A JSON metadata file records the generation configuration and known drift-event locations.

Generated CSV files under `data/synthetic/` are excluded by `.gitignore`; regenerate them before running experiments. Metadata JSON files are tracked.

### Chronological split

The principal abrupt-drift comparison uses:

| Window | Indices | Purpose |
|---|---:|---|
| Training | 0–1,199 | Fit models and scaler |
| Calibration | 1,200–1,499 | Set fixed anomaly thresholds |
| Pre-drift evaluation | 1,500–1,999 | Evaluate original operating state |
| Post-drift evaluation | 2,000–5,999 | Evaluate changed operating state |

The abrupt shift begins at observation **2,000**.

The `StandardScaler` is fitted only on training observations and reused without refitting. The training window contains 12 injected anomalies; these are not removed using ground-truth labels.

For the aligned detector comparison, each model receives the same four standardized sensor features. Each model's threshold is calibrated independently at the 99th percentile of its own scores on the same unfiltered calibration window, using NumPy's linear quantile method. Numerical thresholds differ because the models produce scores on different scales.

Ground-truth labels are not model features and are not used for training, prediction, drift detection, or threshold selection. They are used for retrospective offline evaluation. The distribution-analysis script separately uses labels to isolate known normal observations and group them by regime for descriptive analysis.

## Preliminary results

The following are measurements from **one synthetic abrupt-drift stream with seed 42**. They are preliminary and should not be interpreted as multi-seed estimates or real-world validation.

### Isolation Forest vs. Autoencoder

**Pre-drift (1,500–1,999; 500 observations, 8 anomalies)**

| Metric | Isolation Forest | Autoencoder |
|---|---:|---:|
| Precision | 0.3333 | **0.4375** |
| Recall | 0.2500 | **0.8750** |
| F1-score | 0.2857 | **0.5833** |
| False-positive rate | **0.0081** | 0.0183 |
| Average Precision (AP) | 0.3865 | **0.8660** |

**Post-drift (2,000–5,999; 4,000 observations, 39 anomalies)**

| Metric | Isolation Forest | Autoencoder |
|---|---:|---:|
| Precision | **0.0115** | 0.0099 |
| Recall | **0.9231** | 0.8974 |
| F1-score | **0.0228** | 0.0195 |
| False-positive rate | **0.7788** | 0.8856 |
| Average Precision (AP) | 0.0414 | **0.5167** |

**Interpretation:** Both static detectors experienced severe false-positive inflation after the shift when their thresholds remained fixed. The Autoencoder retained more ranking signal, as reflected by higher post-drift Average Precision, but its thresholded alerting was also unreliable. These results apply only to this stream, seed, configuration, and protocol.

### ADWIN vs. Page-Hinkley

The drift-detection experiment processes all observations sequentially. Each algorithm has one independent detector per sensor. Standardized sensor values are mapped to a bounded signal using:

`u = 0.5 + arctan(z) / pi`

where `z` is computed using the existing training-fitted scaler.

For the abrupt-drift stream (ground-truth drift at observation 2,000):

| Measurement | ADWIN | Page-Hinkley |
|---|---:|---:|
| First system-level detection | 2,047 | 2,137 |
| Detection delay | **47 observations** | 137 observations |
| Sensors detecting drift | 4 of 4 | 4 of 4 |
| Pre-drift false alarms | 0 | 0 |
| Drift detected | Yes | Yes |

The run used River 0.28.0, ADWIN with `delta=0.002`, and Page-Hinkley with `mode="both"` and the installed library defaults for the remaining parameters.

**Interpretation:** ADWIN detected this particular abrupt shift earlier under the selected configurations. A single-stream result does not establish that it is universally faster or more reliable.

## Methodological safeguards

- Preserve chronological order; do not shuffle the stream.
- Exclude `time_index`, `anomaly_label`, and `regime_id` from model inputs.
- Fit preprocessing only on the training window.
- Keep calibration and evaluation windows separate.
- Freeze thresholds before pre-drift and post-drift evaluation.
- Use ground-truth labels only for retrospective diagnostics and evaluation.
- Report synthetic findings separately from future real-world results.
- Record random seeds, configurations, package versions, and outputs.

## Repository structure

```text
DriftGuard/
├── artifacts/
│   ├── autoencoder/
│   ├── drift_detection/
│   └── model_comparison/
├── data/synthetic/             # Generated CSVs are gitignored; metadata is tracked
├── reports/
│   ├── autoencoder/
│   ├── distribution_analysis/
│   ├── drift_detection/
│   ├── figures/
│   ├── isolation_forest/
│   └── model_comparison/
├── scripts/
│   ├── generate_synthetic.py
│   ├── visualize_synthetic.py
│   ├── analyze_distribution.py
│   ├── run_isolation_forest.py
│   ├── train_autoencoder.py
│   ├── score_autoencoder.py
│   ├── evaluate_autoencoder.py
│   ├── compare_detectors.py
│   └── run_drift_detection.py
├── src/driftguard/
│   ├── data/
│   └── models/
├── tests/
└── pyproject.toml
```

## Setup

Developed and tested with Python 3.11 in a Conda environment. On Windows PowerShell:

```powershell
conda create -n driftlab python=3.11 -y
conda activate driftlab
python -m pip install --upgrade pip
python -m pip install -e ".[analysis,dev]"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install river
```

PyTorch and River are installed separately because they are not declared in the current `pyproject.toml` extras.

Verify the environment:

```powershell
python -c "import sys, torch, river; print(sys.executable); print(torch.__version__); print(river.__version__)"
```

## Reproduce the experiments

Run commands from the repository root with `driftlab` activated.

**1. Generate the abrupt-drift stream**

```powershell
python scripts/generate_synthetic.py --drift-type abrupt --seed 42
```

Other supported drift types are `gradual`, `incremental`, and `recurring`.

**2. Visualize and analyse**

```powershell
python scripts/visualize_synthetic.py --input data/synthetic/abrupt_seed_42.csv
python scripts/analyze_distribution.py --input data/synthetic/abrupt_seed_42.csv
```

**3. Run the Isolation Forest baseline**

```powershell
python scripts/run_isolation_forest.py --input data/synthetic/abrupt_seed_42.csv
```

**4. Train and evaluate the Autoencoder**

```powershell
python scripts/train_autoencoder.py --input data/synthetic/abrupt_seed_42.csv
python scripts/score_autoencoder.py --input data/synthetic/abrupt_seed_42.csv
python scripts/evaluate_autoencoder.py
```

**5. Compare the detectors**

```powershell
python scripts/compare_detectors.py --input data/synthetic/abrupt_seed_42.csv
```

**6. Run streaming drift detection**

```powershell
python scripts/run_drift_detection.py
```

**7. Run tests**

```powershell
python -m pytest -v
```

Use `--help` on individual scripts to inspect optional arguments.

## Limitations and future work

- The reported comparison uses one synthetic abrupt-drift stream and one random seed.
- Only 8 anomalies occur in the pre-drift evaluation window, so pre-drift point estimates have substantial sampling uncertainty.
- The synthetic sensor features are not measurements from a real industrial process.
- The current ADWIN and Page-Hinkley implementation monitors each sensor marginally; it may miss correlation or covariance changes that do not substantially alter individual sensor means.
- The bounded arctangent transform compresses extreme values and can reduce sensitivity to very large tail changes.
- Drift alarms are not yet connected to automatic model retraining or replacement.
- Multi-seed evaluation, experiments across all four drift scenarios, real-world dataset validation, and adaptation strategies remain future work.

## Related research

The project is informed by research on state-transition-aware anomaly detection under concept drift, including:

- Bin Li, Shubham Gupta, and Emmanuel Müller, **“State-Transition-Aware Anomaly Detection Under Concept Drifts,”** *Data & Knowledge Engineering* (2024). https://doi.org/10.1016/j.datak.2024.102365

## Collaborators

- **Annesha Chakraborty**
- **Ayan Chatterjee**

DriftGuard is a collaborative project. Individual contributions should be described separately and accurately in personal applications.
