# DriftGuard

**When Normal Changes: Evaluating Trustworthiness and Adaptive Reliability of Anomaly Detection Systems Under Concept Drift**

DriftGuard is an empirical research project examining how anomaly detectors behave when the distribution of normal observations changes over time. The initial stage focuses on controlled synthetic streams with separately labelled distribution shifts and injected point anomalies.

> The initial generator creates synthetic sensor-like data. It is not a real industrial dataset and its results must not be presented as evidence from an actual industrial deployment.

## Research questions

1. How does a static anomaly detector behave when the normal-data distribution changes?
2. How do periodic, drift-triggered and state-aware adaptation strategies compare?
3. How does anomaly contamination in an adaptation buffer affect later detection reliability?
4. What reliability improvements, if any, justify the computational cost of adaptation?

## Current implementation

- [x] Controlled synthetic multivariate stream generator
- [x] Abrupt, gradual, incremental and recurring normal-state changes
- [x] Separately labelled point anomalies
- [x] Drift-event metadata with known transition locations
- [x] Reproducible generation from a fixed seed
- [ ] Static anomaly detection baselines
- [ ] Autoencoder baseline
- [ ] Drift detectors and adaptation strategies
- [ ] Reproduction of the STAD method
- [ ] Real-world dataset evaluation

## Setup

```bash
conda create -n driftlab python=3.11 -y
conda activate driftlab
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Generate a stream

```bash
python scripts/generate_synthetic.py --drift-type abrupt --seed 42
```

Available drift types: `abrupt`, `gradual`, `incremental`, `recurring`.

The script writes a CSV and a JSON metadata file under `data/synthetic/`.

## Run tests

```bash
pytest -q
```

## Ground-truth label policy

`anomaly_label`, `regime_id` and `drift_events` describe the data-generating process. They are reserved for evaluation and plotting. Do not provide these labels to a detector, drift detector, adaptation procedure or threshold-selection procedure.

## Research integrity

- Keep chronological order; do not randomly shuffle the stream.
- Score an observation before using it in any permitted online update.
- Do not use test labels for adaptation or hyperparameter selection.
- Report synthetic and real-world results separately.
- Distinguish reproduced methods from proposed extensions.
- Record configuration, seed, software versions and execution commands for each experiment.
