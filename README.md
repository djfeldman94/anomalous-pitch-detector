# Anomalous Pitch Detector

A transformer-based anomaly detector for MLB pitch manipulation, built to investigate whether the Clase/Ortiz pitch-fixing scandal is detectable from public Statcast data alone.

Write-up: [Detecting Rigged Pitches: Building a Transformer-Based Anomaly Detector for the Clase Scandal](https://dylanfeldman.me/blog/misc/detecting-rigged-pitches-transformer-anomaly-detector-clase-scandal/)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Structure

- `src/dataset.py` — memory-efficient Statcast dataset
- `src/model.py` — `PitchTransformer` architecture
- `notebooks/01_data_exploration.ipynb` — Statcast schema exploration
- `notebooks/02_model.ipynb` — training and evaluation
- `notebooks/03_anomaly_detection.ipynb` — anomaly scoring on Clase's data
- `anomalous-pitch-detection-plan.md` — original project plan
