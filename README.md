# Smart Crop Recommendation System

Bachelor's thesis project, Department of Smart Computing, Kyungdong University Global.

A web-based, software-only system that recommends a crop from seven soil and weather inputs
(N, P, K, temperature, humidity, pH, rainfall). Six classifiers are compared with stratified
5-fold cross-validation; the selected model is evaluated once on a held-out test set and used in a
Streamlit app.

## Files

| File | Purpose |
|---|---|
| `crop_experiment.py` | Audits the data, compares six models, selects one, evaluates on the test set, saves the pipeline |
| `crop_app.py` | Streamlit web application (loads the saved pipeline) |
| `data/` | Put `Crop_recommendation.csv` here (see `data/README.md`) |
| `results/` | Outputs of the experiment script (metrics, confusion matrix, saved model) |
| `requirements.txt` | Python libraries |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Run the experiment

```bash
python crop_experiment.py data/Crop_recommendation.csv
```

This writes to `results/`: `audit.json`, `class_distribution.png`, `cv_results.csv`,
`test_metrics.json`, `classification_report.csv`, `confusion_matrix.png`,
`crop_pipeline.joblib` and `feature_ranges.json`. All random steps use seed 42.

## 2. Run the web app

```bash
streamlit run crop_app.py
```

Run it from this folder, because the app reads `results/crop_pipeline.joblib` and
`results/feature_ranges.json`.

## Results reported in the thesis

- Cross-validation (training set): Gaussian Naive Bayes macro F1 0.9949 ± 0.0042;
  Random Forest 0.9943 ± 0.0048.
- Held-out test (440 records): Gaussian Naive Bayes accuracy 0.9955, macro F1 0.9954.

## Limitations

Recommendations are limited to the 22 crops and value ranges of the public dataset and are
decision support only, not a replacement for agronomic advice.

## Dataset

Crop Recommendation Dataset (Kaggle). See the thesis reference list.
