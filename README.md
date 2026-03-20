# Credit Risk MLOps

End-to-end machine learning system for credit default prediction — from data exploration to a production API with drift monitoring.

The dataset comes from a real Kaggle competition (Home Credit), with 307,511 credit applications and a heavy class imbalance of 91.9% / 8.1%. Exactly the kind of problem you find in production.

---

## What does this project do?

It predicts the probability that a customer will default on their loan. The API receives customer data and returns a business recommendation:

```json
{
  "default_probability": 0.024,
  "recommendation": "APPROVE",
  "risk_level": "LOW",
  "message": "Default probability 2.4% — low risk, credit recommended"
}
```

On the test set, the model catches 68.7% of actual defaults — equivalent to avoiding roughly **$1.2M USD** in credit losses.

---

## Stack

- **LightGBM** for the model — handles class imbalance natively and is the industry standard for credit risk
- **MLflow** to track every experiment with its parameters and metrics
- **FastAPI** to serve the model as a REST API
- **Docker** so everything runs the same on any machine
- **Evidently** to detect when production data starts drifting from training data
- **SHAP** to explain why the model makes each decision

---

## Results

| Metric | Value |
|---|---|
| ROC-AUC | 0.7696 |
| Recall | 0.6755 |
| Precision | 0.1759 |

I used ROC-AUC as the main metric instead of accuracy because with 91.9% negative class, a model that always predicts "no default" would get 91.9% accuracy without learning anything useful.

---

## Something I find interesting

The most predictive features according to SHAP are `EXT_SOURCE_1/2/3` — external credit bureau scores. But `CREDIT_TERM`, a feature I built during feature engineering (annuity / credit amount), shows up in the **top 3 by importance**. That validates that the feature engineering actually added value beyond the original dataset variables.

I also noticed that `NAME_EDUCATION_TYPE` has a natural ordering (Lower secondary → Academic degree), so I used `LabelEncoder` with an explicit order instead of the alphabetical `cat.codes` I used for other categorical variables. A small detail, but it helps the model learn the right relationship.

---

## Drift monitoring

I used Evidently to simulate what would happen if production data shifts. With a 40% income increase and a 25% drop in external scores, **6 out of 14 features show significant drift** — including the 2 most important ones for the model.

Without monitoring, the model would be making decisions on data completely different from what it was trained on, and nobody would notice until the business results degraded.

---

## How to run it

```bash
git clone https://github.com/your-username/credit-risk-mlops
cd credit-risk-mlops
docker compose up
```

API available at `http://localhost:8000/docs`

To run it without Docker:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Download dataset from Kaggle → data/raw/
# Run notebooks in order: 01 → 02 → 03 → 04

cd src && python -m uvicorn main:app --reload
```

> Dataset not included (166 MB). Download it from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and place it in `data/raw/`.

---

## What's next

- Request logging in the API for real-time drift monitoring
- Automated retraining pipeline with Prefect when drift exceeds 20%
- CI/CD with GitHub Actions
- Fairness analysis on `CODE_GENDER` and `NAME_EDUCATION_TYPE`

---

**Mickel** — March 2026