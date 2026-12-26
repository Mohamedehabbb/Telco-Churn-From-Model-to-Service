# Telco Churn: from model to service

[![ci](https://github.com/Mohamedehabbb/churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamedehabbb/churn-mlops/actions/workflows/ci.yml)

Which telecom customers are about to leave, and whom should a retention team contact first?

**Contacting the riskiest 20% of customers reaches 52% of churners.**

| Hold-out metric (1,409 customers) | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.846 | 0.824 – 0.868 |
| PR-AUC | 0.664 | 0.611 – 0.713 |
| Recall | 0.754 | 0.708 – 0.797 |
| Precision | 0.548 | 0.503 – 0.589 |

## How it works
```mermaid
flowchart LR
  A[CSV] --> B[5-fold CV: 3 models] --> C[Threshold for 75% recall] --> D[Hold-out test]
  D --> E[FastAPI service]
  B --> F[MLflow]
  E -.new data.-> G[PSI drift check]
```

## Findings
| Targeting value | What drives predictions |
|---|---|
| ![gains](reports/gains.png) | ![drivers](reports/drivers.png) |

| Precision vs recall | Calibration |
|---|---|
| ![pr](reports/precision_recall.png) | ![calibration](reports/calibration.png) |

Tenure and contract type matter most. These are associations in the model, not proof that changing them would keep a customer.

## Design decisions
- **Model and threshold chosen on training folds only**, so the test score is not tuned on the test set.
- **Recall target of 75%**, assuming a missed churner costs more than an unneeded offer. The price is that about 45% of flagged customers would have stayed.
- **One pipeline object** holds preprocessing and model, so training and serving cannot drift apart.
- **Strict API schema** rejects unknown categories instead of silently scoring them.

## Run
    pip install -r requirements.txt
    python -m churn.train && python evaluate.py
    pytest -q
    uvicorn api.main:app          # interactive docs at /docs
    python monitor.py new.csv     # exit code 1 if any feature has PSI > 0.2
    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Limitations
Single static snapshot (IBM Telco sample data), no time-based validation, drift checks on inputs only, and no experiment measuring whether retention offers work. An A/B test is the next step.
