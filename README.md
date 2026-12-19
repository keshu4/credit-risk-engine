# Credit Risk Engine

A service that predicts how likely a loan applicant is to default, and decides whether to
approve the loan.

## Why

When a lender approves someone who later stops paying, it loses most of the money it lent.
When it turns away someone who would have repaid, it only loses the interest it could have
earned. Because the first mistake costs far more, approving everyone with less than a 50%
chance of default is the wrong rule. The threshold should be set by money, not by the 50%
default.

This project trains a model on 307,511 real loan applications from Home Credit, a consumer
lender (the [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
dataset). It then picks the approval threshold that earns the most, and serves the result
through an API.

## How it works

1. **Data.** Each application comes with the applicant's history: loans at other lenders
   (from the credit bureau), their monthly status, earlier Home Credit loans, and every
   instalment payment. That is 8 tables and about 2.7 GB. The history tables are summarised
   into one row per applicant, for example the number of past loans, the worst delay on a
   payment, or the share of instalments paid late.
2. **Model.** A LightGBM model is trained with 5-fold cross-validation. 20% of the
   applicants are set aside at the start and used only once, at the end, to report the
   numbers below.
3. **Probabilities.** The model's scores are adjusted with isotonic regression so that a
   predicted 10% really means about 10 in 100 such applicants default.
4. **Approval threshold.** The project assumes the lender earns 12% of a loan when it is
   repaid and loses 60% when it is not. It picks the threshold that gives the highest profit.
   The threshold is chosen on training data and checked on the held-out 20%.
5. **Explanations.** Every decision can come with the main reasons behind it (SHAP values),
   for example "low external credit score raised the risk".
6. **Serving.** A FastAPI service in a Docker container, deployed on Render.

## Results

These numbers are written by `make report` from the saved outputs in `reports/`.

<!-- METRICS:START -->
Run `make pipeline`, `make submit` and `make report` to fill in this table.
<!-- METRICS:END -->

| Calibration on held-out applicants | Profit at each approval threshold |
|---|---|
| ![calibration](reports/figures/calibration.png) | ![profit](reports/figures/profit_curve.png) |

![Main drivers of predicted risk](reports/figures/shap_importance.png)

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), Docker, and the Kaggle CLI. You also need to
accept the competition rules on Kaggle.

```bash
make setup          # install Python 3.12 and the dependencies
make smoke          # run the whole pipeline on small fake data (about 30 seconds)
make data           # download (or check) the data and convert it to Parquet
make pipeline       # features, training, evaluation, profit analysis, explanations
make submit         # send predictions to Kaggle and record the leaderboard score
make docker-build
make docker-run     # then, in another terminal: make latency
```

Optional: `make tune` runs one hyperparameter search, and `make xgb` adds an XGBoost
comparison.

## API

| Endpoint | What it does |
|---|---|
| `GET /` | short overview with the main metrics |
| `GET /docs` | interactive API documentation |
| `GET /health` | health check |
| `GET /example` | a full example input (median values, not a real person) |
| `GET /model` | model version, threshold and metrics |
| `POST /predict` | probability of default, approve or decline, and optional reasons |

```bash
curl -s -X POST "$URL/predict" -H 'Content-Type: application/json' -d '{
  "features": {"EXT_SOURCE_2": 0.62, "EXT_SOURCE_3": 0.51, "AMT_CREDIT": 450000,
               "AMT_INCOME_TOTAL": 180000, "CODE_GENDER": "F"},
  "explain": true, "top_k": 3}'
```

Fields you leave out are treated as missing. The API works out the simple ratios (such as
loan amount divided by income) itself, using the same formulas as training. A test checks
that the two versions give the same values.

## Limitations

- The 12% margin and 60% loss are assumptions, not Home Credit's real figures. Both can be
  changed with `--margin` and `--lgd`.
- The API expects the credit-history summaries to be sent in. A real lender would pull them
  from a feature store. If they are left out, the model treats the applicant as having no
  history.
- The data has no application dates, so the split is random rather than by time.
- The free Render service sleeps after 15 minutes without traffic. The first request after
  that takes about a minute.

## Project layout

```
src/credit_risk_engine/
  data/        download and check the CSV files, convert them to Parquet
  features/    one row per applicant from the 8 tables
  modeling/    split, training, calibration, metrics, profit, explanations, Kaggle submission
  serving/     model bundle export, scoring, FastAPI app, latency test
models/        the model the API serves
reports/       metrics, latency results, figures
deploy/        Dockerfile and Hugging Face deployment script
tests/         unit tests, fake data generator, end-to-end smoke test
```
