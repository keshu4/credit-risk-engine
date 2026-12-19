from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from credit_risk_engine.config import ARTIFACTS_DIR, ID, SEED, TARGET
from credit_risk_engine.modeling.data import feature_names, load_test, load_train
from credit_risk_engine.modeling.split import N_FOLDS
from credit_risk_engine.utils import log, peak_rss_mb, read_json, setup_logging, stage, write_json

MAX_ROUNDS = 10_000
EARLY_STOP = 100

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 34,
    "max_depth": 8,
    "min_sum_hessian_in_leaf": 39.3,
    "min_gain_to_split": 0.02,
    "lambda_l1": 0.04,
    "lambda_l2": 0.07,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.87,
    "bagging_freq": 1,
    "max_bin": 255,
    "verbose": -1,
    "seed": SEED,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "eta": 0.03,
    "max_depth": 6,
    "min_child_weight": 30,
    "subsample": 0.85,
    "colsample_bytree": 0.5,
    "lambda": 1.0,
    "alpha": 0.04,
    "tree_method": "hist",
    "max_bin": 256,
    "seed": SEED,
}

MODEL_FILE = {"lgbm": "lgbm.txt", "xgb": "xgb.json"}


def fit(kind, params, X_tr, y_tr, X_va=None, y_va=None, rounds=MAX_ROUNDS, features=None):
    if kind == "lgbm":
        import lightgbm as lgb

        dtr = lgb.Dataset(X_tr, y_tr, feature_name=features, free_raw_data=True)
        if X_va is None:
            booster = lgb.train(params, dtr, num_boost_round=rounds)
            return booster, rounds
        dva = lgb.Dataset(X_va, y_va, reference=dtr)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=rounds,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(500)],
        )
        return booster, booster.best_iteration

    import xgboost as xgb

    p = {k: v for k, v in params.items() if k != "seed"} | {"seed": params.get("seed", SEED)}
    dtr = xgb.QuantileDMatrix(X_tr, y_tr, feature_names=features)
    if X_va is None:
        return xgb.train(p, dtr, num_boost_round=rounds), rounds
    dva = xgb.QuantileDMatrix(X_va, y_va, ref=dtr, feature_names=features)
    booster = xgb.train(
        p,
        dtr,
        num_boost_round=rounds,
        evals=[(dva, "valid")],
        early_stopping_rounds=EARLY_STOP,
        verbose_eval=500,
    )
    return booster, booster.best_iteration + 1


def predict(kind, model, X, rounds: int) -> np.ndarray:
    if kind == "lgbm":
        return model.predict(X, num_iteration=rounds)
    return model.inplace_predict(X, iteration_range=(0, rounds))


def save_model(kind, model, rounds: int) -> None:
    path = ARTIFACTS_DIR / "models" / MODEL_FILE[kind]
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "lgbm":
        model.save_model(str(path), num_iteration=rounds)
    else:
        model.save_model(str(path))


def params_for(kind: str, lr: float | None) -> dict:
    base = dict(LGBM_PARAMS if kind == "lgbm" else XGB_PARAMS)
    tuned = read_json(ARTIFACTS_DIR / "params" / f"{kind}.json")
    if tuned:
        log.info("using tuned params from artifacts/params/%s.json", kind)
        base.update(tuned["params"])
    if lr is not None:
        base["learning_rate" if kind == "lgbm" else "eta"] = lr
    return base


def save_preds(name: str, ids, y, pred) -> None:
    path = ARTIFACTS_DIR / "preds" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = {ID: ids, "pred": pred.astype(np.float64)}
    if y is not None:
        cols[TARGET] = y
    pl.DataFrame(cols).write_parquet(path)


def run(kind: str, lr: float | None, max_rounds: int) -> None:
    params = params_for(kind, lr)
    with stage("load features"):
        d = load_train()
        log.info("train matrix %s float32 (%.0f MB)", d.X.shape, d.X.nbytes / 1e6)
    dev, hold = d.dev, d.holdout

    oof = np.full(len(d.y), np.nan)
    fold_auc, best_rounds, t0 = [], [], time.perf_counter()
    for k in range(N_FOLDS):
        with stage(f"{kind} fold {k + 1}/{N_FOLDS}"):
            tr, va = dev[d.fold[dev] != k], dev[d.fold[dev] == k]
            model, best = fit(
                kind,
                params,
                d.X[tr],
                d.y[tr],
                d.X[va],
                d.y[va],
                rounds=max_rounds,
                features=d.features,
            )
            oof[va] = predict(kind, model, d.X[va], best)
            fold_auc.append(float(roc_auc_score(d.y[va], oof[va])))
            best_rounds.append(int(best))
            log.info("fold %d AUC %.5f at %d rounds", k + 1, fold_auc[-1], best)
            del model
            gc.collect()

    oof_auc = float(roc_auc_score(d.y[dev], oof[dev]))
    final_rounds = max(1, int(round(np.mean(best_rounds) * 1.1)))
    log.info(
        "CV AUC %.5f +/- %.5f (out-of-fold %.5f); final model uses %d rounds",
        np.mean(fold_auc),
        np.std(fold_auc),
        oof_auc,
        final_rounds,
    )

    with stage(f"{kind} final model on all dev rows"):
        final, _ = fit(kind, params, d.X[dev], d.y[dev], rounds=final_rounds, features=d.features)
        save_model(kind, final, final_rounds)
        hold_pred = predict(kind, final, d.X[hold], final_rounds)
        log.info("holdout AUC (raw) %.5f", roc_auc_score(d.y[hold], hold_pred))

    save_preds(f"{kind}_oof", d.ids[dev], d.y[dev], oof[dev])
    save_preds(f"{kind}_holdout", d.ids[hold], d.y[hold], hold_pred)
    del d
    gc.collect()

    with stage("score Kaggle test set"):
        test_ids, X_test = load_test()
        save_preds(f"{kind}_test", test_ids, None, predict(kind, final, X_test, final_rounds))

    write_json(
        ARTIFACTS_DIR / "metrics" / f"{kind}_cv.json",
        {
            "model": kind,
            "fold_auc": fold_auc,
            "fold_auc_mean": float(np.mean(fold_auc)),
            "fold_auc_std": float(np.std(fold_auc)),
            "oof_auc": oof_auc,
            "best_rounds": best_rounds,
            "final_rounds": final_rounds,
            "n_features": len(feature_names()),
            "params": params,
            "train_seconds": time.perf_counter() - t0,
            "peak_rss_mb": peak_rss_mb(),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM or XGBoost with 5-fold CV.")
    parser.add_argument("--model", choices=["lgbm", "xgb"], default="lgbm")
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate")
    parser.add_argument("--fast", action="store_true", help="lr 0.1, max 2000 rounds (smoke)")
    args = parser.parse_args()
    setup_logging()
    lr, max_rounds = (0.1, 2000) if args.fast else (args.lr, MAX_ROUNDS)
    with stage(f"train {args.model}"):
        run(args.model, lr, max_rounds)


if __name__ == "__main__":
    main()
