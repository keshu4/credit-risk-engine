from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from credit_risk_engine.config import ARTIFACTS_DIR, SEED
from credit_risk_engine.modeling.data import load_train
from credit_risk_engine.modeling.train import LGBM_PARAMS, fit, predict
from credit_risk_engine.utils import log, setup_logging, stage, write_json


def main() -> None:
    import optuna

    parser = argparse.ArgumentParser(description="Optuna sweep for LightGBM.")
    parser.add_argument("--trials", type=int, default=25)
    args = parser.parse_args()
    setup_logging()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    d = load_train()
    dev = d.dev
    tr, va = dev[d.fold[dev] != 0], dev[d.fold[dev] == 0]

    def objective(trial: optuna.Trial) -> float:
        params = LGBM_PARAMS | {
            "learning_rate": 0.1,
            "num_leaves": trial.suggest_int("num_leaves", 16, 96),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_sum_hessian_in_leaf": trial.suggest_float(
                "min_sum_hessian_in_leaf", 1, 100, log=True
            ),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.15, 0.8),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0, 0.5),
        }
        model, best = fit(
            "lgbm", params, d.X[tr], d.y[tr], d.X[va], d.y[va], rounds=3000, features=d.features
        )
        auc = float(roc_auc_score(d.y[va], predict("lgbm", model, d.X[va], best)))
        log.info("trial %3d AUC %.5f (%d rounds)", trial.number, auc, best)
        return auc

    baseline = {
        k: LGBM_PARAMS[k]
        for k in (
            "num_leaves",
            "max_depth",
            "min_sum_hessian_in_leaf",
            "feature_fraction",
            "bagging_fraction",
            "lambda_l1",
            "lambda_l2",
            "min_gain_to_split",
        )
    }
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(baseline)
    with stage(f"optuna sweep ({args.trials} trials)"):
        study.optimize(objective, n_trials=args.trials)
    log.info("best AUC %.5f (defaults %.5f)", study.best_value, study.trials[0].value)
    write_json(
        ARTIFACTS_DIR / "params" / "lgbm.json",
        {
            "params": study.best_params,
            "fold0_auc_at_lr_0.1": study.best_value,
            "default_fold0_auc": study.trials[0].value,
            "trials": args.trials,
            "all_aucs": [
                t.value for t in study.trials if t.value is not None and np.isfinite(t.value)
            ],
        },
    )


if __name__ == "__main__":
    main()
