from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import (
    CATBOOST_PARAMS,
    ID_COLUMN,
    LIGHTGBM_PARAMS,
    N_FOLDS,
    OUTPUT_DIR,
    RANDOM_STATE,
    TREE_MODELS,
    TARGET_COLUMN,
    TRAIN_FILE,
    XGBOOST_PARAMS,
)
from .features import add_digit_keys, create_features
from .train import build_pipeline, fit_classifier

CONFIG_PARAMS = {
    "xgboost": XGBOOST_PARAMS,
    "lightgbm": LIGHTGBM_PARAMS,
    "catboost": CATBOOST_PARAMS,
}


def suggest_params(trial: optuna.Trial, model_type: str) -> dict:
    if model_type == "lightgbm":
        return {
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 1000, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0, log=True),
        }
    if model_type == "xgboost":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0, log=True),
        }
    if model_type == "catboost":
        return {
            "depth": trial.suggest_int("depth", 2, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "border_count": trial.suggest_categorical("border_count", [128, 254]),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        }
    raise ValueError(f"Mô hình không được hỗ trợ: {model_type}")


SPACE_DEFAULTS = {
    "lightgbm": dict(num_leaves=31, min_child_samples=20, colsample_bytree=0.9, subsample=1.0,
                     reg_lambda=1e-3, reg_alpha=1e-3, scale_pos_weight=1.0),
    "xgboost": dict(max_depth=6, min_child_weight=1.0, colsample_bytree=0.9, subsample=1.0,
                    reg_lambda=1.0, reg_alpha=1e-3, gamma=0.0, scale_pos_weight=1.0),
    "catboost": dict(depth=6, l2_leaf_reg=3.0, border_count=254, random_strength=1.0),
}


def current_params(model_type: str) -> dict:
    config = CONFIG_PARAMS[model_type]
    return {key: config.get(key, value) for key, value in SPACE_DEFAULTS[model_type].items()}


def best_iteration(classifier, model_type: str) -> int:
    if model_type == "lightgbm":
        return int(classifier.best_iteration_)
    if model_type == "xgboost":
        return int(classifier.best_iteration)
    return int(classifier.get_best_iteration())


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Tune siêu tham số bằng Optuna cho xgboost / lightgbm / catboost."
    )
    parser.add_argument("--model", choices=TREE_MODELS, required=True)
    parser.add_argument("--trials", type=int, default=30, help="Số trial tối đa (mặc định 30)")
    parser.add_argument("--timeout", type=int, default=None, help="Dừng sau số giây này")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--eval-folds",
        type=int,
        default=1,
        help=f"Số fold (trong {N_FOLDS}-fold) dùng để chấm điểm, lấy AUC trung bình; mặc định 1",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Cố định learning_rate khi tune; mặc định lấy từ config.py",
    )
    parser.add_argument("--early-stopping-rounds", type=int, default=200)
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Dùng một phần dữ liệu để tune nhanh (0, 1]",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="Lưu study để chạy tiếp lần sau, ví dụ sqlite:///outputs/optuna.db",
    )
    parser.add_argument(
        "--target-encoding",
        action="store_true",
        help="Tune trên bộ feature có target encoding (giống train.py --target-encoding)",
    )
    parser.add_argument(
        "--te-extended",
        action="store_true",
        help="Cùng với --target-encoding: thêm TE cho risk_flags và các cặp feature mạnh",
    )
    parser.add_argument(
        "--digit-keys",
        action="store_true",
        help="Tune trên bộ feature có target encoding cho khoá chữ số (giống train.py --digit-keys)",
    )
    parser.add_argument("--study-name", default=None, help="Mặc định tune_<model>")
    parser.add_argument("--output", type=Path, default=None, help="Mặc định outputs/tune_<model>.json")
    args = parser.parse_args()

    if not 1 <= args.eval_folds <= N_FOLDS:
        parser.error(f"--eval-folds phải trong khoảng 1..{N_FOLDS}")
    if not 0 < args.sample_fraction <= 1:
        parser.error("--sample-fraction phải nằm trong khoảng (0, 1]")
    if args.te_extended and not args.target_encoding:
        parser.error("--te-extended cần --target-encoding")
    if args.device == "gpu" and args.model == "lightgbm":
        print("Cảnh báo: lightgbm bản cài từ pip không hỗ trợ GPU, chuyển sang CPU.")
        args.device = "cpu"

    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    train_df = pd.read_csv(TRAIN_FILE)
    if args.sample_fraction < 1.0:
        train_df = train_df.sample(frac=args.sample_fraction, random_state=RANDOM_STATE)
    train_df = create_features(train_df.reset_index(drop=True))
    if args.digit_keys:
        train_df = add_digit_keys(train_df)
    y = train_df[TARGET_COLUMN].astype(int)
    X = train_df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    scale_pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    folds = []
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for train_index, valid_index in list(splitter.split(X, y))[: args.eval_folds]:
        preprocessor = build_pipeline(
            scale_pos_weight,
            args.model,
            target_encoding=args.target_encoding,
            te_extended=args.te_extended,
            digit_keys=args.digit_keys,
        ).named_steps["preprocessor"]
        folds.append(
            (
                preprocessor.fit_transform(X.iloc[train_index], y.iloc[train_index]),
                y.iloc[train_index],
                preprocessor.transform(X.iloc[valid_index]),
                y.iloc[valid_index],
            )
        )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, args.model)
        if args.learning_rate is not None:
            params["learning_rate"] = args.learning_rate
        scores, iterations = [], []
        for step, (X_tr, y_tr, X_va, y_va) in enumerate(folds):
            classifier = build_pipeline(
                scale_pos_weight, args.model, args.device
            ).named_steps["classifier"]
            classifier.set_params(**params)
            fit_classifier(
                classifier, args.model, X_tr, y_tr, X_va, y_va, args.early_stopping_rounds
            )
            scores.append(roc_auc_score(y_va, classifier.predict_proba(X_va)[:, 1]))
            iterations.append(best_iteration(classifier, args.model))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("best_iteration", int(np.mean(iterations)))
        return float(np.mean(scores))

    study = optuna.create_study(
        study_name=args.study_name or f"tune_{args.model}",
        storage=args.storage,
        load_if_exists=args.storage is not None,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    if len(study.trials) == 0:
        study.enqueue_trial(current_params(args.model))

    start = time.time()

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.PRUNED:
            print(f"[{trial.number:>3}] pruned")
            return
        if trial.state != optuna.trial.TrialState.COMPLETE:
            print(f"[{trial.number:>3}] {trial.state.name}")
            return
        mark = " *best*" if trial.number == study.best_trial.number else ""
        print(
            f"[{trial.number:>3}] auc={trial.value:.5f} "
            f"trees={trial.user_attrs.get('best_iteration')} "
            f"best={study.best_value:.5f} ({time.time() - start:.0f}s){mark}",
            flush=True,
        )

    print(
        f"Tune {args.model} trên {args.device}: {args.trials} trial, "
        f"{args.eval_folds} fold, {len(X)} dòng"
    )
    study.optimize(
        objective, n_trials=args.trials, timeout=args.timeout, callbacks=[log_trial]
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    baseline = completed[0].value if completed else None
    best = study.best_trial
    best_params = CONFIG_PARAMS[args.model] | best.params
    if args.learning_rate is not None:
        best_params["learning_rate"] = args.learning_rate

    print("\n=== Kết quả ===")
    if baseline is not None:
        print(f"Config hiện tại (trial 0): AUC {baseline:.5f}")
    print(f"Tốt nhất (trial {best.number}):   AUC {best.value:.5f}")
    print(f"Số cây trung bình: {best.user_attrs.get('best_iteration')}")
    print("Tham số thay đổi so với config.py:")
    for key, value in best.params.items():
        old = CONFIG_PARAMS[args.model].get(key, "(mặc định)")
        print(f"  {key}: {old} -> {value:.4g}" if isinstance(value, float) else f"  {key}: {old} -> {value}")

    output = args.output or OUTPUT_DIR / f"tune_{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "model_type": args.model,
                "device": args.device,
                "eval_folds": args.eval_folds,
                "target_encoding": args.target_encoding,
                "te_extended": args.te_extended,
                "digit_keys": args.digit_keys,
                "n_samples": len(X),
                "baseline_auc": baseline,
                "best_auc": best.value,
                "best_trial": best.number,
                "best_iteration": best.user_attrs.get("best_iteration"),
                "best_params": best_params,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    trials_file = output.with_name(f"{output.stem}_trials.csv")
    study.trials_dataframe().to_csv(trials_file, index=False)
    print(f"\nĐã lưu {output} và {trials_file}")
    print("Cập nhật config.py bằng best_params trong file JSON nếu AUC tốt hơn rõ rệt.")


if __name__ == "__main__":
    main()
