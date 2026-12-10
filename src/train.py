from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from xgboost import XGBClassifier

from .config import (
    BOOLEAN_COLUMNS,
    CATBOOST_PARAMS,
    CATEGORICAL_COLUMNS,
    COUNT_COLUMNS,
    DIGIT_TE_SMOOTH,
    EXTENDED_NUMERIC,
    GLMBOOST_PARAMS,
    ID_COLUMN,
    LIGHTGBM_PARAMS,
    LOGREG_MIN_FREQUENCY,
    LOGREG_PARAMS,
    MODEL_FILE,
    N_FOLDS,
    NUMERIC_COLUMNS,
    PAIR_COLUMNS,
    RANDOM_STATE,
    SUPPORTED_MODELS,
    SUBMISSION_FILE,
    TARGET_COLUMN,
    TARGET_ENCODE_COLUMNS,
    TARGET_ENCODE_EXTENDED,
    TEST_FILE,
    TRAIN_FILE,
    XGBOOST_PARAMS,
)
from .glmboost import GLMBoostClassifier
from .features import (
    add_count_features,
    add_digit_keys,
    create_features,
    digit_key_columns,
    fit_count_maps,
    prefix_te_names,
)


GPU_MODELS = ("xgboost", "catboost")
N_TREES_KEY = {
    "xgboost": "n_estimators",
    "lightgbm": "n_estimators",
    "catboost": "iterations",
    "glmboost": "n_estimators",
}
LINEAR_PREPROCESSING_MODELS = ("logreg", "glmboost")
ENGINEERED_NUMERIC = ["log_amount", "amount_to_balance_ratio", "txn_density", "night_transaction"]


def build_classifier(
    model_type: str,
    scale_pos_weight: float,
    device: str = "cpu",
    random_state: int = RANDOM_STATE,
):
    use_gpu = device == "gpu" and model_type in GPU_MODELS
    if model_type == "xgboost":
        params = {"scale_pos_weight": scale_pos_weight} | XGBOOST_PARAMS
        params["random_state"] = random_state
        if use_gpu:
            params["device"] = "cuda"
        return XGBClassifier(**params)
    if model_type == "lightgbm":
        params = {"scale_pos_weight": scale_pos_weight} | LIGHTGBM_PARAMS
        params["random_state"] = random_state
        return LGBMClassifier(**params)
    if model_type == "catboost":
        params = dict(CATBOOST_PARAMS)
        params["random_seed"] = random_state
        if use_gpu:
            params |= {"task_type": "GPU", "devices": "0"}
        return CatBoostClassifier(**params, cat_features=CATEGORICAL_COLUMNS)
    if model_type == "logreg":
        return LogisticRegression(**LOGREG_PARAMS, random_state=random_state)
    if model_type == "glmboost":
        return GLMBoostClassifier(**GLMBOOST_PARAMS, random_state=random_state)
    raise ValueError(f"Mô hình không được hỗ trợ: {model_type}")


def build_target_encoder(random_state: int = RANDOM_STATE, smooth="auto") -> Pipeline:
    # TargetEncoder.fit_transform tự cross-fit (5 fold nội bộ) nên giá trị encode
    # trên tập train không chứa nhãn của chính dòng đó -> không leak.
    # Đổi tên cột ra thành te_<col> để không trùng với cột số gốc.
    return Pipeline(
        steps=[
            (
                "encoder",
                TargetEncoder(
                    target_type="binary",
                    smooth=smooth,
                    cv=5,
                    shuffle=True,
                    random_state=random_state,
                ),
            ),
            ("rename", FunctionTransformer(feature_names_out=prefix_te_names)),
        ]
    )


def build_pipeline(
    scale_pos_weight: float,
    model_type: str = "xgboost",
    device: str = "cpu",
    target_encoding: bool = False,
    extra_numeric: list[str] | None = None,
    random_state: int = RANDOM_STATE,
    te_extended: bool = False,
    digit_keys: bool = False,
) -> Pipeline:
    numeric_columns = NUMERIC_COLUMNS + ENGINEERED_NUMERIC + list(extra_numeric or [])
    te_columns = list(TARGET_ENCODE_COLUMNS)
    if te_extended:
        numeric_columns += EXTENDED_NUMERIC
        te_columns += TARGET_ENCODE_EXTENDED

    if model_type in LINEAR_PREPROCESSING_MODELS:
        return build_logreg_pipeline(
            numeric_columns,
            target_encoding,
            random_state,
            te_extended,
            te_columns,
            digit_keys,
            model_type=model_type,
        )

    transformers = [
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_columns + BOOLEAN_COLUMNS,
        )
    ]

    if model_type == "catboost":
        transformers.append(
            (
                "categorical",
                SimpleImputer(strategy="most_frequent"),
                CATEGORICAL_COLUMNS,
            )
        )
    else:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        ),
                    ]
                ),
                CATEGORICAL_COLUMNS,
            )
        )

    if target_encoding:
        transformers.append(
            ("target", build_target_encoder(random_state), te_columns)
        )
    if digit_keys:
        transformers.append(
            (
                "digits",
                build_target_encoder(random_state, smooth=DIGIT_TE_SMOOTH),
                digit_key_columns(),
            )
        )

    if model_type == "catboost":
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    else:
        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    classifier = build_classifier(model_type, scale_pos_weight, device, random_state)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def build_logreg_pipeline(
    numeric_columns: list[str],
    target_encoding: bool,
    random_state: int = RANDOM_STATE,
    te_extended: bool = False,
    te_columns: list[str] | None = None,
    digit_keys: bool = False,
    model_type: str = "logreg",
) -> Pipeline:
    onehot_columns = CATEGORICAL_COLUMNS + PAIR_COLUMNS + NUMERIC_COLUMNS
    if te_extended:
        onehot_columns = onehot_columns + TARGET_ENCODE_EXTENDED
    transformers = [
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "scaler",
                        QuantileTransformer(
                            output_distribution="normal",
                            n_quantiles=1000,
                            subsample=200_000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            numeric_columns,
        ),
        ("boolean", "passthrough", BOOLEAN_COLUMNS),
        (
            # Dữ liệu synthetic: mỗi giá trị của cột số mang thông tin riêng,
            # nên one-hot cả cột số để model tuyến tính học được hiệu ứng phi tuyến.
            "onehot",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=LOGREG_MIN_FREQUENCY,
                sparse_output=True,
            ),
            onehot_columns,
        ),
    ]
    if target_encoding:
        encoder = build_target_encoder(random_state)
        encoder.steps.append(("scaler", StandardScaler()))
        transformers.append(("target", encoder, te_columns or TARGET_ENCODE_COLUMNS))
    if digit_keys:
        encoder = build_target_encoder(random_state, smooth=DIGIT_TE_SMOOTH)
        encoder.steps.append(("scaler", StandardScaler()))
        transformers.append(("digits", encoder, digit_key_columns()))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier = build_classifier(model_type, 1.0, random_state=random_state)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def fit_pipeline(
    pipeline: Pipeline,
    model_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    early_stopping_rounds: int,
) -> None:
    if early_stopping_rounds <= 0:
        pipeline.fit(X_train, y_train)
        return

    preprocessor = pipeline.named_steps["preprocessor"]
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_valid_processed = preprocessor.transform(X_valid)
    fit_classifier(
        pipeline.named_steps["classifier"],
        model_type,
        X_train_processed,
        y_train,
        X_valid_processed,
        y_valid,
        early_stopping_rounds,
    )


def fit_classifier(
    classifier,
    model_type: str,
    X_train_processed,
    y_train: pd.Series,
    X_valid_processed,
    y_valid: pd.Series,
    early_stopping_rounds: int,
) -> None:
    if model_type == "lightgbm":
        classifier.fit(
            X_train_processed,
            y_train,
            eval_X=X_valid_processed,
            eval_y=y_valid,
            eval_metric="auc",
            callbacks=[
                early_stopping(
                    stopping_rounds=early_stopping_rounds,
                    first_metric_only=True,
                    verbose=False,
                )
            ],
        )
    elif model_type == "xgboost":
        classifier.set_params(early_stopping_rounds=early_stopping_rounds)
        classifier.fit(
            X_train_processed,
            y_train,
            eval_set=[(X_valid_processed, y_valid)],
            verbose=False,
        )
    elif model_type == "catboost":
        classifier.fit(
            X_train_processed,
            y_train,
            eval_set=(X_valid_processed, y_valid),
            early_stopping_rounds=early_stopping_rounds,
            use_best_model=True,
        )
    elif model_type == "glmboost":
        classifier.fit(
            X_train_processed,
            y_train,
            eval_X=X_valid_processed,
            eval_y=y_valid,
            early_stopping_rounds=early_stopping_rounds,
        )
    elif model_type == "logreg":
        # Không có early stopping; tập valid chỉ dùng để chấm điểm.
        classifier.fit(X_train_processed, y_train)
    else:
        raise ValueError(f"Mô hình không được hỗ trợ: {model_type}")


def best_iteration(classifier, model_type: str) -> int | None:
    """Số cây tốt nhất (đếm từ 1) sau early stopping; None với model không phải cây."""
    if model_type not in N_TREES_KEY:
        return None
    if model_type == "glmboost":
        return int(classifier.best_iteration_)
    if model_type == "lightgbm":
        return int(classifier.best_iteration_)
    if model_type == "xgboost":
        return int(classifier.best_iteration) + 1
    return int(classifier.get_best_iteration()) + 1


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="xgboost",
        help="Framework mô hình: xgboost (mặc định), lightgbm hoặc catboost",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Thiết bị train: cpu (mặc định) hoặc gpu (CUDA, chỉ xgboost/catboost)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Ghi đè n_estimators mặc định trong config.py",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Ghi đè learning_rate mặc định trong config.py",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=200,
        help="Số vòng không cải thiện để dừng sớm (<= 0 để tắt); mặc định 200",
    )
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    parser.add_argument(
        "--count-encoding",
        action="store_true",
        help="Thêm cột count_<col>: tần suất giá trị trên train + test gộp",
    )
    parser.add_argument(
        "--target-encoding",
        action="store_true",
        help="Thêm cột te_<col>: target encoding tính trong từng fold (cross-fit)",
    )
    parser.add_argument(
        "--te-extended",
        action="store_true",
        help="Cùng với --target-encoding: thêm TE cho risk_flags và các cặp feature mạnh",
    )
    parser.add_argument(
        "--digit-keys",
        action="store_true",
        help="Thêm target encoding (m-estimate) cho các khoá chữ số của cột số (xem add_digit_keys)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Số seed (mỗi seed đổi cả cách chia fold lẫn seed model); OOF/test lấy trung bình",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=RANDOM_STATE,
        help="Seed đầu tiên (các seed là seed-start, seed-start+1, ...); dùng để chạy thêm seed",
    )
    parser.add_argument(
        "--full-refit",
        action="store_true",
        help=(
            "Sau CV, train lại mỗi seed trên toàn bộ train với số cây = trung bình "
            "best_iteration x 1.15 và dùng các model này để dự đoán test"
        ),
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="File JSON từ src.tune (dùng khóa best_params) để ghi đè tham số model trong config.py",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=MODEL_FILE,
        help="Tệp mô hình đầu ra; mặc định là models/fraud_models.pkl",
    )
    parser.add_argument(
        "--submission-output",
        type=Path,
        default=SUBMISSION_FILE,
        help="Tệp submission đầu ra; mặc định là outputs/submission.csv",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Tệp metrics JSON tùy chọn",
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=None,
        help="Tệp OOF predictions CSV tùy chọn để dùng cho ensemble",
    )
    args = parser.parse_args()

    if not 0 < args.sample_fraction <= 1:
        parser.error("--sample-fraction phải nằm trong khoảng (0, 1]")
    if args.folds < 2:
        parser.error("--folds phải lớn hơn hoặc bằng 2")
    if args.te_extended and not args.target_encoding:
        parser.error("--te-extended cần --target-encoding")
    if args.seeds < 1:
        parser.error("--seeds phải lớn hơn hoặc bằng 1")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate phải lớn hơn 0")
    if args.model not in N_TREES_KEY and args.n_estimators is not None:
        parser.error(f"--n-estimators không áp dụng cho {args.model}")
    if (
        args.full_refit
        and args.model in N_TREES_KEY
        and args.early_stopping_rounds <= 0
        and args.n_estimators is None
    ):
        parser.error("--full-refit cần early stopping (hoặc --n-estimators) để biết số cây")

    if args.device == "gpu" and args.model not in GPU_MODELS:
        print(
            f"Cảnh báo: {args.model} bản cài từ pip không hỗ trợ GPU, chuyển sang train bằng CPU."
        )
        args.device = "cpu"

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    if args.sample_fraction < 1.0:
        train_df = train_df.sample(
            frac=args.sample_fraction,
            random_state=RANDOM_STATE,
        ).reset_index(drop=True)

    train_df = create_features(train_df)
    test_df = create_features(test_df)

    if args.digit_keys:
        train_df = add_digit_keys(train_df)
        test_df = add_digit_keys(test_df)

    count_maps = None
    count_columns: list[str] = []
    if args.count_encoding:
        count_maps = fit_count_maps([train_df, test_df], COUNT_COLUMNS)
        train_df = add_count_features(train_df, count_maps)
        test_df = add_count_features(test_df, count_maps)
        count_columns = [f"count_{column}" for column in count_maps]

    y = train_df[TARGET_COLUMN].astype(int)
    X = train_df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    X_test = test_df.drop(columns=[ID_COLUMN])

    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())
    scale_pos_weight = negative_count / max(positive_count, 1)

    pipeline_kwargs = dict(
        model_type=args.model,
        device=args.device,
        target_encoding=args.target_encoding,
        extra_numeric=count_columns,
        te_extended=args.te_extended,
        digit_keys=args.digit_keys,
    )
    override_params = {}
    if args.params is not None:
        tuned = json.loads(args.params.read_text(encoding="utf-8"))
        if tuned.get("model_type", args.model) != args.model:
            parser.error(f"{args.params} là tham số của {tuned['model_type']}, không phải {args.model}")
        # Bỏ seed để --seeds vẫn đổi được random_state của từng model.
        for key, value in tuned.get("best_params", tuned).items():
            if key not in ("random_state", "random_seed"):
                override_params[f"classifier__{key}"] = value
    if args.n_estimators is not None:
        override_params[f"classifier__{N_TREES_KEY[args.model]}"] = args.n_estimators
    if args.learning_rate is not None:
        override_params["classifier__learning_rate"] = args.learning_rate

    seeds = [args.seed_start + offset for offset in range(args.seeds)]
    print(
        f"[{args.model}] {len(X)} dòng, {args.folds} fold x {len(seeds)} seed, "
        f"count_encoding={args.count_encoding}, target_encoding={args.target_encoding}, "
        f"te_extended={args.te_extended}, digit_keys={args.digit_keys}, "
        f"full_refit={args.full_refit}",
        flush=True,
    )

    oof_sum = np.zeros(len(train_df), dtype=float)
    fold_scores: list[float] = []
    seed_scores: list[float] = []
    fold_models: list[Pipeline] = []
    best_iterations: dict[int, list[int]] = {}
    start = time.time()

    for seed in seeds:
        oof_seed = np.zeros(len(train_df), dtype=float)
        best_iterations[seed] = []
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)

        for fold, (train_index, valid_index) in enumerate(skf.split(X, y), start=1):
            X_train, X_valid = X.iloc[train_index], X.iloc[valid_index]
            y_train, y_valid = y.iloc[train_index], y.iloc[valid_index]

            pipeline = build_pipeline(scale_pos_weight, random_state=seed, **pipeline_kwargs)
            pipeline.set_params(**override_params)
            fit_pipeline(
                pipeline=pipeline,
                model_type=args.model,
                X_train=X_train,
                y_train=y_train,
                X_valid=X_valid,
                y_valid=y_valid,
                early_stopping_rounds=args.early_stopping_rounds,
            )
            valid_prediction = pipeline.predict_proba(X_valid)[:, 1]
            oof_seed[valid_index] = valid_prediction

            trees = None
            if args.early_stopping_rounds > 0:
                trees = best_iteration(pipeline.named_steps["classifier"], args.model)
                if trees is not None:
                    best_iterations[seed].append(trees)

            fold_auc = roc_auc_score(y_valid, valid_prediction)
            fold_scores.append(fold_auc)
            fold_models.append(pipeline)
            print(
                f"Seed {seed} fold {fold}/{args.folds} ROC AUC: {fold_auc:.6f} "
                + (f"trees={trees} " if trees is not None else "")
                + f"({time.time() - start:.0f}s)",
                flush=True,
            )

        seed_auc = roc_auc_score(y, oof_seed)
        seed_scores.append(seed_auc)
        oof_sum += oof_seed
        print(f"Seed {seed} OOF ROC AUC: {seed_auc:.6f}", flush=True)

    oof_predictions = oof_sum / len(seeds)
    oof_auc = roc_auc_score(y, oof_predictions)
    print(f"[{args.model}] OOF ROC AUC (trung bình {len(seeds)} seed): {oof_auc:.6f}")

    refit_trees: dict[int, int] = {}
    if args.full_refit:
        models = []
        for seed in seeds:
            pipeline = build_pipeline(scale_pos_weight, random_state=seed, **pipeline_kwargs)
            pipeline.set_params(**override_params)
            n_trees = None
            if args.model in N_TREES_KEY:
                if best_iterations[seed]:
                    n_trees = int(np.mean(best_iterations[seed]) * 1.15) + 1
                else:
                    n_trees = args.n_estimators
                refit_trees[seed] = n_trees
                pipeline.set_params(**{f"classifier__{N_TREES_KEY[args.model]}": n_trees})
            pipeline.fit(X, y)
            models.append(pipeline)
            print(
                f"Full refit seed {seed}: "
                + (f"{n_trees} cây " if n_trees is not None else "")
                + f"({time.time() - start:.0f}s)",
                flush=True,
            )
    else:
        models = fold_models

    test_predictions = np.mean(
        [model.predict_proba(X_test)[:, 1] for model in models],
        axis=0,
    )

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.submission_output.parent.mkdir(parents=True, exist_ok=True)

    if args.model == "xgboost" and args.device == "gpu":
        for model in models:
            model.named_steps["classifier"].set_params(device="cpu")

    artifact = {
        "models": models,
        "model_type": args.model,
        "device": args.device,
        "feature_columns": list(X.columns),
        "target_column": TARGET_COLUMN,
        "oof_auc": oof_auc,
        "oof_predictions": oof_predictions,
        "fold_scores": fold_scores,
        "seed_scores": seed_scores,
        "seeds": seeds,
        "random_state": RANDOM_STATE,
        "scale_pos_weight": scale_pos_weight,
        "count_maps": count_maps,
        "target_encoding": args.target_encoding,
        "te_extended": args.te_extended,
        "digit_keys": args.digit_keys,
        "full_refit": args.full_refit,
        "refit_trees": refit_trees,
    }
    joblib.dump(artifact, args.model_output)

    if args.oof_output is not None:
        args.oof_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                ID_COLUMN: train_df[ID_COLUMN],
                TARGET_COLUMN: y,
                "oof_prediction": oof_predictions,
            }
        ).to_csv(args.oof_output, index=False)

    submission = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN],
            TARGET_COLUMN: test_predictions,
        }
    )
    submission.to_csv(args.submission_output, index=False)

    metrics_file = args.metrics_output or (
        args.submission_output.parent
        / f"{args.submission_output.stem}_metrics.json"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(
        json.dumps(
            {
                "model_type": args.model,
                "oof_auc": oof_auc,
                "seed_scores": seed_scores,
                "fold_scores": fold_scores,
                "seeds": seeds,
                "folds": args.folds,
                "count_encoding": args.count_encoding,
                "target_encoding": args.target_encoding,
                "te_extended": args.te_extended,
                "digit_keys": args.digit_keys,
                "full_refit": args.full_refit,
                "params_file": str(args.params) if args.params else None,
                "refit_trees": refit_trees,
                "best_iterations": best_iterations,
                "n_samples": len(train_df),
                "elapsed_seconds": round(time.time() - start, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved models to {args.model_output}")
    print(f"Saved submission to {args.submission_output}")


if __name__ == "__main__":
    main()
