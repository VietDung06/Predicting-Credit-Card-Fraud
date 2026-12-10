"""Dự đoán xác suất gian lận từ artifact đã train.

Hỗ trợ 2 định dạng artifact:
- Ensemble (src.train_ensemble): ``models`` là dict {model_type: [fold models]} kèm
  ``model_weights``; dự đoán = tổng có trọng số của trung bình các fold.
- Đơn mô hình (src.train): ``models`` là list pipeline (fold/seed/full refit) kèm
  ``model_type``; dự đoán = trung bình các model. Có thể kèm ``digit_keys`` và
  ``count_maps`` để tái tạo feature giống lúc train.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd

from .config import ID_COLUMN, MODEL_FILE
from .features import add_count_features, add_digit_keys, create_features


def is_ensemble_artifact(artifact: dict) -> bool:
    return isinstance(artifact.get("models"), dict)


def _validate_ensemble(artifact: dict) -> None:
    if "model_weights" not in artifact:
        raise ValueError("Model artifact ensemble thiếu trường: {'model_weights'}")

    models = artifact["models"]
    weights = artifact["model_weights"]

    if set(weights) != set(models):
        raise ValueError("Model weights không khớp với các mô hình trong ensemble.")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Model weights không được âm.")
    if not abs(sum(weights.values()) - 1.0) < 1e-6:
        raise ValueError("Tổng model weights phải bằng 1.")
    if any(len(fold_models) == 0 for fold_models in models.values()):
        raise ValueError("Một hoặc nhiều nhóm mô hình không có model.")


def load_artifact(model_path: Union[str, Path] = MODEL_FILE) -> dict:
    artifact = joblib.load(model_path)

    if not isinstance(artifact, dict):
        raise ValueError("Tệp mô hình không đúng định dạng artifact")

    missing_keys = {"models", "feature_columns"} - artifact.keys()
    if missing_keys:
        raise ValueError(f"Model artifact thiếu các trường: {missing_keys}")

    if is_ensemble_artifact(artifact):
        _validate_ensemble(artifact)
    elif len(artifact["models"]) == 0:
        raise ValueError("Model artifact không có model nào.")

    return artifact


def _mean_proba(models, frame: pd.DataFrame) -> np.ndarray:
    return np.mean([model.predict_proba(frame)[:, 1] for model in models], axis=0)


def predict_fraud(
    data: Union[pd.DataFrame, dict],
    model_path: Union[str, Path] = MODEL_FILE,
) -> list[float]:
    frame = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    artifact = load_artifact(model_path)

    frame = create_features(frame)
    if artifact.get("digit_keys"):
        frame = add_digit_keys(frame)
    if artifact.get("count_maps"):
        frame = add_count_features(frame, artifact["count_maps"])

    feature_columns = artifact["feature_columns"]
    missing_features = [column for column in feature_columns if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Thiếu các cột đầu vào: {missing_features}")
    frame = frame.reindex(columns=feature_columns)

    if is_ensemble_artifact(artifact):
        weights = artifact["model_weights"]
        prediction = sum(
            weights[model_type] * _mean_proba(fold_models, frame)
            for model_type, fold_models in artifact["models"].items()
        )
    else:
        prediction = _mean_proba(artifact["models"], frame)

    return np.asarray(prediction, dtype=float).tolist()


def predict_csv(
    input_csv: Union[str, Path],
    output_csv: Union[str, Path],
    model_path: Union[str, Path] = MODEL_FILE,
) -> pd.DataFrame:
    data = pd.read_csv(input_csv)
    probabilities = predict_fraud(data, model_path)
    ids = data[ID_COLUMN] if ID_COLUMN in data.columns else range(len(data))
    result = pd.DataFrame({ID_COLUMN: ids, "is_fraud": probabilities})
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
