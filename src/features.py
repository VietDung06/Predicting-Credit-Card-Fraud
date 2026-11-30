from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    BOOLEAN_COLUMNS,
    CATEGORICAL_COLUMNS,
    EXTRA_PAIR_FEATURES,
    PAIR_FEATURES,
    RISK_FLAG_COLUMNS,
)


def prefix_te_names(transformer, input_features):
    # Đặt ở module này (không phải train.py) để pickle được khi chạy `python -m src.train`.
    return [f"te_{name}" for name in input_features]


def fit_count_maps(frames: list[pd.DataFrame], columns: list[str]) -> dict[str, pd.Series]:
    """Đếm số lần xuất hiện của mỗi giá trị trên các frame gộp lại (thường là train + test)."""
    maps = {}
    for column in columns:
        values = pd.concat([frame[column] for frame in frames if column in frame.columns])
        maps[column] = values.value_counts()
    return maps


def add_count_features(df: pd.DataFrame, count_maps: dict[str, pd.Series]) -> pd.DataFrame:
    result = df.copy()
    for column, counts in count_maps.items():
        if column in result.columns:
            result[f"count_{column}"] = (
                result[column].map(counts).fillna(0).astype("float32")
            )
    return result


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    for column in BOOLEAN_COLUMNS:
        if column in result.columns:
            result[column] = (
                result[column]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
                .fillna(0)
                .astype("int8")
            )

    for column in CATEGORICAL_COLUMNS:
        if column in result.columns:
            result[column] = result[column].fillna("Unknown").astype(str)

    for left, right in PAIR_FEATURES:
        if {left, right}.issubset(result.columns):
            result[f"{left}__{right}"] = result[left] + "|" + result[right]

    numeric_aliases = [
        "amount_usd",
        "account_balance_usd",
        "hours_since_last_txn",
        "txn_count_last_24h",
    ]
    for column in numeric_aliases:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    if "amount_usd" in result.columns:
        result["log_amount"] = np.log1p(result["amount_usd"].clip(lower=0))
    if {"amount_usd", "account_balance_usd"}.issubset(result.columns):
        result["amount_to_balance_ratio"] = (
            result["amount_usd"] / result["account_balance_usd"].clip(lower=1.0)
        )
    if "txn_count_last_24h" in result.columns and "hours_since_last_txn" in result.columns:
        result["txn_density"] = result["txn_count_last_24h"] / (
            result["hours_since_last_txn"].clip(lower=0) + 1.0
        )

    if "time_of_day_hour" in result.columns:
        result["night_transaction"] = (
            (result["time_of_day_hour"] >= 22) | (result["time_of_day_hour"] <= 5)
        ).astype("int8")

    # Feature tổ hợp cho --te-extended (chỉ được dùng khi bật cờ đó).
    present_flags = [column for column in BOOLEAN_COLUMNS if column in result.columns]
    if present_flags:
        result["risk_flag_count"] = result[present_flags].sum(axis=1).astype("int8")
    if set(RISK_FLAG_COLUMNS).issubset(result.columns):
        risk_flags = result[RISK_FLAG_COLUMNS[0]].astype(str)
        for column in RISK_FLAG_COLUMNS[1:]:
            risk_flags = risk_flags + "_" + result[column].astype(str)
        result["risk_flags"] = risk_flags
    for left, right in EXTRA_PAIR_FEATURES:
        if {left, right}.issubset(result.columns):
            result[f"{left}__{right}"] = (
                result[left].astype(str) + "|" + result[right].astype(str)
            )

    return result
