from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from .config import ID_COLUMN, TARGET_COLUMN


def to_rank(values: np.ndarray) -> np.ndarray:
    return rankdata(values) / len(values)


def weight_grid(n_models: int, step: float):
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 6)
    for combo in itertools.product(ticks, repeat=n_models - 1):
        last = round(1 - sum(combo), 6)
        if last >= 0:
            yield np.array([*combo, last])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, nargs="+", required=True)
    parser.add_argument("--sub", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/submission_blend.csv"))
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args()
    if len(args.oof) != len(args.sub) or len(args.oof) < 2:
        parser.error("Cần >= 2 model và số file --oof phải bằng số file --sub")

    oofs = [pd.read_csv(p).sort_values(ID_COLUMN).reset_index(drop=True) for p in args.oof]
    subs = [pd.read_csv(p).sort_values(ID_COLUMN).reset_index(drop=True) for p in args.sub]
    for frame in oofs[1:]:
        if not frame[ID_COLUMN].equals(oofs[0][ID_COLUMN]):
            raise ValueError("Các file OOF không cùng tập id")
    for frame in subs[1:]:
        if not frame[ID_COLUMN].equals(subs[0][ID_COLUMN]):
            raise ValueError("Các file submission không cùng tập id")

    y = oofs[0][TARGET_COLUMN].astype(int).to_numpy()
    names = [p.stem for p in args.oof]
    for name, frame in zip(names, oofs):
        print(f"{name}: OOF AUC {roc_auc_score(y, frame['oof_prediction']):.6f}")

    oof_ranks = np.column_stack([to_rank(f["oof_prediction"].to_numpy()) for f in oofs])
    test_ranks = np.column_stack([to_rank(f[TARGET_COLUMN].to_numpy()) for f in subs])

    best_auc, best_weights = -1.0, None
    for weights in weight_grid(len(oofs), args.step):
        auc = roc_auc_score(y, oof_ranks @ weights)
        if auc > best_auc:
            best_auc, best_weights = auc, weights
    weight_text = ", ".join(f"{n}={w:.2f}" for n, w in zip(names, best_weights))
    print(f"Blend tốt nhất: OOF AUC {best_auc:.6f} với trọng số {weight_text}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {ID_COLUMN: subs[0][ID_COLUMN], TARGET_COLUMN: test_ranks @ best_weights}
    ).to_csv(args.output, index=False)
    args.output.with_name(f"{args.output.stem}_metrics.json").write_text(
        json.dumps(
            {"oof_auc": best_auc, "weights": dict(zip(names, best_weights.tolist()))},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved blend submission to {args.output}")


if __name__ == "__main__":
    main()
