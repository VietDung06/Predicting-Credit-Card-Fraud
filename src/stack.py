"""Stacking / hill climbing trên OOF của nhiều model.

Hai phương pháp (chọn bằng --method, mặc định chạy cả hai):
- logreg: model cấp 2 là Logistic Regression học trên logit của OOF từng model.
- hill:   hill climbing (thêm dần model vào blend theo rank, cho phép trọng số âm).

Điểm "CV AUC" được tính trung thực: chia OOF thành K fold, học stacker/trọng số
trên K-1 fold và chấm trên fold còn lại. Không so trực tiếp với điểm in-sample
của src.blend (grid search trọng số trên toàn bộ OOF).

Dự đoán test của model full refit có thang xác suất hơi khác OOF, nên trước khi
đưa vào stacker, dự đoán test của từng model được ánh xạ quantile về phân phối OOF
của chính model đó (--no-quantile-match để tắt).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ID_COLUMN, RANDOM_STATE, TARGET_COLUMN

EPS = 1e-6


def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    # Rank bằng argsort (không gộp giá trị bằng nhau): nhanh hơn rankdata ~3 lần,
    # sai khác không đáng kể với điểm liên tục. Hill climbing gọi hàm này hàng nghìn lần.
    ranks = np.empty(len(score))
    ranks[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def to_rank(values: np.ndarray) -> np.ndarray:
    return (rankdata(values) - 0.5) / len(values)


def quantile_match(test: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Giữ thứ tự của test nhưng đổi giá trị sang phân phối của reference (OOF)."""
    sorted_ref = np.sort(reference)
    grid = (np.arange(len(sorted_ref)) + 0.5) / len(sorted_ref)
    return np.interp(to_rank(test), grid, sorted_ref)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ---------- Logistic Regression stacker ----------

def make_stacker(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


# ---------- Hill climbing ----------

def hill_climb(
    y: np.ndarray,
    ranks: np.ndarray,
    weight_grid: np.ndarray,
    max_steps: int,
    tol: float,
    verbose: bool = False,
    names: list[str] | None = None,
) -> np.ndarray:
    """Trả về vector trọng số (tổng = 1, có thể âm) trên các cột của ranks."""
    n_models = ranks.shape[1]
    scores = [fast_auc(y, ranks[:, j]) for j in range(n_models)]
    best = int(np.argmax(scores))
    weights = np.zeros(n_models)
    weights[best] = 1.0
    current = ranks[:, best].copy()
    current_auc = scores[best]
    if verbose:
        print(f"  khởi đầu: {names[best]} AUC {current_auc:.6f}")

    for step in range(max_steps):
        best_gain, best_move = 0.0, None
        for j in range(n_models):
            for w in weight_grid:
                if w == 0:
                    continue
                candidate = (1 - w) * current + w * ranks[:, j]
                auc = fast_auc(y, candidate)
                if auc - current_auc > best_gain:
                    best_gain, best_move = auc - current_auc, (j, w, candidate, auc)
        if best_move is None or best_gain < tol:
            break
        j, w, current, current_auc = best_move
        weights = (1 - w) * weights
        weights[j] += w
        if verbose:
            print(f"  bước {step + 1}: {names[j]} w={w:+.2f} -> AUC {current_auc:.6f}")
    return weights


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--oof", type=Path, nargs="+", required=True)
    parser.add_argument("--sub", type=Path, nargs="+", required=True)
    parser.add_argument("--method", choices=("logreg", "hill", "both"), default="both")
    parser.add_argument("--output", type=Path, default=Path("outputs/submission_stack.csv"))
    parser.add_argument("--cv-folds", type=int, default=5, help="Số fold để chấm stacker (cấp 2)")
    parser.add_argument("--C", type=float, default=1.0, help="Regularization của LR stacker")
    parser.add_argument("--min-weight", type=float, default=-0.5)
    parser.add_argument("--max-weight", type=float, default=0.8)
    parser.add_argument("--weight-step", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--no-quantile-match", action="store_true")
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

    names = [p.stem.removeprefix("oof_") for p in args.oof]
    y = oofs[0][TARGET_COLUMN].astype(int).to_numpy()
    oof = np.column_stack([f["oof_prediction"].to_numpy() for f in oofs])
    test = np.column_stack([f[TARGET_COLUMN].to_numpy() for f in subs])
    if not args.no_quantile_match:
        test = np.column_stack(
            [quantile_match(test[:, j], oof[:, j]) for j in range(oof.shape[1])]
        )

    single = {name: fast_auc(y, oof[:, j]) for j, name in enumerate(names)}
    for name, auc in sorted(single.items(), key=lambda item: -item[1]):
        print(f"{name:<28} OOF AUC {auc:.6f}")

    splitter = StratifiedKFold(args.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    splits = list(splitter.split(oof, y))
    best_name = max(single, key=single.get)

    def mean_fold_auc(score: np.ndarray) -> float:
        # Chấm AUC từng fold cấp 2 rồi lấy trung bình (thang điểm có thể lệch giữa các fold).
        return float(np.mean([fast_auc(y[v], score[v]) for _, v in splits]))

    reference = mean_fold_auc(oof[:, names.index(best_name)])
    print(f"Model tốt nhất {best_name}: AUC trung bình {args.cv_folds} fold cấp 2 = {reference:.6f}")
    metrics: dict = {"models": names, "single_auc": single, "best_single_mean_fold": reference}
    results: dict[str, np.ndarray] = {}

    if args.method in ("logreg", "both"):
        start = time.time()
        X_oof, X_test = logit(oof), logit(test)
        level2 = np.zeros(len(y))
        for train_index, valid_index in splits:
            stacker = make_stacker(args.C).fit(X_oof[train_index], y[train_index])
            level2[valid_index] = stacker.predict_proba(X_oof[valid_index])[:, 1]
        cv_auc = mean_fold_auc(level2)
        stacker = make_stacker(args.C).fit(X_oof, y)
        coefs = dict(zip(names, stacker[-1].coef_[0].round(4).tolist()))
        print(f"\n[logreg stack] CV AUC {cv_auc:.6f} ({cv_auc - reference:+.6f} so với model tốt nhất)"
              f" ({time.time() - start:.0f}s)")
        print("  hệ số (trên logit đã chuẩn hoá):", coefs)
        results["logreg"] = stacker.predict_proba(X_test)[:, 1]
        metrics["logreg"] = {"cv_auc": cv_auc, "C": args.C, "coefficients": coefs}

    if args.method in ("hill", "both"):
        start = time.time()
        grid = np.round(np.arange(args.min_weight, args.max_weight + 1e-9, args.weight_step), 4)
        oof_ranks = np.column_stack([to_rank(oof[:, j]) for j in range(oof.shape[1])])
        test_ranks = np.column_stack([to_rank(test[:, j]) for j in range(test.shape[1])])
        level2 = np.zeros(len(y))
        for train_index, valid_index in splits:
            w = hill_climb(y[train_index], oof_ranks[train_index], grid, args.max_steps, args.tol)
            level2[valid_index] = oof_ranks[valid_index] @ w
        cv_auc = mean_fold_auc(level2)
        print(f"\n[hill climbing] CV AUC {cv_auc:.6f} "
              f"({cv_auc - reference:+.6f} so với model tốt nhất) ({time.time() - start:.0f}s)")
        print("  fit trên toàn bộ OOF:")
        weights = hill_climb(y, oof_ranks, grid, args.max_steps, args.tol, verbose=True, names=names)
        in_sample = fast_auc(y, oof_ranks @ weights)
        weight_map = {n: round(float(w), 4) for n, w in zip(names, weights) if abs(w) > 1e-9}
        print(f"  trọng số: {weight_map} (in-sample AUC {in_sample:.6f})")
        results["hill"] = test_ranks @ weights
        metrics["hill"] = {
            "cv_auc": cv_auc,
            "in_sample_auc": in_sample,
            "weights": weight_map,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ids = subs[0][ID_COLUMN]
    for method, prediction in results.items():
        path = args.output if len(results) == 1 else args.output.with_name(
            f"{args.output.stem}_{method}{args.output.suffix}"
        )
        pd.DataFrame({ID_COLUMN: ids, TARGET_COLUMN: prediction}).to_csv(path, index=False)
        print(f"Saved {method} submission to {path}")
    metrics_path = args.output.with_name(f"{args.output.stem}_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
