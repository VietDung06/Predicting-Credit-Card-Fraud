from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("outputs")
MODELS = Path("models")
TUNE_XGB = OUT / "tune_xgboost_te.json"
TUNE_LGBM = OUT / "tune_lightgbm_te.json"
FINAL_SUBMISSION = OUT / "submission_stack_dk5_final.csv"


def build_steps(device: str) -> list[tuple[str, list[str], list[Path]]]:
    """Mỗi bước: (tên, tham số cho python -m, các file đầu ra dùng để biết bước đã xong)."""
    steps: list[tuple[str, list[str], list[Path]]] = [
        (
            "Tune XGBoost",
            ["src.tune", "--model", "xgboost", "--device", device, "--target-encoding",
             "--trials", "30", "--eval-folds", "2", "--output", str(TUNE_XGB)],
            [TUNE_XGB],
        ),
        (
            "Tune LightGBM",
            ["src.tune", "--model", "lightgbm", "--target-encoding",
             "--trials", "30", "--eval-folds", "2", "--output", str(TUNE_LGBM)],
            [TUNE_LGBM],
        ),
    ]

    # (tên file, model, tham số riêng)
    level1 = [
        ("xgb_dk_s3", "xgboost", ["--device", device, "--params", str(TUNE_XGB), "--full-refit"]),
        ("lgbm_dk_s3", "lightgbm", ["--params", str(TUNE_LGBM), "--full-refit"]),
        ("cb_dk_s3", "catboost", ["--device", device, "--full-refit"]),
        ("logreg_dk_s3", "logreg", ["--full-refit"]),
        ("glmboost_dk_s3", "glmboost", []),
    ]
    for name, model, extra in level1:
        oof = OUT / f"oof_{name}.csv"
        sub = OUT / f"submission_{name}.csv"
        steps.append((
            f"Train {model}",
            ["src.train", "--model", model, "--target-encoding", "--digit-keys", "--seeds", "3",
             *extra,
             "--model-output", str(MODELS / f"{name}_models.pkl"),
             "--submission-output", str(sub),
             "--oof-output", str(oof),
             "--metrics-output", str(OUT / f"submission_{name}_metrics.json")],
            [oof, sub],
        ))

    names = [name for name, _, _ in level1]
    steps.append((
        "LR stack 5 model",
        ["src.stack", "--method", "logreg",
         "--oof", *[str(OUT / f"oof_{n}.csv") for n in names],
         "--sub", *[str(OUT / f"submission_{n}.csv") for n in names],
         "--output", str(FINAL_SUBMISSION)],
        [FINAL_SUBMISSION],
    ))
    return steps


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser =argparse.ArgumentParser(description="Chạy toàn bộ pipeline: tune -> train 5 model -> LR stack")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu",
                        help="Thiết bị cho XGBoost/CatBoost (LightGBM, LR, GLM-boost luôn chạy CPU)")
    parser.add_argument("--force", action="store_true", help="Chạy lại cả các bước đã có file đầu ra")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh, không chạy")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    steps = build_steps(args.device)
    start = time.time()

    for i, (title, module_args, outputs) in enumerate(steps, 1):
        cmd = [sys.executable, "-m", *module_args]
        header = f"[{i}/{len(steps)}] {title}"
        if not args.force and all(p.exists() for p in outputs):
            print(f"{header}: bỏ qua (đã có {', '.join(map(str, outputs))})")
            continue
        print(f"{header}\n  {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        result = subprocess.run(cmd)
        if result.returncode != 0:
            sys.exit(f"{header} lỗi (exit code {result.returncode}); dừng pipeline.")
        print(f"{header}: xong sau {(time.time() - t0) / 60:.1f} phút", flush=True)

    if not args.dry_run:
        print(f"\nHoàn tất sau {(time.time() - start) / 60:.1f} phút. Submission cuối: {FINAL_SUBMISSION}")


if __name__ == "__main__":
    main()
