# Credit Card Fraud - Machine Learning Project

Project Python cho cuộc thi Kaggle **Playground Series - Season 6, Episode 11: Predicting Credit Card Fraud**.

## Cấu trúc

```text
data/          train.csv, test.csv
models/        fraud_models.pkl
outputs/       submission.csv, biểu đồ EDA và training_metrics.json
src/
  config.py    đường dẫn, cột dữ liệu và tham số mô hình
  features.py  feature engineering dùng chung cho train và demo
  eda.py       tạo biểu đồ phân tích
  train.py     training 5-fold và xuất submission
  train_ensemble.py  train cùng lúc XGBoost + CatBoost + LightGBM (từ nhánh main)
  tune.py      tune siêu tham số bằng Optuna
  blend.py     blend OOF/submission của nhiều model
  predict.py   load artifact (đơn mô hình hoặc ensemble) và dự đoán 1 dòng/batch
app_demo.py    ứng dụng Streamlit offline
```

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Đặt `train.csv` và `test.csv` trong thư mục `data/` (project đã tổ chức sẵn).

## Huấn luyện

```powershell
python -m src.train
```

Chạy nhanh thử nghiệm nhỏ:

```powershell
python -m src.train --folds 3 --n-estimators 50 --sample-fraction 0.1
```

Để thử 10% dữ liệu mà không ghi đè mô hình và submission chính:

```powershell
python -m src.train --folds 5 --n-estimators 100 --sample-fraction 0.1 --model-output models/fraud_models_demo10.pkl --submission-output outputs/submission_demo10.csv --metrics-output outputs/training_metrics_demo10.json
```

Dùng LightGBM thay cho XGBoost (mặc định) bằng `--model lightgbm`:

```powershell
python -m src.train --model lightgbm --model-output models/lgbm_tuned_models.pkl --submission-output outputs/submission_lgbm_tuned.csv --oof-output outputs/oof_lgbm_tuned.csv
```

Tham số LightGBM trong `config.py` đã được tune (OOF AUC 0.9471). Không cần truyền `--n-estimators`: số cây do early stopping theo AUC quyết định (~600–950 cây/fold).

## Feature encoding và multi-seed

```powershell
python -m src.train --model xgboost --count-encoding --target-encoding --seeds 3 --model-output models/xgb_fe_models.pkl --submission-output outputs/submission_xgb_fe.csv --oof-output outputs/oof_xgb_fe.csv
```

- `--count-encoding`: thêm `count_<col>` = số lần giá trị xuất hiện trên train + test gộp, cho các cột số nhiều giá trị, cột phân loại và cặp cột (`COUNT_COLUMNS` trong `config.py`).
- `--target-encoding`: thêm `te_<col>` bằng `sklearn.preprocessing.TargetEncoder` nằm trong pipeline, nên chỉ fit trên phần train của mỗi fold và tự cross-fit nội bộ (không leak nhãn). Cột dùng: `TARGET_ENCODE_COLUMNS`.
- Cặp cột phân loại (`channel__device_type`, `auth_method__channel`, `merchant_category__card_type`) luôn được tạo trong `create_features`, nhưng chỉ dùng khi bật một trong hai encoding trên.
- `--seeds N`: lặp CV với N seed (mỗi seed đổi cả cách chia fold lẫn seed model), OOF và test lấy trung bình.
- `--full-refit`: sau CV, train lại mỗi seed trên toàn bộ train với số cây = trung bình best_iteration x 1.15 và dùng model đó dự đoán test. OOF AUC không đo được phần này; chỉ kiểm chứng được qua leaderboard.
- Có thể dùng thêm `--folds 10` để mỗi model thấy 90% dữ liệu.
- `--te-extended` (cùng `--target-encoding`): thêm TE cho `risk_flags` (ghép 6 cờ boolean + cvv_retry_count + prior_disputes), `risk_flag_count` và các cặp `cvv_retry_count__auth_method`, `merchant_risk_score__merchant_category`, `velocity_score__channel`. **Không giúp**: seed 42, XGBoost GPU 0.94842 -> 0.94843, LightGBM tuned 0.94858 -> 0.94818 (bản rút gọn chỉ risk_flags + cvv×auth: 0.94828). Giữ lại để tham khảo, không dùng trong pipeline tốt nhất.

Kết quả XGBoost (OOF AUC, 5 fold): mốc 0.94741; chỉ count 0.94728; chỉ target encoding 0.94851; cả hai 0.94853; target encoding + 3 seed 0.94906. Count encoding không giúp nên lệnh khuyến nghị chỉ dùng `--target-encoding --seeds 3 --full-refit`.

Pipeline tốt nhất hiện tại (OOF AUC 0.94930, so với blend cũ 0.94758):

```powershell
python -m src.train --model xgboost --target-encoding --seeds 3 --full-refit --model-output models/xgb_te_s3_models.pkl --submission-output outputs/submission_xgb_te_s3.csv --oof-output outputs/oof_xgb_te_s3.csv
python -m src.tune --model lightgbm --target-encoding --trials 30 --eval-folds 2 --output outputs/tune_lightgbm_te.json
python -m src.train --model lightgbm --target-encoding --params outputs/tune_lightgbm_te.json --seeds 3 --full-refit --model-output models/lgbm_te_tuned_s3_models.pkl --submission-output outputs/submission_lgbm_te_tuned_s3.csv --oof-output outputs/oof_lgbm_te_tuned_s3.csv
python -m src.train --model catboost --device gpu --target-encoding --seeds 3 --full-refit --model-output models/cb_te_s3_models.pkl --submission-output outputs/submission_cb_te_s3.csv --oof-output outputs/oof_cb_te_s3.csv
python -m src.blend --oof outputs/oof_xgb_te_s3.csv outputs/oof_lgbm_te_tuned_s3.csv outputs/oof_cb_te_s3.csv --sub outputs/submission_xgb_te_s3.csv outputs/submission_lgbm_te_tuned_s3.csv outputs/submission_cb_te_s3.csv --output outputs/submission_blend_te3.csv
```

OOF AUC: XGBoost 0.94906, LightGBM tuned 0.94922, CatBoost 0.94861, blend 0.15/0.65/0.20 -> 0.94930. `--params` nạp `best_params` từ file tune (bỏ qua random_state để `--seeds` vẫn có tác dụng).

## Logistic Regression

```powershell
python -m src.train --model logreg --target-encoding --seeds 3 --full-refit --model-output models/logreg_te_s3_models.pkl --submission-output outputs/submission_logreg_te_s3.csv --oof-output outputs/oof_logreg_te_s3.csv
```

One-hot cả cột phân loại, cặp cột và cột số (giá trị < `LOGREG_MIN_FREQUENCY` lần gộp vào nhóm infrequent), cột số chuẩn hoá bằng QuantileTransformer, thêm target encoding đã chuẩn hoá. `C=0.05` (thử 0.01/0.05/0.2/1.0 trên fold 1). OOF AUC 0.94744 — yếu hơn GBDT nhưng tương quan rank với chúng chỉ ~0.97 nên hữu ích khi blend.

## Stacking / hill climbing

```powershell
python -m src.stack --oof outputs/oof_a.csv outputs/oof_b.csv ... --sub outputs/submission_a.csv outputs/submission_b.csv ... --output outputs/submission_stack.csv
```

- `--method logreg`: Logistic Regression cấp 2 trên logit của OOF. `--method hill`: hill climbing theo rank, cho phép trọng số âm. Mặc định chạy cả hai, ghi `<output>_logreg.csv` và `<output>_hill.csv`.
- CV AUC được chấm trung thực (học trên 4/5 OOF, chấm trên 1/5), so với model đơn tốt nhất trên cùng các fold.
- Dự đoán test được ánh xạ quantile về phân phối OOF của từng model trước khi stack, để bù lệch thang giữa model full refit và OOF.
- Hill climbing chậm (khoảng 2–3 phút mỗi model đầu vào); LR stacker chỉ vài giây.

Kết quả với 9 model (4 model target encoding + LR + các bản cũ): LR stack CV 0.94933, hill climbing CV 0.94934 (in-sample 0.94938), model đơn tốt nhất 0.94923.

Tune lại trên bộ feature có target encoding (GPU):
- XGBoost: `python -m src.tune --model xgboost --device gpu --target-encoding --trials 30 --eval-folds 2 --output outputs/tune_xgboost_te.json` -> 0.94855 -> 0.94891 (2 fold). Train lại 3 seed với `--params outputs/tune_xgboost_te.json --device gpu`: OOF 0.94917 (trước 0.94906).
- CatBoost: 15 trial không tìm được bộ tốt hơn config hiện tại, giữ nguyên.
- Thêm `xgb_te_tuned_s3` vào stack 10 model: LR stack CV 0.94934 (gần như không đổi so với 9 model).

## Digit keys và GLM-boost (pipeline tốt nhất hiện tại, CV stack 0.95104)

`--digit-keys` (cùng `--target-encoding`): tách mỗi cột số thành các khoá theo chữ số (phần nguyên, phần thập phân, hàng chục/trăm, độ phân giải 0.1, chữ số cuối, 1–2 chữ số đầu kèm độ dài) và target-encode trong fold với m-estimate `DIGIT_TE_SMOOTH = 20`. 50 khoá cho 8 cột (`DIGIT_KEY_DECIMALS`). Khai thác "dấu vân tay" của bộ sinh dữ liệu synthetic, **không có ý nghĩa với giao dịch thật**, nên chỉ dùng cho Kaggle.

`--model glmboost` (`src/glmboost.py`): Logistic Regression (C=0.01) cross-fit 5 phần trong fold cho ra logit nền, LightGBM 4 lá (lr 0.03, colsample 0.5, min_child_samples 100) học phần dư qua `init_score`. Tham số: `GLMBOOST_PARAMS`.

```powershell
python -m src.train --model xgboost --device gpu --target-encoding --digit-keys --params outputs/tune_xgboost_te.json --seeds 3 --full-refit --model-output models/xgb_dk_s3_models.pkl --submission-output outputs/submission_xgb_dk_s3.csv --oof-output outputs/oof_xgb_dk_s3.csv
python -m src.train --model lightgbm --target-encoding --digit-keys --params outputs/tune_lightgbm_te.json --seeds 3 --full-refit --model-output models/lgbm_dk_s3_models.pkl --submission-output outputs/submission_lgbm_dk_s3.csv --oof-output outputs/oof_lgbm_dk_s3.csv
python -m src.train --model catboost --device gpu --target-encoding --digit-keys --seeds 3 --full-refit --model-output models/cb_dk_s3_models.pkl --submission-output outputs/submission_cb_dk_s3.csv --oof-output outputs/oof_cb_dk_s3.csv
python -m src.train --model logreg --target-encoding --digit-keys --seeds 3 --full-refit --model-output models/logreg_dk_s3_models.pkl --submission-output outputs/submission_logreg_dk_s3.csv --oof-output outputs/oof_logreg_dk_s3.csv
python -m src.train --model glmboost --target-encoding --digit-keys --seeds 3 --model-output models/glmboost_dk_s3_models.pkl --submission-output outputs/submission_glmboost_dk_s3.csv --oof-output outputs/oof_glmboost_dk_s3.csv
python -m src.stack --method logreg --oof outputs/oof_xgb_dk_s3.csv outputs/oof_lgbm_dk_s3.csv outputs/oof_cb_dk_s3.csv outputs/oof_logreg_dk_s3.csv outputs/oof_glmboost_dk_s3.csv --sub outputs/submission_xgb_dk_s3.csv outputs/submission_lgbm_dk_s3.csv outputs/submission_cb_dk_s3.csv outputs/submission_logreg_dk_s3.csv outputs/submission_glmboost_dk_s3.csv --output outputs/submission_stack_dk5_final.csv
```

(Lần chạy thực tế: GLM-boost chạy seed 42 rồi seed 43–44 bằng `--seed-start 43 --seeds 2`, sau đó gộp OOF/test theo trọng số 1:2.)

| Model (3 seed, OOF AUC) | Không digit keys | Có digit keys |
|---|---|---|
| XGBoost tuned (GPU) | 0.94917 | 0.95082 |
| LightGBM tuned | 0.94922 | 0.95072 |
| GLM-boost | — | 0.95063 |
| CatBoost (GPU) | 0.94861 | 0.95027 |
| Logistic Regression | 0.94744 | 0.94922 |
| **LR stack 5 model** | 0.94934 (10 model) | **0.95104** |

GLM-boost mất ~5–7 phút mỗi fold (6 lần fit GLM trong mỗi fold).

## Tune siêu tham số (Optuna)

```powershell
python -m src.tune --model lightgbm --trials 50
python -m src.tune --model catboost --device gpu --trials 20
python -m src.tune --model xgboost --trials 40 --eval-folds 3
```

- Mỗi trial: Optuna đề xuất một bộ tham số, train trên phần train của fold 1 và chấm ROC AUC trên phần valid (early stopping theo AUC).
- Trial 0 luôn là bộ tham số hiện tại trong `config.py` để làm mốc so sánh.
- `--eval-folds N`: chấm trung bình trên N fold, chắc chắn hơn nhưng chậm gấp N lần; trial kém bị cắt sớm sau mỗi fold.
- `--sample-fraction 0.2`: tune nhanh trên một phần dữ liệu; `--timeout 3600`: dừng sau số giây.
- `--storage sqlite:///outputs/optuna.db`: lưu study để lần sau chạy tiếp.
- Kết quả: `outputs/tune_<model>.json` (`best_params` dán thẳng vào `config.py`) và `outputs/tune_<model>_trials.csv`. `config.py` không bị sửa tự động.

## Train bằng GPU

Thêm `--device gpu` (CUDA) để train XGBoost hoặc CatBoost trên GPU; mặc định là `cpu`:

```powershell
python -m src.train --model catboost --device gpu --model-output models/cb_tuned_models.pkl --submission-output outputs/submission_cb_tuned.csv --oof-output outputs/oof_cb_tuned.csv
```

- LightGBM cài từ pip không có GPU nên vẫn chạy CPU (có in cảnh báo).
- Model train bằng GPU vẫn dự đoán được trên máy chỉ có CPU.
- Kết quả GPU có thể chênh nhẹ so với CPU; tham số trong `config.py` được tune trên CPU.

## Blend XGBoost + LightGBM

Train XGBoost với OOF rồi blend với LightGBM (trọng số tìm trên OOF, blend theo rank):

```powershell
python -m src.train --model xgboost --model-output models/xgb_tuned_models.pkl --submission-output outputs/submission_xgb_tuned.csv --oof-output outputs/oof_xgb_tuned.csv
python -m src.blend --oof outputs/oof_xgb_tuned.csv outputs/oof_lgbm_tuned.csv --sub outputs/submission_xgb_tuned.csv outputs/submission_lgbm_tuned.csv --output outputs/submission_blend.csv
```

Kết quả hiện tại (OOF AUC): XGBoost 0.9474, LightGBM 0.9471, blend 0.65/0.35 → 0.9476.

Blend thêm CatBoost (train bằng lệnh ở mục "Train bằng GPU"):

```powershell
python -m src.blend --oof outputs/oof_xgb_tuned.csv outputs/oof_lgbm_tuned.csv outputs/oof_cb_tuned.csv --sub outputs/submission_xgb_tuned.csv outputs/submission_lgbm_tuned.csv outputs/submission_cb_tuned.csv --output outputs/submission_blend3.csv
```

CatBoost 0.9462; blend 3 model 0.55/0.30/0.15 → 0.9476 (gần như bằng blend 2 model).

Output:
- `models/fraud_models.pkl`: 5 pipeline fold (XGBoost hoặc LightGBM, lưu trong khóa `model_type`)
- `outputs/submission.csv`: file nộp Kaggle
- `outputs/training_metrics.json`: OOF AUC và AUC từng fold

## Ensemble XGBoost + CatBoost + LightGBM (từ nhánh main)

```powershell
python -m src.train_ensemble
python -m src.train_ensemble --sample-fraction 0.1 --folds 3 --n-estimators 50   # chạy thử nhanh
```

Train 3 mô hình trên cùng các fold và trộn theo `MODEL_WEIGHTS` (mặc định 1/3 mỗi model). Tham số
nằm trong `ENSEMBLE_*_PARAMS` ở `src/config.py`, tách riêng khỏi tham số đã tune của `src.train`.
Artifact lưu `models` dạng dict `{model_type: [fold models]}` cùng `model_weights`; `src/predict.py`
và `app_demo.py` đọc được cả định dạng này lẫn định dạng list của `src.train`.

## EDA

Sau khi training:

```powershell
python -m src.eda
```

Các biểu đồ được lưu tại `outputs/`: mất cân bằng lớp, phân phối biến quan trọng, tương quan và feature importance.

## Dự đoán batch

```powershell
python -c "from src.predict import predict_csv; print(predict_csv('data/test.csv', 'outputs/batch_predictions.csv').head())"
```

## Chạy Demo offline

```powershell
streamlit run app_demo.py
```

Trình duyệt mặc định mở giao diện tại `http://localhost:8501`. Demo hỗ trợ nhập một giao dịch và tải lên CSV để dự đoán batch. Sidebar cho chọn bất kỳ file `models/*.pkl` nào.

## Chạy trên Kaggle

1. Upload project hoặc copy các file trong `src/` vào notebook.
2. Trỏ `TRAIN_FILE` và `TEST_FILE` sang `/kaggle/input/...` nếu cần.
3. Chạy `python -m src.train`.
4. Tải `outputs/submission.csv` lên Kaggle.
