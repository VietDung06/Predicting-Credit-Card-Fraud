from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_FILE = DATA_DIR / "sample_submission.csv"
MODEL_FILE = MODEL_DIR / "fraud_models.pkl"
SUBMISSION_FILE = OUTPUT_DIR / "submission.csv"

ID_COLUMN = "id"
TARGET_COLUMN = "is_fraud"
RANDOM_STATE = 42
N_FOLDS = 5

CATEGORICAL_COLUMNS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

BOOLEAN_COLUMNS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

NUMERIC_COLUMNS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]

# Cặp cột phân loại được ghép thành một cột mới "a__b".
PAIR_FEATURES = [
    ("channel", "device_type"),
    ("auth_method", "channel"),
    ("merchant_category", "card_type"),
]
PAIR_COLUMNS = [f"{a}__{b}" for a, b in PAIR_FEATURES]

# Cột số có nhiều giá trị: coi mỗi giá trị như một category (dữ liệu synthetic).
HIGH_CARDINALITY_NUMERIC = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

# Count encoding: đếm tần suất trên train + test gộp (--count-encoding).
COUNT_COLUMNS = HIGH_CARDINALITY_NUMERIC + CATEGORICAL_COLUMNS + PAIR_COLUMNS

# Target encoding: tính trong từng fold, cross-fit nội bộ để tránh leak (--target-encoding).
TARGET_ENCODE_COLUMNS = (
    HIGH_CARDINALITY_NUMERIC
    + ["card_age_months", "customer_age", "time_of_day_hour"]
    + CATEGORICAL_COLUMNS
    + PAIR_COLUMNS
)

XGBOOST_PARAMS = {
    "n_estimators": 5000,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.3,
    "min_child_weight": 5,
    "reg_lambda": 20.0,
    "gamma": 0.5,
    "scale_pos_weight": 3.0,
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "eval_metric": "auc",
    "n_jobs": -1,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 5000,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": -1,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.3,
    "min_child_samples": 600,
    "reg_lambda": 5.0,
    "scale_pos_weight": 1.0,
    "metric": "auc",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

CATBOOST_PARAMS = {
    "iterations": 8000,
    "learning_rate": 0.05,
    "depth": 3,
    "l2_leaf_reg": 10.0,
    "border_count": 254,
    "eval_metric": "AUC",
    "random_seed": RANDOM_STATE,
    "thread_count": -1,
    "verbose": False,
    "allow_writing_files": False,
}

# --te-extended: thêm target encoding cho các tổ hợp feature mạnh.
# risk_flags = chuỗi ghép 6 cờ boolean + cvv_retry_count + prior_disputes.
RISK_FLAG_COLUMNS = BOOLEAN_COLUMNS + ["cvv_retry_count", "prior_disputes"]
EXTRA_PAIR_FEATURES = [
    ("cvv_retry_count", "auth_method"),
    ("merchant_risk_score", "merchant_category"),
    ("velocity_score", "channel"),
]
EXTRA_PAIR_COLUMNS = [f"{a}__{b}" for a, b in EXTRA_PAIR_FEATURES]
TARGET_ENCODE_EXTENDED = ["risk_flags"] + EXTRA_PAIR_COLUMNS
EXTENDED_NUMERIC = ["risk_flag_count"]

# --digit-keys: tách mỗi giá trị số thành các khoá theo chữ số rồi target-encode.
# Giá trị = số chữ số thập phân của cột (dữ liệu được làm tròn đúng tới mức này).
DIGIT_KEY_DECIMALS = {
    "amount_usd": 2,
    "hours_since_last_txn": 2,
    "distance_from_home_km": 2,
    "account_balance_usd": 2,
    "velocity_score": 1,
    "merchant_risk_score": 1,
    "card_age_months": 0,
    "customer_age": 0,
}
# Cột có giá trị tới hàng nghìn trở lên: thêm khoá hàng trăm.
DIGIT_KEY_HUNDREDS = ["amount_usd", "account_balance_usd"]
# m-estimate: (tổng nhãn + m * tỉ lệ chung) / (số dòng + m). Khoá hiếm bị kéo về tỉ lệ chung.
DIGIT_TE_SMOOTH = 20.0

LOGREG_PARAMS = {
    "C": 0.05,
    "max_iter": 3000,
    "solver": "lbfgs",
}
# Logistic Regression one-hot cả cột số (coi mỗi giá trị là một category);
# giá trị xuất hiện < LOGREG_MIN_FREQUENCY lần gộp vào nhóm "infrequent".
LOGREG_MIN_FREQUENCY = 30

# GLM-boost (src/glmboost.py): GLM nền + LightGBM 4 lá học phần sai số.
GLMBOOST_PARAMS = {
    "C": 0.01,
    "inner_folds": 5,
    "n_estimators": 20000,
    "learning_rate": 0.03,
    "num_leaves": 4,
    "colsample_bytree": 0.5,
    "min_child_samples": 100,
    "reg_lambda": 1.0,
}

SUPPORTED_MODELS = ("xgboost", "lightgbm", "catboost", "logreg", "glmboost")
TREE_MODELS = ("xgboost", "lightgbm", "catboost")

# Ensemble 3 model train cùng lúc (src/train_ensemble.py, từ nhánh main).
# Giữ nguyên tham số gốc của nhánh main; không dùng early stopping.
ENSEMBLE_MODEL_TYPES = ("xgboost", "catboost", "lightgbm")

ENSEMBLE_XGBOOST_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "random_state": RANDOM_STATE,
    "eval_metric": "auc",
    "n_jobs": -1,
}

ENSEMBLE_CATBOOST_PARAMS = {
    "iterations": 1000,
    "learning_rate": 0.05,
    "depth": 6,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "l2_leaf_reg": 3,
    "random_seed": RANDOM_STATE,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}

ENSEMBLE_LIGHTGBM_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "max_depth": -1,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

MODEL_WEIGHTS = {
    "xgboost": 1 / 3,
    "catboost": 1 / 3,
    "lightgbm": 1 / 3,
}
