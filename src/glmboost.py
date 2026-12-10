"""GLM-boost: Logistic Regression làm nền, LightGBM rất nông học phần sai số còn lại.

- Logit của GLM cho các dòng train lấy từ cross-fit bên trong (inner_folds), để booster
  không học trên logit đã "thấy" nhãn của chính dòng đó (nếu không sẽ leak, CV bị ảo).
- GLM fit trên toàn bộ dữ liệu train được dùng cho valid/test.
- Dự đoán = sigmoid(logit GLM + raw score của booster).
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class GLMBoostClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        C: float = 0.01,
        max_iter: int = 3000,
        inner_folds: int = 5,
        n_estimators: int = 20000,
        learning_rate: float = 0.03,
        num_leaves: int = 4,
        colsample_bytree: float = 0.5,
        min_child_samples: int = 100,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.C = C
        self.max_iter = max_iter
        self.inner_folds = inner_folds
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.colsample_bytree = colsample_bytree
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _new_glm(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, max_iter=self.max_iter)

    def _new_booster(self) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            colsample_bytree=self.colsample_bytree,
            min_child_samples=self.min_child_samples,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )

    def fit(self, X, y, eval_X=None, eval_y=None, early_stopping_rounds: int = 0):
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])

        base_train = np.zeros(len(y))
        splitter = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.random_state)
        for train_index, valid_index in splitter.split(np.zeros(len(y)), y):
            glm = self._new_glm().fit(X[train_index], y[train_index])
            base_train[valid_index] = glm.decision_function(X[valid_index])
        self.glm_ = self._new_glm().fit(X, y)

        self.booster_ = self._new_booster()
        fit_kwargs = {"init_score": base_train}
        if eval_X is not None and early_stopping_rounds > 0:
            fit_kwargs |= {
                "eval_set": [(eval_X, np.asarray(eval_y).astype(int))],
                "eval_init_score": [self.glm_.decision_function(eval_X)],
                "eval_metric": "auc",
                "callbacks": [
                    early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)
                ],
            }
        self.booster_.fit(X, y, **fit_kwargs)
        return self

    @property
    def best_iteration_(self) -> int:
        best = self.booster_.best_iteration_
        return int(best) if best else int(self.booster_.n_estimators)

    def decision_function(self, X) -> np.ndarray:
        return self.glm_.decision_function(X) + self.booster_.predict(X, raw_score=True)

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
