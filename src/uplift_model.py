import numpy as np
import pandas as pd
from sklift.models import TwoModels
from xgboost import XGBClassifier


class UpliftModel:
    def __init__(self, estimator=None, method='vanilla'):
        self.estimator_cls = estimator or XGBClassifier
        self.estimator_kwargs = {
            'n_estimators': 100,
            'max_depth': 4,
            'learning_rate': 0.1,
            'random_state': 42,
            'eval_metric': 'logloss',
        }
        est_trmnt = self.estimator_cls(**self.estimator_kwargs)
        est_ctrl = self.estimator_cls(**self.estimator_kwargs)
        self.model = TwoModels(
            estimator_trmnt=est_trmnt,
            estimator_ctrl=est_ctrl,
            method=method
        )
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> None:
        self.model.fit(X, y, t)
        self._is_fitted = True

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet")
        return self.model.predict(X)

    def predict_proba_control(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet")
        return self.model.ctrl_preds_ if hasattr(self.model, 'ctrl_preds_') else None

    def predict_proba_treatment(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet")
        return self.model.trmnt_preds_ if hasattr(self.model, 'trmnt_preds_') else None

    def get_feature_importance(self) -> dict:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet")
        treatment_model = self.model.models['treatment']
        if hasattr(treatment_model, 'feature_importances_'):
            return {
                'treatment': treatment_model.feature_importances_.tolist()
            }
        return {}
