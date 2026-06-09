import pandas as pd
import numpy as np
from .uplift_model import UpliftModel


class Predictor:
    def __init__(self, model: UpliftModel, scaler=None, feature_names=None):
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names

    def predict_single(self, features: dict) -> dict:
        X = pd.DataFrame([features])
        if self.feature_names:
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_names]
        uplift = self.model.predict_uplift(X)[0]
        p_control = self.model.predict_proba_control(X)[0]
        p_treatment = self.model.predict_proba_treatment(X)[0]
        return {
            'uplift': float(uplift),
            'prob_treatment': float(p_treatment),
            'prob_control': float(p_control),
        }

    def predict_batch(
        self,
        X: pd.DataFrame,
        client_ids: np.ndarray = None
    ) -> pd.DataFrame:
        if self.feature_names:
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_names]
        uplift = self.model.predict_uplift(X)
        results = pd.DataFrame({
            'client_id': client_ids if client_ids is not None else range(len(uplift)),
            'uplift': uplift,
        })
        results['rank'] = results['uplift'].rank(ascending=False).astype(int)
        results['recommended'] = (results['uplift'] > 0).astype(int)
        results = results.sort_values('rank')
        return results
