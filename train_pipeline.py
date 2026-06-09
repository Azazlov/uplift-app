import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')

from src.data_loader import load_hillstrom
from src.preprocessing import (
    prepare_hillstrom,
    separate_columns,
    encode_categoricals,
    scale_features,
    split_data,
)
from src.uplift_model import UpliftModel
from src.evaluator import create_report
from src.predictor import Predictor

import pandas as pd
import numpy as np


def main():
    print("=" * 60)
    print("UPLIFT MODELING — TRAINING PIPELINE")
    print("=" * 60)

    print("\n[1/6] Loading Hillstrom dataset...")
    df = load_hillstrom(target_col='conversion')
    print(f"  Shape: {df.shape}")
    print(f"  Conversion rate: {df['conversion'].mean():.4f}")
    print(f"  Treatment groups: {df['treatment'].unique()}")

    print("\n[2/6] Preparing data...")
    df = prepare_hillstrom(df)
    print(f"  Columns: {df.columns.tolist()}")

    print("\n[3/6] Splitting features, target, treatment...")
    X, y, t = separate_columns(df)
    print(f"  Features: {X.shape[1]}")
    print(f"  Target distribution:\n  {y.value_counts(normalize=True).to_string()}")

    print("\n[4/6] Encoding categoricals and train/test split...")
    X = encode_categoricals(X)
    X_train, X_test, y_train, y_test, t_train, t_test = split_data(X, y, t)
    X_train, X_test, scaler = scale_features(X_train, X_test)
    print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    print("\n[5/6] Training Uplift Model (T-Learner)...")
    model = UpliftModel()
    model.fit(X_train, y_train, t_train)
    print("  Done")

    print("\n[6/6] Evaluating...")
    uplift = model.predict_uplift(X_test)
    metrics = create_report(y_test, uplift, t_test, save_path='outputs/reports/qini_curve.png')
    print(f"  Uplift@30%:    {metrics['uplift_at_30']:.4f}")
    print(f"  AUUC:          {metrics['auuc']:.4f}")
    print(f"  Qini Coeff:    {metrics['qini_coefficient']:.4f}")

    predictor = Predictor(model=model, scaler=scaler, feature_names=X_train.columns.tolist())
    print("\n  Sample prediction:")
    sample = X_test.iloc[0].to_dict()
    result = predictor.predict_single(sample)
    print(f"  P(conversion | treatment):   {result['prob_treatment']:.4f}")
    print(f"  P(conversion | control):      {result['prob_control']:.4f}")
    print(f"  Uplift:                      +{result['uplift']:.4f}")

    print("\n" + "=" * 60)
    print("DONE")
    print(f"Qini curve: outputs/reports/qini_curve.png")
    print("=" * 60)


if __name__ == '__main__':
    main()
