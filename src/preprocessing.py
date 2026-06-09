import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from typing import Optional

HILLSTROM_CAT_COLS = ['zip_code', 'channel']
HILLSTROM_DROP_COLS = ['history_segment', 'segment']
HILLSTROM_TREATMENT_MAP = {
    'Mens E-Mail': 1,
    'Womens E-Mail': 1,
    'No E-Mail': 0,
}


def separate_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=['treatment', 'conversion'])
    y = df['conversion']
    t = df['treatment']
    return X, y, t


def prepare_hillstrom(
    df: pd.DataFrame,
    treatment_map: Optional[dict] = None
) -> pd.DataFrame:
    df = df.copy()
    if treatment_map is None:
        treatment_map = HILLSTROM_TREATMENT_MAP
    df['treatment'] = df['treatment'].map(treatment_map)
    df = df.drop(columns=[c for c in HILLSTROM_DROP_COLS if c in df.columns])
    return df


def encode_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    cat_cols = X.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) == 0:
        return X
    encoder = OneHotEncoder(drop='first', sparse_output=False)
    encoded = encoder.fit_transform(X[cat_cols])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=X.index
    )
    X = X.drop(columns=cat_cols)
    X = pd.concat([X, encoded_df], axis=1)
    return X


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    exclude: Optional[list] = None
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    if exclude is None:
        exclude = []
    scale_cols = [c for c in X_train.columns if c not in exclude]
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test_scaled[scale_cols] = scaler.transform(X_test[scale_cols])
    return X_train_scaled, X_test_scaled, scaler


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    return train_test_split(
        X, y, t,
        test_size=test_size,
        random_state=random_state,
        stratify=t
    )
