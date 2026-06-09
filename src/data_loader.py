import pandas as pd

REQUIRED_COLUMNS = {'treatment', 'conversion'}
HILLSTROM_TREATMENT_MAP = {
    'Mens E-Mail': 1,
    'Womens E-Mail': 1,
    'No E-Mail': 0,
}


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def load_hillstrom(
    target_col: str = 'conversion',
) -> pd.DataFrame:
    from sklift.datasets import fetch_hillstrom
    dataset = fetch_hillstrom(target_col=target_col, return_X_y_t=True)
    X, y, t = dataset
    df = X.copy()
    df['conversion'] = y
    df['treatment'] = t
    return df


def validate_treatment(df: pd.DataFrame) -> None:
    unique_vals = df['treatment'].unique()
    for v in unique_vals:
        if v not in (0, 1):
            raise ValueError(f"treatment column must contain only 0/1, got {v}")
