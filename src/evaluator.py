import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklift.metrics import (
    uplift_at_k,
    uplift_auc_score,
    qini_auc_score,
    qini_curve,
    perfect_qini_curve,
)


def compute_uplift_at_k(
    y_true: pd.Series,
    uplift: np.ndarray,
    treatment: pd.Series,
    k: float = 0.3
) -> float:
    return uplift_at_k(y_true, uplift, treatment, strategy='overall', k=k)


def compute_auuc(
    y_true: pd.Series,
    uplift: np.ndarray,
    treatment: pd.Series
) -> float:
    return uplift_auc_score(y_true, uplift, treatment)


def compute_qini(
    y_true: pd.Series,
    uplift: np.ndarray,
    treatment: pd.Series
) -> float:
    return qini_auc_score(y_true, uplift, treatment, negative_effect=True)


def plot_qini(
    y_true: pd.Series,
    uplift: np.ndarray,
    treatment: pd.Series,
    ax: plt.Axes = None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    n = len(y_true)
    x_model, y_model = qini_curve(y_true, uplift, treatment)
    x_ideal, y_ideal = perfect_qini_curve(y_true, treatment)
    x_model = x_model / n
    x_ideal = x_ideal / n
    ax.plot(x_model, y_model, 'b-', linewidth=2, label='Uplift model')
    ax.plot(x_ideal, y_ideal, 'g--', linewidth=2, label='Ideal model')
    ax.axhline(0, color='r', linestyle=':', linewidth=1, label='Random model')
    ax.fill_between(x_model, 0, y_model, alpha=0.1, color='blue')
    ax.set_xlabel('Fraction of population')
    ax.set_ylabel('Cumulative uplift')
    ax.set_title('Qini Curve')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    return ax


def create_report(
    y_true: pd.Series,
    uplift: np.ndarray,
    treatment: pd.Series,
    save_path: str = None
) -> dict:
    metrics = {
        'uplift_at_30': compute_uplift_at_k(y_true, uplift, treatment, k=0.3),
        'auuc': compute_auuc(y_true, uplift, treatment),
        'qini_coefficient': compute_qini(y_true, uplift, treatment),
    }
    if save_path:
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_qini(y_true, uplift, treatment, ax=ax)
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
    return metrics
