"""
SHAP explanations for the LightGBM model.

WHAT A SHAP VALUE IS
--------------------
For one loan x, the model outputs a log-odds score f(x). SHAP splits that score
into one contribution per feature:

    f(x) = φ₀ + φ₁ + φ₂ + ... + φₘ

φ₀ is the average score over the training data; φⱼ is how much feature j moved
THIS loan's score away from that average. Positive φⱼ pushes towards default.

Each φⱼ is the Shapley value from cooperative game theory: feature j's marginal
contribution, averaged over every order in which features could be added:

    φⱼ = Σ over subsets S not containing j of
         |S|! (m − |S| − 1)! / m!  ·  [ f(S ∪ {j}) − f(S) ]

It is the only attribution satisfying four fairness properties together, of which
the one to remember is ADDITIVITY: the contributions sum exactly to the score.
`tests/` checks that identity.

Computing that sum directly needs 2ᵐ terms. TreeSHAP (Lundberg et al., 2020)
computes it exactly for tree ensembles in polynomial time; LightGBM implements it
behind `pred_contrib=True`, so no extra library is needed.

TWO CAVEATS TO STATE IN AN INTERVIEW
------------------------------------
* SHAP explains the MODEL, not the world. A large φ for int_rate means the model
  leans on LendingClub's own pricing, not that the rate causes default.
* Correlated features share credit unpredictably. grade, sub_grade and int_rate
  carry overlapping information, so their individual values are not separately
  meaningful; their sum is.

Values are in LOG-ODDS. Converting one contribution to a probability change
depends on where the loan sits on the sigmoid, so they are not reported as
percentage points.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def shap_values(model, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-loan TreeSHAP contributions in log-odds.

    Returns (contributions with one column per feature, base value per row).
    For every row: base + contributions.sum() == the model's raw log-odds score.
    """
    contrib = model.predict(X, pred_contrib=True)
    values = pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index)
    return values, contrib[:, -1]


def global_importance(values: pd.DataFrame, top: int = 12) -> pd.Series:
    """Mean |SHAP| per feature: average size of each feature's push, either direction."""
    return values.abs().mean().sort_values(ascending=False).head(top)


def explain_one(values: pd.DataFrame, X: pd.DataFrame, row, base: float, top: int = 6) -> pd.DataFrame:
    """The largest contributions for one loan, with the feature values behind them."""
    contrib = values.loc[row]
    order = contrib.abs().sort_values(ascending=False).index[:top]
    return pd.DataFrame({
        "feature": order,
        "value": [X.loc[row, c] for c in order],
        "shap_log_odds": contrib[order].to_numpy(),
    })


def plot_shap_importance(importance: pd.Series, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.iloc[::-1].plot.barh(ax=ax, color="#33415c")
    ax.set(xlabel="mean |SHAP value| (log-odds)", title="What drives the LightGBM default score")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
