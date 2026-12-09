"""v2: ridge regression on margin with a chosen feature list (v1's src/model.py is unchanged).

Same model as v1 (Ridge, alpha 1.0, fit on 2023-2024), but the feature list is an argument, and the fit also
reports adjusted R-squared. Probabilities use the same normal-residual conversion as v1 (src.model).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from src.model import ALPHA, TRAIN_SEASONS, prob_margin_above  # noqa: F401  (re-exported for v2 callers)

ROOT = Path(__file__).resolve().parent.parent
MODEL_V2_PATH = ROOT / "outputs" / "model_v2.json"


def fit(train, features):
    X = train[features].to_numpy(float)
    y = train["margin"].to_numpy(float)
    m = Ridge(alpha=ALPHA).fit(X, y)
    resid = y - m.predict(X)
    n, p = len(y), len(features)
    r2 = float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"intercept": float(m.intercept_), "coef": dict(zip(features, map(float, m.coef_))),
            "features": list(features),
            "resid_sd": float(np.sqrt((resid ** 2).sum() / (n - p - 1))), "r2": r2,
            "adj_r2": float(1 - (1 - r2) * (n - 1) / (n - p - 1)), "n_train": int(n), "alpha": ALPHA,
            "train_seasons": TRAIN_SEASONS}


def predict(info, df):
    return info["intercept"] + sum(info["coef"][f] * df[f].astype(float) for f in info["features"])


def save(info):
    MODEL_V2_PATH.write_text(json.dumps(info, indent=2))


def load():
    return json.loads(MODEL_V2_PATH.read_text())
