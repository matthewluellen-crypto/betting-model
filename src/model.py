"""Ridge regression on margin, plus the normal-residual probability conversion."""
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from src.features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "model.json"
TRAIN_SEASONS = [2023, 2024]
ALPHA = 1.0


def fit(train):
    X = train[FEATURES].to_numpy(float)
    y = train["margin"].to_numpy(float)
    m = Ridge(alpha=ALPHA).fit(X, y)
    resid = y - m.predict(X)
    sd = float(np.sqrt((resid ** 2).sum() / (len(y) - len(FEATURES) - 1)))
    r2 = float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum())
    info = {"intercept": float(m.intercept_), "coef": dict(zip(FEATURES, map(float, m.coef_))),
            "resid_sd": sd, "r2": r2, "n_train": int(len(y)), "alpha": ALPHA,
            "train_seasons": TRAIN_SEASONS}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(info, indent=2))
    return info


def load():
    return json.loads(MODEL_PATH.read_text())


def predict(info, df):
    return info["intercept"] + sum(info["coef"][f] * df[f].astype(float) for f in FEATURES)


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def prob_margin_above(pred_margin, line, sd):
    """P(actual margin > line), residuals assumed Normal(0, sd)."""
    return 1 - norm_cdf((line - pred_margin) / sd)
