import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

# Settings carried over from the 2025 BMLA notebook (adapted from Kaggle user Raddar)
PARAMS = {
    "eval_metric": "mae", "eta": 0.02, "subsample": 0.35, "colsample_bytree": 0.7,
    "num_parallel_tree": 10, "min_child_weight": 40, "gamma": 10, "max_depth": 3,
    "nthread": 4,
}
N_ROUNDS = 450
CLIP = (0.025, 0.975)


def cauchy_obj(preds, dtrain):
    """Cauchy loss on point margin: like squared error near zero, but blowouts count less."""
    x = preds - dtrain.get_label()
    c = 5000
    grad = x / (x ** 2 / c ** 2 + 1)
    hess = -c ** 2 * (x ** 2 - c ** 2) / (x ** 2 + c ** 2) ** 2
    return grad, hess


def fit_margin_model(X, y, seed=0):
    params = PARAMS | {"seed": seed}
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=N_ROUNDS, obj=cauchy_obj)


def predict_margin(model, X):
    return np.clip(model.predict(xgb.DMatrix(X)), -30, 30)


def fit_calibrator(margins, won):
    """Map predicted point margin to win probability (logistic fit on out-of-sample margins)."""
    return LogisticRegression().fit(np.asarray(margins).reshape(-1, 1), won)


def to_prob(calibrator, margins):
    p = calibrator.predict_proba(np.asarray(margins).reshape(-1, 1))[:, 1]
    return np.clip(p, *CLIP)


def brier(p, won):
    return np.mean((p - won) ** 2)


def log_loss(p, won):
    return -np.mean(won * np.log(p) + (1 - won) * np.log(1 - p))


def walk_forward(df, features, first_season=2008, last_season=2025):
    """Out-of-sample point margins: each season is predicted by a model trained only on earlier seasons."""
    margins = pd.Series(np.nan, index=df.index)
    for s in sorted(df.loc[df["Season"].between(first_season, last_season), "Season"].unique()):
        train = df[df["Season"] < s]
        model = fit_margin_model(train[features].values, train["ScoreDiff"].values)
        test = df["Season"] == s
        margins[test] = predict_margin(model, df.loc[test, features].values)
    return margins


def season_probs(df, margin_col, first_report=2015):
    """Win probabilities per game (one row per game), calibrated on earlier seasons' out-of-sample margins."""
    out = []
    for s in sorted(df.loc[df["Season"] >= first_report, "Season"].unique()):
        past = df[(df["Season"] < s) & df[margin_col].notna()]
        test = df[(df["Season"] == s) & (df["T1_TeamID"] < df["T2_TeamID"])].copy()
        test["Prob"] = to_prob(fit_calibrator(past[margin_col], past["Won"]), test[margin_col])
        out.append(test)
    return pd.concat(out)


def seed_baseline(df, first_report=2015):
    """Seed-difference-only logistic regression, trained on earlier seasons."""
    out = []
    for s in sorted(df.loc[df["Season"] >= first_report, "Season"].unique()):
        train = df[df["Season"] < s]
        fit = LogisticRegression().fit(train[["SeedDiff"]], train["Won"])
        test = df[(df["Season"] == s) & (df["T1_TeamID"] < df["T2_TeamID"])].copy()
        test["Prob"] = np.clip(fit.predict_proba(test[["SeedDiff"]])[:, 1], *CLIP)
        out.append(test)
    return pd.concat(out)


def score_table(probs):
    """Brier score and log loss by sex and overall."""
    rows = {}
    for sex, g in [("Men", probs[probs["Sex"] == "M"]), ("Women", probs[probs["Sex"] == "W"]), ("All", probs)]:
        rows[sex] = {"Games": len(g), "Brier": brier(g["Prob"], g["Won"]), "Log loss": log_loss(g["Prob"], g["Won"])}
    return pd.DataFrame(rows).T
