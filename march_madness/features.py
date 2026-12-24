import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from march_madness.data import DATA_DIR, read_both, load_ratings

KEYS = ["Season", "Sex", "TeamID"]


def season_stats(reg):
    """Regular-season efficiency stats per team, per 100 possessions where possible."""
    sides = ["T1", "T2"]
    raw = ["Score", "FGM", "FGA", "FGM3", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]
    totals = reg.groupby(["Season", "Sex", "T1_TeamID"]).agg(
        Games=("ScoreDiff", "size"),
        AvgScoreDiff=("ScoreDiff", "mean"),
        **{f"{s}_{c}": (f"{s}_{c}", "sum") for s in sides for c in raw},
    ).reset_index()

    out = totals[["Season", "Sex", "T1_TeamID", "AvgScoreDiff"]].rename(columns={"T1_TeamID": "TeamID"})
    for s, name in zip(sides, ["", "Opp_"]):
        poss = totals[f"{s}_FGA"] + 0.44 * totals[f"{s}_FTA"] + totals[f"{s}_TO"] - totals[f"{s}_OR"]
        out[f"{name}Pace"] = poss / totals["Games"]
        for c in ["Score", "Ast", "TO", "Stl", "Blk", "PF"]:
            out[f"{name}{c}_p100"] = 100 * totals[f"{s}_{c}"] / poss
        out[f"{name}Reb_p100"] = 100 * (totals[f"{s}_OR"] + totals[f"{s}_DR"]) / poss
        out[f"{name}TS_Pct"] = totals[f"{s}_Score"] / (2 * (totals[f"{s}_FGA"] + 0.44 * totals[f"{s}_FTA"]))
        out[f"{name}eFG_Pct"] = (totals[f"{s}_FGM"] + 0.5 * totals[f"{s}_FGM3"]) / totals[f"{s}_FGA"]
        out[f"{name}Ast_TO_Ratio"] = totals[f"{s}_Ast"] / totals[f"{s}_TO"]

    out["Net_Rating_p100"] = out["Score_p100"] - out["Opp_Score_p100"]
    out["Off_Reb_Pct"] = totals["T1_OR"] / (totals["T1_OR"] + totals["T2_DR"])
    out["Def_Reb_Pct"] = totals["T1_DR"] / (totals["T1_DR"] + totals["T2_OR"])
    return out


def style_stats(reg):
    """Playing-style rates per team (offense) and allowed to opponents (defense), plus league averages."""
    cols = ["FGM", "FGA", "FGM3", "FGA3", "FTA", "TO", "OR", "DR"]
    t = reg.groupby(["Season", "Sex", "T1_TeamID"])[[f"{s}_{c}" for s in ["T1", "T2"] for c in cols]].sum().reset_index()
    out = t[["Season", "Sex", "T1_TeamID"]].rename(columns={"T1_TeamID": "TeamID"})
    for side, other, name in [("T1", "T2", ""), ("T2", "T1", "Opp_")]:
        poss = t[f"{side}_FGA"] + 0.44 * t[f"{side}_FTA"] + t[f"{side}_TO"] - t[f"{side}_OR"]
        out[f"Sty_{name}ThreeP"] = t[f"{side}_FGM3"] / t[f"{side}_FGA3"]
        out[f"Sty_{name}ThreeRate"] = t[f"{side}_FGA3"] / t[f"{side}_FGA"]
        out[f"Sty_{name}TwoP"] = (t[f"{side}_FGM"] - t[f"{side}_FGM3"]) / (t[f"{side}_FGA"] - t[f"{side}_FGA3"])
        out[f"Sty_{name}FTRate"] = t[f"{side}_FTA"] / t[f"{side}_FGA"]
        out[f"Sty_{name}TOPct"] = t[f"{side}_TO"] / poss
        out[f"Sty_{name}ORPct"] = t[f"{side}_OR"] / (t[f"{side}_OR"] + t[f"{other}_DR"])
    for c in STYLES:
        out[f"Lg_{c}"] = out.groupby(["Season", "Sex"])[f"Sty_{c}"].transform("mean")
    return out


STYLES = ["ThreeP", "ThreeRate", "TwoP", "FTRate", "TOPct", "ORPct"]
MATCHUP_FEATURES = ["Three_Edge", "Three_Volume_Edge", "Two_Edge", "FT_Rate_Edge", "Turnover_Edge",
                    "Off_Reb_Edge", "Rim_Edge", "Expected_Pace", "Pace_Adj_Margin"]


def recent_form(reg, start_day=118):
    """Win rate over roughly the last two weeks of the regular season."""
    late = reg[reg["DayNum"] > start_day]
    return (late.assign(Win=late["ScoreDiff"] > 0)
            .groupby(["Season", "Sex", "T1_TeamID"])["Win"].mean()
            .reset_index(name="WinPct_14d")
            .rename(columns={"T1_TeamID": "TeamID"}))


def _penalty(c):
    """Ridge strength for LogisticRegression. scikit-learn 1.10 replaced C with
    alpha = 1/C (same fit); older versions only accept C."""
    if "alpha" in LogisticRegression().get_params():
        return {"alpha": 1.0 / c}
    return {"C": c}


def team_quality(reg, c=1.0):
    """Bradley-Terry team strength: a ridge-penalized logistic regression of
    P(team A beats team B) on (strength A - strength B + home court),
    fit on every regular-season game, one fit per season and sex."""
    games = reg[reg["T1_TeamID"] < reg["T2_TeamID"]]
    quality = []
    for (season, sex), g in games.groupby(["Season", "Sex"]):
        ids = np.unique(g[["T1_TeamID", "T2_TeamID"]])
        col = {t: i for i, t in enumerate(ids)}
        rows = np.arange(len(g))
        x = sparse.lil_matrix((len(g), len(ids) + 1))
        x[rows, g["T1_TeamID"].map(col).values] = 1
        x[rows, g["T2_TeamID"].map(col).values] = -1
        x[:, len(ids)] = g["location"].values[:, None]
        fit = LogisticRegression(**_penalty(c), fit_intercept=False, max_iter=1000)
        fit.fit(x.tocsr(), g["ScoreDiff"] > 0)
        quality.append(pd.DataFrame({"Season": season, "Sex": sex, "TeamID": ids,
                                     "Quality": fit.coef_[0][:-1]}))
    return pd.concat(quality, ignore_index=True)


def consensus_rank(last_day=133):
    """Median of every computer ranking system's final pre-tournament rank (men only)."""
    ranks = pd.read_csv(DATA_DIR / "MMasseyOrdinals.csv")
    ranks = ranks[ranks["RankingDayNum"] <= last_day]
    latest = ranks[ranks["RankingDayNum"] == ranks.groupby(["Season", "SystemName"])["RankingDayNum"].transform("max")]
    out = latest.groupby(["Season", "TeamID"])["OrdinalRank"].median().reset_index(name="MasseyRank")
    out["MasseyRank"] = np.log(out["MasseyRank"])
    return out.assign(Sex="M")


def conference_features(seeds):
    """Conference tournament run and number of NCAA bids from the team's conference."""
    conf = read_both("TeamConferences")
    bids = (seeds[KEYS].merge(conf, on=KEYS).groupby(["Season", "Sex", "ConfAbbrev"])
            .size().reset_index(name="ConfBids"))

    games = read_both("ConferenceTourneyGames").sort_values("DayNum")
    games["Order"] = games.groupby(["Season", "Sex", "ConfAbbrev"]).cumcount(ascending=False)
    rows = pd.concat([games.assign(TeamID=games["WTeamID"], Win=1),
                      games.assign(TeamID=games["LTeamID"], Win=0)]).sort_values("DayNum")
    run = rows.groupby(KEYS).agg(ConfTourneyWins=("Win", "sum"),
                                 LostFirstConfGame=("Win", lambda w: int(w.iloc[0] == 0)),
                                 ConfSemis=("Order", lambda o: int(o.min() <= 2))).reset_index()

    out = conf.merge(bids, on=["Season", "Sex", "ConfAbbrev"], how="left").merge(run, on=KEYS, how="left")
    out["ConfBids"] = out["ConfBids"].fillna(0)
    return out.drop(columns="ConfAbbrev")


RATING_FEATURES = ["KenPom_EM", "KenPom_O", "KenPom_D", "Barthag", "WAB", "Q1_W",
                   "Talent", "Exp", "Eff_Hgt", "AP_Preseason", "AP_Week6"]


def rating_features():
    """Men's KenPom/Barttorvik/AP features for tournament teams (2008+)."""
    r = load_ratings()
    return r[["Season", "TeamID"] + RATING_FEATURES].assign(Sex="M")


def rim_features():
    """Men's shots at the rim (dunks + close twos) from Barttorvik, with tournament-field averages."""
    r = load_ratings()[["Season", "TeamID", "Rim_FG", "Rim_Share", "Rim_FGD", "Rim_DShare"]].assign(Sex="M")
    r["Lg_Rim_FG"] = r.groupby("Season")["Rim_FG"].transform("mean")
    r["Lg_Rim_Share"] = r.groupby("Season")["Rim_Share"].transform("mean")
    return r


def team_features(reg, seeds, conference=True, ratings=True, matchups=False):
    """Everything known about each team before its tournament starts."""
    out = (season_stats(reg)
           .merge(recent_form(reg), on=KEYS, how="left")
           .merge(team_quality(reg), on=KEYS, how="left")
           .merge(consensus_rank(), on=KEYS, how="left")
           .merge(seeds[KEYS + ["SeedNum"]], on=KEYS, how="left"))
    if conference:
        out = out.merge(conference_features(seeds), on=KEYS, how="left")
    if ratings:
        out = out.merge(rating_features(), on=KEYS, how="left")
    if matchups:
        out = out.merge(style_stats(reg), on=KEYS, how="left").merge(rim_features(), on=KEYS, how="left")
    return out


def matchup_edges(pairs):
    """Offense-vs-defense matchup edges, positive = favors T1. Each side's expected rate in this game is
    its own rate plus what the opponent usually allows, both measured against league average."""
    edge = {}
    for a, b in [("T1", "T2"), ("T2", "T1")]:
        lg = lambda c: pairs[f"{a}_Lg_{c}"]
        exp = lambda c: (pairs[f"{a}_Sty_{c}"] - lg(c)) + (pairs[f"{b}_Sty_Opp_{c}"] - lg(c))
        edge[a] = {
            "Three_Edge": exp("ThreeP") * pairs[f"{a}_Sty_ThreeRate"] / lg("ThreeRate"),
            "Three_Volume_Edge": exp("ThreeRate"),
            "Two_Edge": exp("TwoP"),
            "FT_Rate_Edge": exp("FTRate"),
            "Turnover_Edge": -exp("TOPct"),
            "Off_Reb_Edge": exp("ORPct"),
            "Rim_Edge": ((pairs[f"{a}_Rim_FG"] - pairs[f"{a}_Lg_Rim_FG"]) + (pairs[f"{b}_Rim_FGD"] - pairs[f"{a}_Lg_Rim_FG"]))
                        * pairs[f"{a}_Rim_Share"] / pairs[f"{a}_Lg_Rim_Share"],
        }
    for name in edge["T1"]:
        pairs[name] = edge["T1"][name] - edge["T2"][name]
    pairs["Expected_Pace"] = (pairs["T1_Pace"] + pairs["T2_Pace"]) / 2
    pairs["Pace_Adj_Margin"] = (pairs["T1_Net_Rating_p100"] - pairs["T2_Net_Rating_p100"]) * pairs["Expected_Pace"] / 100
    raw = [c for c in pairs.columns if any(k in c for k in ["_Sty_", "_Lg_", "_Rim_"])]
    return pairs.drop(columns=raw)


def add_matchup_features(pairs, teams):
    """Attach T1 and T2 team features to a table of (Season, Sex, T1_TeamID, T2_TeamID)."""
    feats = [c for c in teams.columns if c not in KEYS]
    for side in ["T1", "T2"]:
        renamed = teams.rename(columns={"TeamID": f"{side}_TeamID", **{c: f"{side}_{c}" for c in feats}})
        pairs = pairs.merge(renamed, on=["Season", "Sex", f"{side}_TeamID"], how="left")
    pairs["SeedDiff"] = pairs["T1_SeedNum"] - pairs["T2_SeedNum"]
    pairs["QualityDiff"] = pairs["T1_Quality"] - pairs["T2_Quality"]
    if "T1_Sty_ThreeP" in pairs:
        pairs = matchup_edges(pairs)
    return pairs


def feature_columns(df):
    return [c for c in df.columns
            if (c.startswith(("T1_", "T2_")) and not c.endswith(("TeamID", "_Score")))
            or c in ["SeedDiff", "QualityDiff"] + MATCHUP_FEATURES]
