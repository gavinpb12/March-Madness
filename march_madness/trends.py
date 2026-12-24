import pandas as pd

# Champion profile: thresholds set from the 2008-2025 champions (see notebooks/02_champion_trends.ipynb)
PROFILE = {
    "AP top 12 in week 6": ("AP_Week6", "<=", 12),
    "KenPom offense top 57": ("KenPom_O_Rank", "<=", 57),
    "KenPom defense top 44": ("KenPom_D_Rank", "<=", 44),
    "KenPom overall top 25": ("KenPom_EM_Rank", "<=", 25),
    "Wins above bubble top 17": ("WAB_Rank", "<=", 17),
    "5+ Quad 1 wins": ("Q1_W", ">=", 5),
    "Won first conf. tourney game": ("LostFirstConfGame", "==", 0),
    "Reached conf. tourney semis": ("ConfSemis", "==", 1),
    "Conference got 3+ bids": ("ConfBids", ">=", 3),
}


def passes(x, op, value):
    return {"<=": x <= value, ">=": x >= value, "==": x == value}[op]


def profile_checks(teams):
    """True/False for each champion-profile check, one row per team."""
    return pd.DataFrame({name: passes(teams[col], op, v) for name, (col, op, v) in PROFILE.items()},
                        index=teams.index)


def trend_table(teams, candidates, first_check=2012):
    """For each candidate trend: worst champion value, how many teams per year pass,
    and whether a cutoff set from earlier champions held for each later champion."""
    hist = teams[teams["Round"].notna()]
    champ = hist[hist["Round"] == 1]
    final4 = hist[hist["Round"] <= 4]
    rows = []
    for name, (col, higher_better) in candidates.items():
        sign = -1 if higher_better else 1
        cut = sign * (sign * champ[col]).max()
        ok = passes(hist[col], ">=" if higher_better else "<=", cut)
        breaks = [s for s in sorted(champ["Season"]) if s >= first_check
                  and sign * champ.loc[champ["Season"] == s, col].iloc[0]
                  > (sign * champ.loc[champ["Season"] < s, col]).max()]
        rows.append({"Trend": name, "Cutoff (worst champion)": cut,
                     "Final Four teams passing": f"{passes(final4[col], '>=' if higher_better else '<=', cut).sum()}/{len(final4)}",
                     "Teams per year passing": round(ok.groupby(hist["Season"]).sum().mean(), 1),
                     "Broke out of sample": len(breaks), "Years it broke": breaks})
    return pd.DataFrame(rows).sort_values("Teams per year passing").reset_index(drop=True)
