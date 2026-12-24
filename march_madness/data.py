from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BART_DIR = DATA_DIR / "barttorvik26"
CLEAN_DIR = DATA_DIR / "clean"
OUT_DIR = ROOT / "outputs"

# Barttorvik names that don't appear in Kaggle's MTeamSpellings.csv
BART_TO_KAGGLE = {"Arkansas Pine Bluff": 1115, "Cal St. Bakersfield": 1167, "Louisiana Lafayette": 1418,
                  "Mississippi Valley St.": 1290, "Queens": 1474, "Saint Francis": 1384,
                  "Southeast Missouri St.": 1369, "Texas A&M Corpus Chris": 1394}
STATS = ["Score", "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
         "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]


def read_both(name):
    """Stack the men's (M) and women's (W) versions of a Kaggle file."""
    men = pd.read_csv(DATA_DIR / f"M{name}.csv").assign(Sex="M")
    women = pd.read_csv(DATA_DIR / f"W{name}.csv").assign(Sex="W")
    return pd.concat([men, women], ignore_index=True)


def mirror_games(games):
    """One row per team per game: T1 is the team, T2 its opponent."""
    games = games.reset_index(drop=True).assign(GameID=lambda d: d.index)
    won = {"WTeamID": "T1_TeamID", "LTeamID": "T2_TeamID"}
    won |= {f"W{s}": f"T1_{s}" for s in STATS} | {f"L{s}": f"T2_{s}" for s in STATS}
    lost = {"LTeamID": "T1_TeamID", "WTeamID": "T2_TeamID"}
    lost |= {f"L{s}": f"T1_{s}" for s in STATS} | {f"W{s}": f"T2_{s}" for s in STATS}

    t1_won = games.rename(columns=won)
    t1_won["location"] = games["WLoc"].map({"H": 1, "A": -1, "N": 0})
    t1_lost = games.rename(columns=lost)
    t1_lost["location"] = games["WLoc"].map({"H": -1, "A": 1, "N": 0})

    out = pd.concat([t1_won, t1_lost], ignore_index=True).drop(columns="WLoc")
    out["ScoreDiff"] = out["T1_Score"] - out["T2_Score"]
    return out


def load_games():
    reg = mirror_games(read_both("RegularSeasonDetailedResults"))
    tourney = mirror_games(read_both("NCAATourneyDetailedResults"))
    seeds = read_both("NCAATourneySeeds")
    seeds["SeedNum"] = seeds["Seed"].str[1:3].astype(int)
    return reg, tourney, seeds


def bart_team_ids(names):
    """Map Barttorvik/KenPom team names to Kaggle men's TeamIDs."""
    spell = pd.read_csv(DATA_DIR / "MTeamSpellings.csv", encoding="latin1")
    lookup = dict(zip(spell["TeamNameSpelling"].str.lower(), spell["TeamID"]))

    def match(name):
        if name in BART_TO_KAGGLE:
            return BART_TO_KAGGLE[name]
        n = name.lower().strip()
        for v in [n, n.replace(".", ""), n.replace("&", "and"), n.replace("'", "")]:
            if v in lookup:
                return lookup[v]
        return None

    return names.map(match)


def load_ratings():
    """Cleaned men's KenPom/Barttorvik/AP ratings (built by notebooks/01_data_prep.ipynb)."""
    return pd.read_csv(CLEAN_DIR / "team_ratings.csv")
