import numpy as np
import pandas as pd

ESPN_POINTS = {"R1": 10, "R2": 20, "R3": 40, "R4": 80, "R5": 160, "R6": 320}


def slot_order(slots):
    """Play-in slots first, then rounds 1-6."""
    return sorted(slots["Slot"], key=lambda s: (s[:2] if s.startswith("R") else "R0", s))


def prob_matrix(preds, team_ids):
    """P[i, j] = probability team_ids[i] beats team_ids[j], from Kaggle-format predictions."""
    idx = {t: i for i, t in enumerate(team_ids)}
    p = np.full((len(team_ids), len(team_ids)), 0.5)
    ids = preds["ID"].str.split("_", expand=True).astype(int)
    keep = ids[1].isin(idx) & ids[2].isin(idx)
    i = ids.loc[keep, 1].map(idx).values
    j = ids.loc[keep, 2].map(idx).values
    p[i, j] = preds.loc[keep, "Pred"].values
    p[j, i] = 1 - preds.loc[keep, "Pred"].values
    return p


def simulate(slots, seeds, p, team_ids, n_sims=10000, seed=2026):
    """Play the bracket n_sims times. Returns {slot: array of winner team indexes}."""
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(team_ids)}
    winners = {row.Seed: np.full(n_sims, idx[row.TeamID]) for row in seeds.itertuples()}
    lookup = slots.set_index("Slot")
    for slot in slot_order(slots):
        a, b = winners[lookup.at[slot, "StrongSeed"]], winners[lookup.at[slot, "WeakSeed"]]
        winners[slot] = np.where(rng.random(n_sims) < p[a, b], a, b)
    return winners


def advancement(winners, team_ids):
    """Share of simulations in which each team wins a game in each round."""
    out = pd.DataFrame({"TeamID": team_ids})
    for r in ESPN_POINTS:
        counts = np.zeros(len(team_ids))
        for slot, w in winners.items():
            if slot.startswith(r):
                counts += np.bincount(w, minlength=len(team_ids))
        out[r] = counts / len(next(iter(winners.values())))
    return out


def pick_bracket(slots, seeds, p, team_ids):
    """Pick the model's favorite in every game."""
    idx = {t: i for i, t in enumerate(team_ids)}
    picks = {row.Seed: idx[row.TeamID] for row in seeds.itertuples()}
    lookup = slots.set_index("Slot")
    rows = []
    for slot in slot_order(slots):
        a, b = picks[lookup.at[slot, "StrongSeed"]], picks[lookup.at[slot, "WeakSeed"]]
        picks[slot] = a if p[a, b] >= 0.5 else b
        rows.append({"Slot": slot, "Pick": team_ids[picks[slot]], "Opponent": team_ids[b if picks[slot] == a else a],
                     "WinProb": max(p[a, b], 1 - p[a, b])})
    return pd.DataFrame(rows)


def expected_points(picks, winners):
    """Expected ESPN points of a bracket under the model's own simulations."""
    total = 0
    for row in picks.itertuples():
        r = row.Slot[:2]
        if r in ESPN_POINTS:
            total += ESPN_POINTS[r] * np.mean(winners[row.Slot] == row.PickIdx)
    return total


def slot_win_probs(winners, n_teams):
    """P(team wins slot) for every slot, from the simulations."""
    n_sims = len(next(iter(winners.values())))
    return {slot: np.bincount(w, minlength=n_teams) / n_sims for slot, w in winners.items()}


def region_tables(slots, seeds, team_ids, probs, forced=None):
    """For each regional final slot: {team: (best expected points in that region if this team wins it, picks)}.
    Dynamic programming over the bracket tree, using expected ESPN points = points x P(pick wins game).
    forced: {slot: team index} picks that must be made (e.g. chosen first-round upsets)."""
    forced = forced or {}
    idx = {t: i for i, t in enumerate(team_ids)}
    children = slots.set_index("Slot")[["StrongSeed", "WeakSeed"]].to_dict("index")
    leaves = {row.Seed: idx[row.TeamID] for row in seeds.itertuples()}
    memo = {}

    def best(node):
        if node in leaves:
            return {leaves[node]: (0.0, {})}
        if node in memo:
            return memo[node]
        a, b = best(children[node]["StrongSeed"]), best(children[node]["WeakSeed"])
        pts = ESPN_POINTS.get(node[:2], 1e-6)  # First Four: no points, so just favor the likelier team
        out = {}
        for mine, other in [(a, b), (b, a)]:
            other_best = max(other.values(), key=lambda v: v[0])
            for team, (score, picks) in mine.items():
                total = score + other_best[0] + pts * probs[node][team]
                out[team] = (total, {**picks, **other_best[1], node: team})
        if node in forced:
            out = {forced[node]: out[forced[node]]}
        memo[node] = out
        return out

    return {s: best(s) for s in slots["Slot"] if s.startswith("R4")}


def rank_brackets(slots, seeds, team_ids, probs, allow_final4=None, allow_champion=None,
                  max_one_seeds=4, top_per_region=6, n=25, forced=None):
    """Best brackets by expected ESPN points, one per distinct Final Four + champion combination,
    subject to rules on which teams may reach the Final Four or win the title."""
    lookup = slots.set_index("Slot")
    tables = region_tables(slots, seeds, team_ids, probs, forced)
    seed_num = {np.searchsorted(team_ids, r.TeamID): int(r.Seed[1:3]) for r in seeds.itertuples()}
    allow_final4 = allow_final4 or (lambda t: True)
    allow_champion = allow_champion or (lambda t: True)

    options = {}
    for region, table in tables.items():
        ok = sorted(((v[0], t) for t, v in table.items() if allow_final4(t)), reverse=True)[:top_per_region]
        options[region] = [t for _, t in ok]

    semis = [s for s in lookup.index if s.startswith("R5")]
    brackets = []
    for combo in __import__("itertools").product(*[options[r] for r in tables]):
        final4 = dict(zip(tables, combo))
        if sum(seed_num[t] == 1 for t in combo) > max_one_seeds:
            continue
        base = sum(tables[r][t][0] for r, t in final4.items())
        pairs = [(final4[lookup.at[s, "StrongSeed"]], final4[lookup.at[s, "WeakSeed"]]) for s in semis]
        for f1 in pairs[0]:
            for f2 in pairs[1]:
                for champ in (f1, f2):
                    if not allow_champion(champ):
                        continue
                    score = (base + ESPN_POINTS["R5"] * (probs[semis[0]][f1] + probs[semis[1]][f2])
                             + ESPN_POINTS["R6"] * probs["R6CH"][champ])
                    brackets.append((score, final4, (f1, f2), champ))
    brackets.sort(key=lambda b: -b[0])

    out, seen = [], set()
    for score, final4, (f1, f2), champ in brackets:
        key = (frozenset(final4.values()), champ)
        if key in seen:
            continue
        seen.add(key)
        if len(out) == n:
            break
        picks = {}
        for r, t in final4.items():
            picks.update(tables[r][t][1])
        picks.update({semis[0]: f1, semis[1]: f2, "R6CH": champ})
        out.append({"ExpectedPoints": score, "Picks": picks})
    return out
