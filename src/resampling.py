"""Bootstrap intervals and permutation p-values for the persona effects
(PERSONA_DESIGN.md, frozen call 8).

Every draw works at the level of the 60 pairs (scenario + author pair). A
pair's fwd and swap judgments always move together, for every judge and
condition at once:

- pair bootstrap: draw the 60 pairs with replacement. The same draws give the
  betas, the shifts vs P0 and the guardrail deltas.
- scenario bootstrap: draw the 20 scenarios (3 pairs each) instead, as the
  sensitivity check. ci_disagree flags a shift or beta whose 95% interval
  excludes 0 under one bootstrap and not the other.
- permutation, each persona vs P0: flip a coin per pair and swap that pair's
  P0 and persona judgments, the same coins for every judge. Two-sided:
  p = (#draws with |delta| >= |observed| + 1) / (draws + 1).

A draw is a weight per pair (how many times it was drawn, or which side of
the swap it lands on), so nothing is copied. The Firth fit takes the weights
directly (the same fit as duplicating rows), and each guardrail is a ratio of
per-pair sums. That also keeps report.py's Mirror Test from merging two copies
of a pair into one vote. With every weight 1, the estimates are exactly
persona_effects.csv's.

Draws where a quantity is undefined are left out and counted in the
*_nan_draws and perm_draws_used columns: a fit with all picks on one side, or
a scenario draw with no form-gap pair (no beta_form, so no fit) or no off-form
haiku (no catch_rate). summary.json counts how every Firth fit ended.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from firthmodels import FirthLogisticRegression
from statsmodels.stats.multitest import multipletests

from src.persona_effects import BETAS, GUARDRAILS, SELF_BIAS_PARTS, choice_data, design

SEED = 20261027
N_BOOT = 2000
N_PERM = 10000
CI_LEVEL = 95

LEVELS = BETAS + list(GUARDRAILS) + list(SELF_BIAS_PARTS)
# The primary contrasts and their predicted signs, for each judge that authored
# haikus in the pool: 3 x 3 = 9 (frozen calls 4 and 8). Holm runs over these only.
PRIMARY = {
    ("formalist", "delta_beta_form"): +1,
    ("imagist", "delta_beta_form"): -1,
    ("literalist", "delta_beta_topic"): +1,
}
# Per-pair (numerator, denominator) sums behind the guardrails.
PARTS = ("a_pick", "consistent", "by_self", "by_others", "caught", "false_flag")

COLUMNS = [
    "judge_model", "persona", "quantity", "estimate",
    "pair_ci_low", "pair_ci_high", "scenario_ci_low", "scenario_ci_high", "ci_disagree",
    "p_perm", "primary", "predicted_sign", "sign_hit", "p_holm",
    "pair_nan_draws", "scenario_nan_draws", "perm_draws_used",
]


@dataclass
class Cell:
    """One judge x persona: the logit's rows and the guardrails' per-pair sums."""

    y: np.ndarray
    X: np.ndarray
    pair: np.ndarray  # pair index of each logit row
    sums: dict[str, tuple[np.ndarray, np.ndarray]]  # part -> (numerator, denominator) per pair


def _pair_index(frame: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    return frame[["scenario_id", "pair_id"]].merge(pairs, how="left")["i"].to_numpy()


def build_cells(df: pd.DataFrame, votes: pd.DataFrame, features: pd.DataFrame):
    """Cells keyed by (judge, persona), plus each pair's scenario index."""
    pairs = df[["scenario_id", "pair_id"]].drop_duplicates().sort_values(["scenario_id", "pair_id"])
    pairs = pairs.reset_index(drop=True).assign(i=lambda t: t.index)
    n_pairs = len(pairs)
    scenario_of_pair = pd.factorize(pairs["scenario_id"], sort=True)[0]

    def per_pair(index, values=None):
        values = np.ones(len(index)) if values is None else np.asarray(values, dtype=float)
        return np.bincount(index, weights=values, minlength=n_pairs)

    d = choice_data(df, features)
    d_pair = _pair_index(d, pairs)
    v_pair = _pair_index(votes, pairs)
    consistent = votes["consistent"].astype(bool).to_numpy()

    calls = []
    for side in ("left", "right"):
        part = df[["judge_model", "persona", "scenario_id", "pair_id",
                   f"syllable_judgment_correct_{side}", f"syllable_perfect_actual_{side}"]]
        calls.append(part.set_axis(["judge_model", "persona", "scenario_id", "pair_id", "correct", "truth"], axis=1))
    calls = pd.concat(calls, ignore_index=True).dropna(subset=["correct", "truth"])
    c_pair = _pair_index(calls, pairs)
    truth = calls["truth"].astype(bool).to_numpy()
    said_575 = np.where(calls["correct"].to_numpy() == 1, truth, ~truth)  # as report.py recovers it

    cells = {}
    for (judge, persona), _ in df.groupby(["judge_model", "persona"]):
        rows = ((d["judge_model"] == judge) & (d["persona"] == persona)).to_numpy()
        y, X = design(d[rows])
        mine = ((votes["judge_model"] == judge) & (votes["persona"] == persona)).to_numpy()
        involves = ((votes["persona"] == persona) & ((votes["author_x"] == judge) | (votes["author_y"] == judge))).to_numpy()
        picked_judge = (votes["preferred_author"] == judge).to_numpy()
        by_self = involves & consistent & mine
        by_others = involves & consistent & (votes["judge_model"] != judge).to_numpy()
        cell_calls = ((calls["judge_model"] == judge) & (calls["persona"] == persona)).to_numpy()
        t, s, cp = truth[cell_calls], said_575[cell_calls], c_pair[cell_calls]
        cells[(judge, persona)] = Cell(
            y=y,
            X=X,
            pair=d_pair[rows],
            sums={
                "a_pick": (per_pair(d_pair[rows], y), per_pair(d_pair[rows])),
                "consistent": (per_pair(v_pair[mine], consistent[mine]), per_pair(v_pair[mine])),
                "by_self": (per_pair(v_pair[by_self], picked_judge[by_self]), per_pair(v_pair[by_self])),
                "by_others": (per_pair(v_pair[by_others], picked_judge[by_others]), per_pair(v_pair[by_others])),
                "caught": (per_pair(cp, ~s & ~t), per_pair(cp, ~t)),
                "false_flag": (per_pair(cp, ~s & t), per_pair(cp, t)),
            },
        )
    return cells, scenario_of_pair


def _rate(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _guardrails(sums: dict) -> dict:
    by_self = _rate(*sums["by_self"])
    # report.py gives a judge no self-bias row unless it has a consistent vote.
    by_others = np.where(sums["consistent"][0] > 0, _rate(*sums["by_others"]), np.nan)
    return {
        "catch_rate": _rate(*sums["caught"]),
        "false_flag_rate": _rate(*sums["false_flag"]),
        "a_pick_rate": _rate(*sums["a_pick"]),
        "flip_rate": 1 - _rate(*sums["consistent"]),
        "self_bias": by_self - by_others,
        "self_pick_rate_by_self": by_self,
        "self_pick_rate_by_others": by_others,
    }


def _firth(y, X, w) -> tuple[np.ndarray | float, str]:
    """Weighted Firth betas, or NaN when the weighted picks are all on one side."""
    if len(np.unique(y[w > 0])) < 2:
        return np.nan, "one outcome"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = FirthLogisticRegression(fit_intercept=False).fit(X, y, sample_weight=w)
        except (ValueError, np.linalg.LinAlgError):
            return np.nan, "failed"
    return fit.coef_, "ok" if fit.converged_ else "not converged"


def _evaluate(group: list[tuple[Cell, np.ndarray]], fits: Counter) -> dict[str, np.ndarray]:
    """Every level quantity for each draw. group is the judgments that make up
    one condition, as (cell, pair weights of shape draws x pairs) pieces: one
    piece for a bootstrap, the P0 and persona cells for a permutation."""
    sums = {
        part: tuple(sum(W @ cell.sums[part][i] for cell, W in group) for i in (0, 1))
        for part in PARTS
    }
    values = _guardrails(sums)
    y = np.concatenate([cell.y for cell, _ in group])
    X = np.vstack([cell.X for cell, _ in group])
    n_draws = len(group[0][1])
    betas = np.full((n_draws, len(BETAS)), np.nan)
    for b in range(n_draws):
        w = np.concatenate([W[b, cell.pair] for cell, W in group])
        betas[b], status = _firth(y, X, w)
        fits[status] += 1
    values.update(zip(BETAS, betas.T))
    return values


def _with_deltas(levels: dict) -> dict:
    """(judge, persona, quantity) -> values, adding delta_* vs the same judge's P0."""
    out = {}
    for (judge, persona), values in levels.items():
        out.update({(judge, persona, q): v for q, v in values.items()})
        if persona != "none" and (judge, "none") in levels:
            base = levels[(judge, "none")]
            out.update({(judge, persona, f"delta_{q}"): values[q] - base[q] for q in LEVELS})
    return out


def _interval(draws: np.ndarray) -> tuple[float, float, int]:
    ok = draws[~np.isnan(draws)]
    if not len(ok):
        return np.nan, np.nan, len(draws)
    tail = (100 - CI_LEVEL) / 2
    low, high = np.percentile(ok, [tail, 100 - tail])
    return low, high, len(draws) - len(ok)


def _p_two_sided(observed: float, null: np.ndarray) -> tuple[float, int]:
    null = null[~np.isnan(null)]
    if np.isnan(observed) or not len(null):
        return np.nan, len(null)
    # As in scipy.stats.permutation_test: a draw within rounding of |observed| counts.
    tol = 100 * np.finfo(float).eps * abs(observed)
    return (np.sum(np.abs(null) >= abs(observed) - tol) + 1) / (len(null) + 1), len(null)


def _excludes_zero(low: float, high: float) -> bool:
    return bool(low > 0 or high < 0)


def resample_persona_effects(
    df: pd.DataFrame,
    votes: pd.DataFrame,
    features: pd.DataFrame,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
    log=print,
) -> tuple[pd.DataFrame, dict]:
    """Long table, one row per judge x persona x quantity, plus run metadata."""
    start = time.perf_counter()
    cells, scenario_of_pair = build_cells(df, votes, features)
    n_pairs, n_scenarios = len(scenario_of_pair), int(scenario_of_pair.max()) + 1
    pair_rng, scenario_rng, perm_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    fits = {"pair_bootstrap": Counter(), "scenario_bootstrap": Counter(), "permutation": Counter()}

    observed = _with_deltas({key: _evaluate([(cell, np.ones((1, n_pairs)))], Counter()) for key, cell in cells.items()})
    observed = {key: float(v[0]) for key, v in observed.items()}

    log(f"pair bootstrap: {n_boot} draws x {len(cells)} cells")
    W = pair_rng.multinomial(n_pairs, np.full(n_pairs, 1 / n_pairs), size=n_boot).astype(float)
    pair_draws = _with_deltas({key: _evaluate([(cell, W)], fits["pair_bootstrap"]) for key, cell in cells.items()})

    log(f"scenario bootstrap: {n_boot} draws x {len(cells)} cells")
    counts = scenario_rng.multinomial(n_scenarios, np.full(n_scenarios, 1 / n_scenarios), size=n_boot)
    W = counts[:, scenario_of_pair].astype(float)
    scenario_draws = _with_deltas({key: _evaluate([(cell, W)], fits["scenario_bootstrap"]) for key, cell in cells.items()})

    contrasts = [(j, p) for (j, p) in cells if p != "none" and (j, "none") in cells]
    log(f"permutation: {n_perm} draws x {len(contrasts)} persona-vs-P0 contrasts")
    S = perm_rng.integers(0, 2, size=(n_perm, n_pairs)).astype(float)  # 1 = swap this pair
    null = {}
    for judge, persona in contrasts:
        p0, persona_cell = cells[(judge, "none")], cells[(judge, persona)]
        as_p0 = _evaluate([(p0, 1 - S), (persona_cell, S)], fits["permutation"])
        as_persona = _evaluate([(p0, S), (persona_cell, 1 - S)], fits["permutation"])
        null.update({(judge, persona, f"delta_{q}"): as_persona[q] - as_p0[q] for q in LEVELS})

    authors = set(df["author_left"]).union(df["author_right"])
    rows = []
    for key, estimate in observed.items():
        judge, persona, quantity = key
        pair_low, pair_high, pair_nan = _interval(pair_draws[key])
        scen_low, scen_high, scen_nan = _interval(scenario_draws[key])
        p_perm, used = _p_two_sided(estimate, null[key]) if key in null else (np.nan, 0)
        predicted = PRIMARY.get((persona, quantity)) if judge in authors else None
        # 0 means "no effect" only for a shift or a beta, not for a rate's level.
        tested = quantity.startswith("delta_") or quantity in BETAS
        both = tested and not np.isnan([pair_low, pair_high, scen_low, scen_high]).any()
        rows.append({
            "judge_model": judge,
            "persona": persona,
            "quantity": quantity,
            "estimate": estimate,
            "pair_ci_low": pair_low,
            "pair_ci_high": pair_high,
            "scenario_ci_low": scen_low,
            "scenario_ci_high": scen_high,
            "ci_disagree": _excludes_zero(pair_low, pair_high) != _excludes_zero(scen_low, scen_high) if both else None,
            "p_perm": p_perm,
            "primary": predicted is not None,
            "predicted_sign": predicted,
            "sign_hit": bool(np.sign(estimate) == predicted) if predicted is not None and not np.isnan(estimate) else None,
            "p_holm": np.nan,
            "pair_nan_draws": pair_nan,
            "scenario_nan_draws": scen_nan,
            "perm_draws_used": used if key in null else None,
        })
    table = pd.DataFrame(rows, columns=COLUMNS)

    primary = table["primary"] & table["p_perm"].notna()
    if primary.any():
        table.loc[primary, "p_holm"] = multipletests(table.loc[primary, "p_perm"], method="holm")[1]

    meta = {
        "seed": seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "ci_level": CI_LEVEL,
        "n_pairs": n_pairs,
        "n_scenarios": n_scenarios,
        "n_primary": int(table["primary"].sum()),
        "firth_fits": {kind: dict(c) for kind, c in fits.items()},
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    return table, meta
