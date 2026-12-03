"""Checks that src/resampling.py computes what report.py computes.

1. With every weight 1, the engine reproduces build_persona_effects exactly
   (betas, guardrails, self-bias parts and deltas), on week 1, on the
   synthetic 5-persona frame (scripts/resampling_fixtures.py) and on
   logs/trial-1 if it's there.
2. One pair-bootstrap draw, one scenario-bootstrap draw and one permutation
   draw each equal report.py + build_persona_effects run on that draw written
   out as rows: pairs really copied (under new scenario ids, so the Mirror
   Test keeps copies apart), P0 and persona labels really swapped.
3. scipy agrees within Monte Carlo error: stats.permutation_test on two
   deltas and stats.bootstrap's percentile interval on a level and a delta,
   each with its own random draws.

Exits 1 if a check in 1-2 differs or a p-value in 3 is more than 3 SE off.

    python scripts/check_resampling.py    # about 40 seconds
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from resampling_fixtures import synthetic_frame, week1_frame
from src import report
from src import resampling as rs
from src.persona_effects import build_persona_effects, load_haiku_features

ROOT = Path(__file__).resolve().parent.parent
TRIAL_LOGS = ROOT / "logs" / "trial-1"
FEATURES = load_haiku_features()
SCIPY_DRAWS = 2000
failures: list[str] = []


def effects_long(df: pd.DataFrame, features: pd.DataFrame = FEATURES) -> pd.Series:
    """build_persona_effects as (judge, persona, quantity) -> value."""
    votes = report.build_votes(df)
    effects = build_persona_effects(df, report.build_tables(df, votes), features)
    cols = rs.LEVELS + [f"delta_{q}" for q in rs.LEVELS]
    long = effects.melt(id_vars=["judge_model", "persona"], value_vars=cols, var_name="quantity", value_name="value")
    long = long[~((long["persona"] == "none") & long["quantity"].str.startswith("delta_"))]
    return long.set_index(["judge_model", "persona", "quantity"])["value"]


def compare(label: str, engine: dict, ref: pd.Series) -> None:
    eng = pd.Series(engine)
    eng.index.names = ref.index.names
    uncovered = int(ref[ref.index.difference(eng.index)].notna().sum())
    ref = ref.reindex(eng.index)
    both_nan = eng.isna() & ref.isna()
    one_nan = eng.isna() ^ ref.isna()
    diff = (eng - ref).abs()[~both_nan & ~one_nan]
    worst = diff.max() if len(diff) else 0.0
    ok = not one_nan.any() and not uncovered and worst < 1e-9
    print(f"{label:40s} {'OK' if ok else 'MISMATCH'}: {len(eng)} values ({int(both_nan.sum())} NaN in both), "
          f"max |diff| {worst:.1e}")
    if not ok:
        failures.append(label)
        print(pd.DataFrame({"engine": eng, "report": ref})[one_nan | ((eng - ref).abs() > 1e-9)].head(20))
        if uncovered:
            print(f"  {uncovered} report values have no engine value")


def engine_at(df: pd.DataFrame, weights: np.ndarray) -> dict:
    """Every engine value for one draw: pair weights, shape (1, pairs)."""
    cells, _ = rs.build_cells(df, report.build_votes(df), FEATURES)
    levels = {k: rs._evaluate([(c, weights)], Counter()) for k, c in cells.items()}
    return {k: float(v[0]) for k, v in rs._with_deltas(levels).items()}


def materialize(df: pd.DataFrame, pairs: pd.DataFrame, counts: np.ndarray):
    """Copy pair i counts[i] times. Each copy gets a new scenario_id (with
    matching features), so report.py's Mirror Test sees copies as separate pairs."""
    keyed = df.merge(pairs.assign(i=pairs.index), on=["scenario_id", "pair_id"])
    rows, feats = [], []
    for c in range(int(counts.max())):
        chosen = keyed[counts[keyed["i"].to_numpy()] > c].drop(columns="i")
        rows.append(chosen.assign(scenario_id=chosen["scenario_id"] + f"#{c}"))
        feats.append(FEATURES.assign(scenario_id=FEATURES["scenario_id"] + f"#{c}"))
    return pd.concat(rows, ignore_index=True), pd.concat(feats, ignore_index=True)


def main() -> int:
    print("1. every weight 1")
    synth = synthetic_frame()
    frames = [("week 1", week1_frame()), ("synthetic", synth)]
    if TRIAL_LOGS.exists():
        frames.append(("logs/trial-1", report.frame_from_eval_paths(report._collect_eval_paths(TRIAL_LOGS))[0]))
    for label, df in frames:
        n_pairs = len(df[["scenario_id", "pair_id"]].drop_duplicates())
        compare(f"  {label}", engine_at(df, np.ones((1, n_pairs))), effects_long(df))

    print("2. one draw, written out as rows (synthetic frame)")
    pairs = synth[["scenario_id", "pair_id"]].drop_duplicates().sort_values(["scenario_id", "pair_id"])
    pairs = pairs.reset_index(drop=True)
    scenario_of_pair = pd.factorize(pairs["scenario_id"], sort=True)[0]
    rng = np.random.default_rng(11)

    counts = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs))).astype(float)
    compare("  pair bootstrap vs copied rows", engine_at(synth, counts[None, :]),
            effects_long(*materialize(synth, pairs, counts)))

    counts = rng.multinomial(20, np.full(20, 1 / 20))[scenario_of_pair].astype(float)
    compare("  scenario bootstrap vs copied rows", engine_at(synth, counts[None, :]),
            effects_long(*materialize(synth, pairs, counts)))

    # Swap the P0 and formalist labels of the pairs where s = 1, for every judge.
    s = rng.integers(0, 2, len(pairs)).astype(float)[None, :]
    cells, _ = rs.build_cells(synth, report.build_votes(synth), FEATURES)
    engine = {}
    for judge in sorted(synth["judge_model"].unique()):
        p0, fm = cells[(judge, "none")], cells[(judge, "formalist")]
        as_p0 = rs._evaluate([(p0, 1 - s), (fm, s)], Counter())
        as_fm = rs._evaluate([(p0, s), (fm, 1 - s)], Counter())
        engine.update({(judge, "formalist", f"delta_{q}"): float(as_fm[q][0] - as_p0[q][0]) for q in rs.LEVELS})
    keyed = synth.merge(pairs.assign(i=pairs.index), on=["scenario_id", "pair_id"])
    swap = (s[0, keyed["i"].to_numpy()] == 1) & keyed["persona"].isin(["none", "formalist"]).to_numpy()
    keyed.loc[swap, "persona"] = keyed.loc[swap, "persona"].map({"none": "formalist", "formalist": "none"})
    ref = effects_long(keyed.drop(columns="i"))
    ref = ref[(ref.index.get_level_values("persona") == "formalist")
              & ref.index.get_level_values("quantity").str.startswith("delta_")]
    compare("  permutation vs relabeled rows", engine, ref)

    print(f"3. scipy, {SCIPY_DRAWS} draws each (Sonnet, formalist vs P0, synthetic frame)")
    p0, fm = cells[("claude-sonnet-4-6", "none")], cells[("claude-sonnet-4-6", "formalist")]
    K = len(pairs)

    def null(q, S):
        as_p0 = rs._evaluate([(p0, 1 - S), (fm, S)], Counter())
        as_fm = rs._evaluate([(p0, S), (fm, 1 - S)], Counter())
        return as_fm[q] - as_p0[q]

    for q in ("beta_form", "flip_rate"):
        observed = float(null(q, np.zeros((1, K)))[0])
        ours, _ = rs._p_two_sided(observed, null(q, np.random.default_rng(5).integers(0, 2, (SCIPY_DRAWS, K)).astype(float)))
        theirs = stats.permutation_test(
            (np.arange(K), np.arange(K) + K),  # x[i] >= K: pair i's P0 slot holds its persona judgments
            lambda x, y: abs(float(null(q, (x >= K).astype(float)[None, :])[0])),
            permutation_type="samples", vectorized=False, n_resamples=SCIPY_DRAWS, alternative="greater",
            rng=np.random.default_rng(6),
        ).pvalue
        se = np.sqrt(2 * ours * (1 - ours) / SCIPY_DRAWS)
        off = abs(ours - theirs) / se if se else 0.0
        print(f"  p_perm delta_{q:12s} ours {ours:.4f}, scipy {theirs:.4f} ({off:.1f} SE apart)")
        if off > 3:
            failures.append(f"p_perm delta_{q}")

    W = np.random.default_rng(8).multinomial(K, np.full(K, 1 / K), size=SCIPY_DRAWS).astype(float)
    for q, kind in (("beta_form", "level"), ("a_pick_rate", "delta")):
        def value(weights):
            level = rs._evaluate([(p0, weights)], Counter())[q]
            return level if kind == "level" else rs._evaluate([(fm, weights)], Counter())[q] - level

        low, high, _ = rs._interval(value(W))
        ci = stats.bootstrap(
            (np.arange(K),), lambda i: value(np.bincount(i, minlength=K).astype(float)[None, :])[0],
            vectorized=False, n_resamples=SCIPY_DRAWS, method="percentile", rng=np.random.default_rng(9),
        ).confidence_interval
        width = high - low
        print(f"  95% CI {kind} {q:12s} ours [{low:+.3f}, {high:+.3f}], scipy [{ci.low:+.3f}, {ci.high:+.3f}] "
              f"(ends {abs(low - ci.low) / width:.0%} and {abs(high - ci.high) / width:.0%} of the width apart)")

    print("\nFAILED: " + ", ".join(failures) if failures else "\nAll checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
