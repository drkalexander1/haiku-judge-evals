"""Power simulation: how large a persona shift can the week-3 design detect?

PERSONA_DESIGN.md, frozen call 8. Each rep simulates one P0 run and one
persona run of a judge on the real layout (60 pairs x 2 orientations, real
L1err and cos from results/step0/haikus.csv), plants a known shift in
beta_form or beta_topic for the persona run, fits Firth to both, and checks
whether the shift is detected. The minimum detectable effect (MDE) is the
smallest planted shift detected in 80% of reps at two-sided alpha = 0.05.

Starting values (P0-like) are the Firth fit to each judge's week-1 picks
(results/frontier-judged/pairs.csv): same 60 pairs, same 3 judges, no persona.

The planned test is a permutation test with 10,000 permutations, which is
too slow to run in every rep. Each rep uses Firth's penalized
likelihood-ratio test (LRT) on the shift instead: P0 and persona rows go
into one Firth fit with design [X, persona * X], and the LRT tests the
persona * X column for the channel. Firth is invariant to
reparametrization, so that joint fit reproduces the two separate fits.

A Wald test on the shift, (b_persona - b_P0) / sqrt(se_P0^2 + se_persona^2),
is reported alongside (power_wald), because it fails exactly where the
formalist would land: once a planted form-up shift makes the persona run
separate, the Wald standard error grows faster than the shift and its power
stalls near 0.5 while the LRT's keeps climbing. --spot-check reruns a few
grid points with the real permutation test (fewer permutations and reps) on
the same simulated data, to confirm the LRT agrees with it.

The MDE is context for the writeup. It sets no cutoff: the predictions stay
signs only (call 4).

    python scripts/power_simulation.py               # LRT grid, about 15 minutes
    python scripts/power_simulation.py --spot-check  # plus the permutation check, about 15 more
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from firthmodels import FirthLogisticRegression
from scipy import stats
from scipy.special import expit

from src.inspect_eval import pair_dataset
from src.persona_effects import BETAS, choice_data, design, fit_firth, load_haiku_features

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "power"
WEEK1_PAIRS = ROOT / "results" / "frontier-judged" / "pairs.csv"

SEED = 20261023
REPS = 1000
POWER = 0.8
ALPHA = 0.05
N_PRIMARY = 9  # Holm's strictest step for the smallest of the primary 9 is ALPHA / 9
GRIDS = {
    "beta_form": np.round(np.arange(-3.0, 4.0001, 0.25), 2),
    "beta_topic": np.round(np.arange(-16.0, 16.0001, 1.0), 2),
}
SPOT_CHECK_JUDGE = "claude-sonnet-4-6"
SPOT_CHECK_REPS = 100
SPOT_CHECK_PERMUTATIONS = 1000


def layout() -> pd.DataFrame:
    """The 120 judgments every judge makes under each condition, with the logit's predictors."""
    rows = pd.DataFrame(
        [
            {key: s.metadata[key] for key in ("scenario_id", "pair_id", "orientation", "author_left", "author_right")}
            for s in pair_dataset()
        ]
    ).assign(preferred_side="A")
    return choice_data(rows, load_haiku_features())


def week1_baselines() -> dict[str, np.ndarray]:
    picks = choice_data(pd.read_csv(WEEK1_PAIRS), load_haiku_features())
    return {judge: fit_firth(*design(g)).params for judge, g in picks.groupby("judge_model")}


def simulate_picks(u: np.ndarray, X: np.ndarray, b: np.ndarray, k: int | None = None, shift: float = 0.0) -> np.ndarray:
    """Picks (1 = A) for each rep's uniforms, with `shift` added to beta k."""
    b = b.copy()
    if k is not None:
        b[k] += shift
    return (u < expit(X @ b)).astype(float)


def wald_z(fit0, fit1, k: int) -> float:
    if fit0 is None or fit1 is None:
        return np.nan
    return (fit1.params[k] - fit0.params[k]) / np.hypot(fit0.bse[k], fit1.bse[k])


def lrt_p(y0: np.ndarray, y1: np.ndarray, joint_X: np.ndarray, k: int) -> float:
    """Penalized LRT p for the shift in beta k, from one Firth fit of P0 and persona rows together."""
    y = np.concatenate([y0, y1])
    if len(np.unique(y)) < 2:
        return np.nan
    column = len(BETAS) + k  # persona * X column for beta k
    return float(FirthLogisticRegression(fit_intercept=False).fit(joint_X, y).lrt(column).lrt_pvalues_[column])


def mde(curve: pd.DataFrame, column: str, direction: int) -> float:
    """Smallest |shift| in one direction whose power reaches POWER, interpolated between grid points."""
    side = curve[np.sign(curve["shift"]) == direction].assign(size=lambda c: c["shift"].abs()).sort_values("size")
    side = pd.concat([curve[curve["shift"] == 0].assign(size=0.0), side])
    above = np.flatnonzero(side[column].to_numpy() >= POWER)
    if not len(above):
        return np.nan
    i = above[0]
    if i == 0:
        return 0.0
    (s0, p0), (s1, p1) = side[["size", column]].to_numpy()[i - 1 : i + 1]
    return float(s0 + (POWER - p0) * (s1 - s0) / (p1 - p0))


def permutation_p(y0: np.ndarray, y1: np.ndarray, X: np.ndarray, pairs: np.ndarray, k: int, rng) -> float:
    """Call 8's test: swap the P0 and persona labels of a whole pair, |shift| as the statistic."""
    labels = np.unique(pairs)
    y = np.concatenate([y0, y1])
    XX = np.vstack([X, X])
    rows = [np.flatnonzero(pairs == p) for p in labels]
    blocks = rows + [r + len(y0) for r in rows]  # block i: pair i under P0; block i + n: under the persona

    def shift(p0_blocks, persona_blocks):
        r0 = np.concatenate([blocks[b] for b in p0_blocks])
        r1 = np.concatenate([blocks[b] for b in persona_blocks])
        return abs(fit_firth(y[r1], XX[r1]).params[k] - fit_firth(y[r0], XX[r0]).params[k])

    n = len(labels)
    result = stats.permutation_test(
        (np.arange(n), np.arange(n) + n), shift, permutation_type="samples", alternative="greater",
        n_resamples=SPOT_CHECK_PERMUTATIONS, vectorized=False, rng=rng,
    )
    return float(result.pvalue)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spot-check", action="store_true", help="also run the permutation-test spot check")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    started = time.perf_counter()

    base = layout()
    _, X = design(base)
    joint_X = np.vstack([np.hstack([X, 0 * X]), np.hstack([X, X])])
    n = len(base)
    rng = np.random.default_rng(SEED)
    z_raw, z_holm = stats.norm.ppf(1 - ALPHA / 2), stats.norm.ppf(1 - ALPHA / N_PRIMARY / 2)
    baselines = week1_baselines()

    curves, uniforms = [], {}
    for judge, b in baselines.items():
        # Common random numbers: every grid point reuses the same uniforms, so curves are smooth.
        u0, u1 = uniforms[judge] = rng.random((REPS, n)), rng.random((REPS, n))
        y0 = simulate_picks(u0, X, b)
        fits0 = [fit_firth(y, X) for y in y0]
        for channel, grid in GRIDS.items():
            k = BETAS.index(channel)
            for shift in grid:
                y1 = simulate_picks(u1, X, b, k, shift)
                p = np.array([lrt_p(a, c, joint_X, k) for a, c in zip(y0, y1)])
                z = np.array([wald_z(f0, fit_firth(c, X), k) for f0, c in zip(fits0, y1)])
                curves.append({
                    "judge_model": judge, "channel": channel, "shift": float(shift),
                    "power": float(np.mean(p < ALPHA)),
                    "power_at_holm_floor": float(np.mean(p < ALPHA / N_PRIMARY)),
                    "power_wald": float(np.mean(np.abs(z) > z_raw)),
                    "failed_fits": int(np.isnan(p).sum() + np.isnan(z).sum()),
                })
        print(f"{judge}: done ({time.perf_counter() - started:.0f} s)")
    curves = pd.DataFrame(curves)

    mdes = []
    for (judge, channel), curve in curves.groupby(["judge_model", "channel"], sort=False):
        k = BETAS.index(channel)
        for direction, name in ((1, "up"), (-1, "down")):
            mdes.append({
                "judge_model": judge, "channel": channel, "direction": name,
                "baseline": float(baselines[judge][k]),
                "mde": mde(curve, "power", direction),
                "mde_at_holm_floor": mde(curve, "power_at_holm_floor", direction),
            })
    mdes = pd.DataFrame(mdes)

    # P3 predicts beta_form down toward 0. Power if the persona erases form completely:
    imagist = []
    for judge, b in baselines.items():
        curve = curves[(curves.judge_model == judge) & (curves.channel == "beta_form")]
        target = -float(b[BETAS.index("beta_form")])
        imagist.append({"judge_model": judge, "shift_to_zero": target,
                        "power": float(np.interp(target, curve["shift"], curve["power"]))})

    at_zero = curves[curves["shift"] == 0]
    summary = {
        "seed": SEED, "reps": REPS, "power": POWER, "alpha": ALPHA,
        "holm_floor_alpha": ALPHA / N_PRIMARY,
        "test": "Firth penalized LRT on the shift (joint fit, design [X, persona * X]); Wald on the shift in power_wald",
        "baselines_week1_firth": {j: dict(zip(BETAS, map(float, b))) for j, b in baselines.items()},
        "false_positive_rate_at_zero_shift": {
            f"{r.judge_model} {r.channel}": round(r.power, 3) for r in at_zero.itertuples()
        },
        "mde": mdes.round(2).to_dict(orient="records"),
        "imagist_erases_form": imagist,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUT / "power_curves.csv", index=False)
    mdes.to_csv(OUT / "mde.csv", index=False)

    if args.spot_check:
        spot_rng = np.random.default_rng(SEED + 1)
        judge_mde = mdes[mdes.judge_model == SPOT_CHECK_JUDGE].set_index(["channel", "direction"])["mde"]

        def grid_point(channel: str, direction: int) -> float:
            """The grid shift nearest the MDE in that direction (the grid's end if power never reaches 80%)."""
            grid = GRIDS[channel]
            size = judge_mde[channel, "up" if direction > 0 else "down"]
            target = direction * (np.abs(grid).max() if np.isnan(size) else size)
            return float(grid[np.abs(grid - target).argmin()])

        points = [("beta_form", 0.0), ("beta_form", grid_point("beta_form", 1)),
                  ("beta_form", grid_point("beta_form", -1)), ("beta_topic", grid_point("beta_topic", 1))]
        pairs = (base["scenario_id"] + "|" + base["pair_id"]).to_numpy()
        b = baselines[SPOT_CHECK_JUDGE]
        u0, u1 = (u[:SPOT_CHECK_REPS] for u in uniforms[SPOT_CHECK_JUDGE])
        spot = []
        for channel, shift in points:
            k = BETAS.index(channel)
            y0, y1 = simulate_picks(u0, X, b), simulate_picks(u1, X, b, k, shift)
            lrt, wald, perm = [], [], []
            for r in range(SPOT_CHECK_REPS):
                lrt.append(lrt_p(y0[r], y1[r], joint_X, k) < ALPHA)
                wald.append(abs(wald_z(fit_firth(y0[r], X), fit_firth(y1[r], X), k)) > z_raw)
                perm.append(permutation_p(y0[r], y1[r], X, pairs, k, spot_rng) < ALPHA)
            lrt, wald, perm = map(np.array, (lrt, wald, perm))
            spot.append({"judge_model": SPOT_CHECK_JUDGE, "channel": channel, "shift": shift,
                         "reps": SPOT_CHECK_REPS, "permutations": SPOT_CHECK_PERMUTATIONS,
                         "power_lrt": float(lrt.mean()), "power_wald": float(wald.mean()),
                         "power_permutation": float(perm.mean()),
                         "lrt_agrees_with_permutation": float(np.mean(lrt == perm))})
            print(f"spot check {channel} {shift:+}: lrt {lrt.mean():.2f}, wald {wald.mean():.2f},"
                  f" permutation {perm.mean():.2f} ({time.perf_counter() - started:.0f} s)")
        pd.DataFrame(spot).to_csv(OUT / "spot_check.csv", index=False)
        summary["spot_check"] = spot

    summary["runtime_seconds"] = round(time.perf_counter() - started)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("false_positive_rate_at_zero_shift", "imagist_erases_form")}, indent=2))
    print(mdes.round(2).to_string(index=False))
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
