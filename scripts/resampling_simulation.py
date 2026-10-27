"""Coverage, size and power of the persona-effect intervals and p-values
(src/resampling.py, PERSONA_DESIGN.md frozen call 8), on simulated runs.

Each rep simulates one P0 run and one persona run of a judge on the real
layout (week 1's 120 Sonnet judgments: 60 pairs x 2 orientations), from
Sonnet's week-1 Firth betas (results/power/summary.json), with a known shift
in beta_form for the persona. Then it runs resample_persona_effects end to
end and records, for each delta beta, its estimate, whether the pair and
scenario 95% intervals cover the true shift (and which side they miss on),
and p_perm.

- shift 0: about 5% of p-values should fall at or below .05, and each
  interval should cover 0 about 95% of the time
- shift -1.75: the power sim's permutation spot check found power 0.72 there
  (results/power/spot_check.csv), and the intervals should cover -1.75

The bootstraps use call 8's 2,000 draws. The permutation uses 1,000 draws
instead of 10,000, which is plenty for a rejection rate at .05. Every rep
gets its own seed from SEED, so the results don't depend on the number of
workers. Writes results/resampling/ (reps.csv, summary.json).

results/resampling/size_check/ is a second, larger no-shift run with its own
seed, for the p-values only (10 bootstrap draws, so ignore its intervals).

    python scripts/resampling_simulation.py    # about 30 minutes on 8 cores
    python scripts/resampling_simulation.py --shifts 0 --reps 2000 --n-boot 10 --seed 1 --out results/resampling/size_check
"""

from __future__ import annotations

import os

# One BLAS thread per worker process: the matrices are tiny, and 8 processes
# x 8 threads would only fight over the cores.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from resampling_fixtures import week1_frame  # noqa: E402
from src.persona_effects import BETAS, choice_data, design, load_haiku_features  # noqa: E402
from src.report import build_votes  # noqa: E402
from src.resampling import N_BOOT, resample_persona_effects  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "resampling"
SEED = 20261027
REPS = 500
N_PERM = 1000
JUDGE = "claude-sonnet-4-6"
SHIFTS = (0.0, -1.75)  # planted shift in beta_form; beta0 and beta_topic stay put
QUANTITIES = [f"delta_{b}" for b in BETAS]

FEATURES = load_haiku_features()
TEMPLATE = week1_frame().query("judge_model == @JUDGE").drop(columns="persona").reset_index(drop=True)
_, X = design(choice_data(TEMPLATE.assign(persona="none", preferred_side="A"), FEATURES))
BASELINE = json.loads((ROOT / "results" / "power" / "summary.json").read_text(encoding="utf-8"))
BETA = np.array([BASELINE["baselines_week1_firth"][JUDGE][b] for b in BETAS])


def run_rep(task: tuple) -> list[dict]:
    rep, shift, seed, n_boot, n_perm = task
    sim_seed, engine_seed = seed.spawn(2)
    rng = np.random.default_rng(sim_seed)
    runs = []
    for persona, beta in (("none", BETA), ("formalist", BETA + np.array([0.0, shift, 0.0]))):
        picked_a = rng.random(len(X)) < 1 / (1 + np.exp(-X @ beta))
        run = TEMPLATE.assign(persona=persona, preferred_side=np.where(picked_a, "A", "B"))
        run["preferred_author"] = np.where(picked_a, run["author_left"], run["author_right"])
        runs.append(run)
    df = pd.concat(runs, ignore_index=True)
    table, _ = resample_persona_effects(
        df, build_votes(df), FEATURES, n_boot=n_boot, n_perm=n_perm,
        seed=int(engine_seed.generate_state(1)[0]), log=lambda *_: None,
    )
    rows = table[(table["persona"] == "formalist") & table["quantity"].isin(QUANTITIES)]
    keep = ["quantity", "estimate", "pair_ci_low", "pair_ci_high", "scenario_ci_low", "scenario_ci_high", "p_perm"]
    return [{"rep": rep, "shift": shift, **r} for r in rows[keep].to_dict(orient="records")]


def summarize(reps: pd.DataFrame) -> list[dict]:
    out = []
    for (shift, quantity), g in reps.groupby(["shift", "quantity"], sort=False):
        truth = shift if quantity == "delta_beta_form" else 0.0
        row = {"shift": shift, "quantity": quantity, "truth": truth, "reps": len(g),
               "mean_estimate": round(g["estimate"].mean(), 3)}
        for kind in ("pair", "scenario"):
            low, high = g[f"{kind}_ci_low"], g[f"{kind}_ci_high"]
            row[f"{kind}_coverage"] = round(((low <= truth) & (truth <= high)).mean(), 3)
            row[f"{kind}_misses_below"] = int((high < truth).sum())  # whole interval below the truth
            row[f"{kind}_misses_above"] = int((low > truth).sum())
        row["p_at_or_below_05"] = round((g["p_perm"] <= 0.05).mean(), 3)
        row["p_at_or_below_10"] = round((g["p_perm"] <= 0.10).mean(), 3)
        row["p_mean"] = round(g["p_perm"].mean(), 3)
        out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps", type=int, default=REPS, help=f"reps per shift (default {REPS})")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--shifts", type=float, nargs="+", default=list(SHIFTS))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    start = time.perf_counter()
    seeds = np.random.SeedSequence(args.seed).spawn(len(args.shifts) * args.reps)
    tasks = [
        (rep, shift, seeds[i * args.reps + rep], args.n_boot, args.n_perm)
        for i, shift in enumerate(args.shifts)
        for rep in range(args.reps)
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for done, result in enumerate(pool.map(run_rep, tasks), start=1):
            rows.extend(result)
            if done % 100 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} reps, {time.perf_counter() - start:.0f} s", flush=True)

    reps = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    reps.to_csv(args.out / "reps.csv", index=False)
    summary = {
        "seed": args.seed,
        "judge": JUDGE,
        "baseline_betas": dict(zip(BETAS, BETA.round(4).tolist())),
        "reps_per_shift": args.reps,
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "results": summarize(reps),
        "runtime_seconds": round(time.perf_counter() - start),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary["results"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
