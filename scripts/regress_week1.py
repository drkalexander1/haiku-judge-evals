"""Week-1 regression (Dan's method on #4): feed the published week-1 pairs.csv
through the current table builders and diff against the published CSVs and
summary.json. Exits 1 on any difference.

The week-1 .eval logs are gone, so this checks everything downstream of
frame_from_eval_log. It also checks that persona_effects on week 1 gives the
Firth baselines the power simulation started from.

    python scripts/regress_week1.py
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

from src import report
from src.persona_effects import build_persona_effects, load_haiku_features

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "frontier-judged"

df = pd.read_csv(RUN / "pairs.csv")
df["persona"] = "none"
# Week 1 was graded against the old syllable counter, and the logs that held that
# truth are gone. Leave the truth columns empty: syllable_competence comes out
# empty (week 1 never published it), and syllable_accuracy uses only the stored
# correct flags.
df["syllable_perfect_actual_left"] = float("nan")
df["syllable_perfect_actual_right"] = float("nan")

votes = report.build_votes(df)
tables = report.build_tables(df, votes)
summary = report.build_summary(
    df, votes, tables, eval_logs=sorted(df["eval_log"].unique()), protocol="pairwise"
)

problems = []


def read_published(stem):
    # The default C parser can be off by one ulp; round_trip reads floats exactly as written.
    return pd.read_csv(RUN / f"{stem}.csv", float_precision="round_trip")


def compare(name, new, old):
    extra = [c for c in new.columns if c not in old.columns]
    missing = [c for c in old.columns if c not in new.columns]
    new = new[[c for c in old.columns if c in new.columns]]
    if missing:
        problems.append(f"{name}: columns missing from new output: {missing}")
    if new.shape != old.shape:
        problems.append(f"{name}: shape {new.shape} vs published {old.shape}")
        return
    try:
        pd.testing.assert_frame_equal(
            new.reset_index(drop=True), old.reset_index(drop=True), check_dtype=False, check_exact=True
        )
        status = "identical"
    except AssertionError as e:
        status = "DIFFERS"
        problems.append(f"{name}: {e}")
    note = f" (new-only columns: {extra})" if extra else ""
    print(f"{name:22s} {status}, {len(new)} rows{note}")


compare("position_consistency", votes.drop(columns="persona"), read_published("position_consistency"))
for stem in ("self_bias", "win_rates", "position_bias", "syllable_accuracy", "bradley_terry"):
    compare(stem, tables[stem].drop(columns="persona"), read_published(stem))
print(f"{'syllable_competence':22s} {len(tables['syllable_competence'])} rows (no truth column in week 1, as expected)")


# summary.json changed shape (tables moved under by_persona.<p>), so compare the numbers.
def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    else:
        yield prefix, obj


old_summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
new_summary = json.loads(json.dumps(report._json_ready(summary), default=str))
new_flat = dict(flatten(new_summary))
n_checked = 0
for key, old_value in flatten(old_summary):
    top = key.split(".")[0]
    if top == "eval_logs":
        continue
    new_key = key if top in ("n_pair_ratings", "n_position_consistent_votes", "judge_models", "author_models") else f"by_persona.none.{key}"
    new_value = new_flat.get(new_key, "<missing>")
    same = (
        math.isclose(new_value, old_value, rel_tol=0, abs_tol=0)
        if isinstance(old_value, float) and isinstance(new_value, (int, float))
        else new_value == old_value
    )
    n_checked += 1
    if not same:
        problems.append(f"summary {key}: new {new_value!r} vs published {old_value!r}")
print(f"{'summary.json':22s} {n_checked} published values checked")
if sorted(old_summary["eval_logs"]) != new_summary["eval_logs"]:
    problems.append("summary eval_logs differ")

# Bonus: the persona_effects P0 row on week 1 should equal the power sim's Firth baselines.
effects = build_persona_effects(df, tables, load_haiku_features())
power = json.loads((ROOT / "results" / "power" / "summary.json").read_text(encoding="utf-8"))["baselines_week1_firth"]
print("\npersona_effects on week 1 (persona none) vs power-sim baselines:")
for _, row in effects.iterrows():
    base = power[row["judge_model"]]
    print(f"  {row['judge_model']:18s} " + "  ".join(
        f"{b}={row[b]:+.4f} (power {base[b]:+.4f})" for b in ("beta0", "beta_form", "beta_topic")
    ) + f"  separated={row['plain_separated']}")

print("\nPROBLEMS:" if problems else "\nAll published week-1 numbers reproduced exactly.")
for p in problems:
    print(" ", p)
sys.exit(1 if problems else 0)
