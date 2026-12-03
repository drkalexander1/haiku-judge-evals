"""Reproduce the published week-1 and week-2 results with the current report code.

Each published run goes through the current table builders, and every CSV
and every summary.json number is diffed against what was published. Exits 1
on any difference.

- week 1 (results/frontier-judged): its .eval logs are gone, so this starts
  from the published pairs.csv (Dan's method on #4) and checks everything
  downstream of frame_from_eval_log. It also checks that persona_effects on
  week 1 gives the Firth baselines the power simulation started from.
- week 2 (results/week-2, PRePair): starts from the .eval logs, so it also
  checks frame_from_eval_log against the published pairs.csv. logs/ is
  gitignored, so the logs aren't in the repo: Dan attached them to #7
  (haiku-judge-week-2-logs.zip), and unzipping that into logs/ gives
  logs/week-2/. Only the 4 logs that the published summary.json lists are
  read. The zip's other 2 are unfinished gemini-3.6-flash runs, and this
  also checks that report.select_logs skips them on its own.

    python scripts/regress_published.py            # both weeks
    python scripts/regress_published.py --week 2 --logs logs/week-2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from src import report
from src.persona_effects import BETAS, build_persona_effects, load_haiku_features

ROOT = Path(__file__).resolve().parent.parent
WEEK1 = ROOT / "results" / "frontier-judged"
WEEK2 = ROOT / "results" / "week-2"
WEEK2_LOGS = ROOT / "logs" / "week-2"
TABLE_STEMS = ("self_bias", "win_rates", "position_bias", "syllable_accuracy", "bradley_terry")
# summary.json keys that stayed at the top level; the tables moved under by_persona.<p>
TOP_LEVEL = ("protocol", "n_pair_ratings", "n_position_consistent_votes", "judge_models", "author_models")


def read_published(run: Path, stem: str) -> pd.DataFrame:
    # The default C parser can be off by one ulp; round_trip reads floats exactly as written.
    return pd.read_csv(run / f"{stem}.csv", float_precision="round_trip")


def compare_frame(problems: list[str], name: str, new: pd.DataFrame, old: pd.DataFrame) -> None:
    extra = [c for c in new.columns if c not in old.columns]
    missing = [c for c in old.columns if c not in new.columns]
    new = new[[c for c in old.columns if c in new.columns]]
    if missing:
        problems.append(f"{name}: columns missing from the new output: {missing}")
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
    note = f" (new-only columns: {', '.join(extra)})" if extra else ""
    print(f"  {name:22s} {status}, {len(new)} rows{note}")


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    else:
        yield prefix, obj


def compare_run(run: Path, df: pd.DataFrame, protocol: str, eval_logs: list[str], from_logs: bool):
    problems: list[str] = []
    votes = report.build_votes(df)
    tables = report.build_tables(df, votes)
    summary = report.build_summary(df, votes, tables, eval_logs=eval_logs, protocol=protocol)

    if from_logs:
        compare_frame(problems, "pairs", df.drop(columns="persona"), read_published(run, "pairs"))
    compare_frame(problems, "position_consistency", votes.drop(columns="persona"), read_published(run, "position_consistency"))
    for stem in TABLE_STEMS:
        compare_frame(problems, stem, tables[stem].drop(columns="persona"), read_published(run, stem))

    old = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    new = dict(flatten(json.loads(json.dumps(report._json_ready(summary), default=str))))
    checked = 0
    for key, old_value in flatten(old):
        top = key.split(".")[0]
        if top == "eval_logs":
            continue
        new_value = new.get(key if top in TOP_LEVEL else f"by_persona.none.{key}", "<missing>")
        same = (
            math.isclose(new_value, old_value, rel_tol=0, abs_tol=0)
            if isinstance(old_value, float) and isinstance(new_value, (int, float))
            else new_value == old_value
        )
        checked += 1
        if not same:
            problems.append(f"summary {key}: new {new_value!r} vs published {old_value!r}")
    if sorted(old["eval_logs"]) != sorted(eval_logs):
        problems.append("summary eval_logs differ")
    print(f"  {'summary.json':22s} {checked} published values checked")
    return problems, tables


def week1() -> list[str]:
    print(f"week 1, from {WEEK1.relative_to(ROOT).as_posix()}/pairs.csv")
    df = pd.read_csv(WEEK1 / "pairs.csv").assign(persona="none")
    # The logs that held week 1's syllable truth are gone. With the truth columns
    # empty, syllable_competence comes out empty (week 1 never published it), and
    # syllable_accuracy uses only the stored correct flags.
    df["syllable_perfect_actual_left"] = float("nan")
    df["syllable_perfect_actual_right"] = float("nan")
    problems, tables = compare_run(WEEK1, df, "pairwise", sorted(df["eval_log"].unique()), from_logs=False)

    effects = build_persona_effects(df, tables, load_haiku_features()).set_index("judge_model")
    power = json.loads((ROOT / "results" / "power" / "summary.json").read_text(encoding="utf-8"))
    differ = [
        judge for judge, base in power["baselines_week1_firth"].items()
        if any(abs(effects.loc[judge, b] - base[b]) > 1e-12 for b in BETAS)
    ]
    problems += [f"persona_effects betas for {judge} differ from the power sim's baselines" for judge in differ]
    print(f"  {'persona_effects':22s} P0 betas {'DIFFER from' if differ else 'equal'} the power sim's baselines")
    return problems


def week2(logs: Path) -> list[str] | None:
    print(f"week 2, from the .eval logs in {logs.as_posix()}")
    listed = json.loads((WEEK2 / "summary.json").read_text(encoding="utf-8"))["eval_logs"]
    paths = [logs / name for name in listed]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        print(f"  SKIPPED: {len(absent)} of the {len(listed)} published logs aren't in {logs} (see this script's docstring)")
        return None
    df, protocol = report.frame_from_eval_paths(paths)
    problems = compare_run(WEEK2, df, protocol, [p.name for p in paths], from_logs=True)[0]

    # report.py's own log selection should land on the same logs from the whole folder.
    finished, skipped = report.select_logs(report._collect_eval_paths(logs))
    kept = sorted(p.name for p in finished)
    if kept != sorted(listed):
        problems.append(f"select_logs keeps {kept}, not the published logs")
    statuses = ", ".join(f"{s['judge_model']} {s['status']}" for s in skipped) or "none"
    print(f"  {'select_logs':22s} keeps the {len(kept)} published logs {'' if kept == sorted(listed) else 'NOT '}"
          f"and skips {len(skipped)} ({statuses})")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--week", type=int, choices=(1, 2), help="check one week only (default: both)")
    parser.add_argument("--logs", type=Path, default=WEEK2_LOGS, help="folder with the week-2 .eval logs")
    args = parser.parse_args()

    results = {}
    if args.week in (None, 1):
        results["week 1"] = week1()
    if args.week in (None, 2):
        results["week 2"] = week2(args.logs)

    failed = False
    print()
    for week, problems in results.items():
        if problems is None:
            print(f"{week}: not checked")
            failed |= args.week == 2
        elif problems:
            failed = True
            print(f"{week}: DIFFERS")
            for p in problems:
                print(f"  {p}")
        else:
            print(f"{week}: every published number reproduced exactly")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
