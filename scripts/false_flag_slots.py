"""Count where the judges' syllable false flags land: on the haiku they picked, or the one they rejected.

A false flag is a judge calling a haiku "not 5-7-5" when the CMU count says it
is: a row side of pairs.csv where syllable_perfect_actual is true and
syllable_judgment_correct is 0. The judge prompt asks for the pick before the
two syllable judgments, so this counts how often a flag lands on the haiku the
judge had already rejected (RESULTS-week-3.md, Section 4). It's outside the
week-3 analysis plan, so there are no intervals or p-values.

It reads only pairs.csv, which needs the syllable_perfect_actual_left/right
columns. Week 3 has them; the week-1 and week-2 pairs.csv predate them, so
the script exits 2 on those. When syllable_competence.csv sits next to it,
the false-flag totals are checked against that table, and the script exits 1
on a mismatch.

    python scripts/false_flag_slots.py                  # results/week-3
    python scripts/false_flag_slots.py results/<run>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = ROOT / "results" / "week-3"
PERSONA_ORDER = ["none", "placebo", "formalist", "imagist", "literalist"]
SIDES = (("left", "A", "B"), ("right", "B", "A"))  # pairs.csv side, its slot, the other slot
COUNTS = ["correct_calls", "false_flags", "on_rejected", "in_slot_A", "in_slot_B"]


def flag_rows(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per call on a CMU 5-7-5 haiku, with whether it was a false flag and where it landed."""
    rows = []
    for side, slot, other in SIDES:
        calls = pairs[pairs[f"syllable_perfect_actual_{side}"].eq(True) & pairs[f"syllable_judgment_correct_{side}"].notna()]
        flagged = calls[f"syllable_judgment_correct_{side}"] == 0
        rows.append(pd.DataFrame({
            "judge_model": calls["judge_model"],
            "persona": calls["persona"],
            "correct_calls": 1,
            "false_flags": flagged.astype(int),
            "on_rejected": (flagged & (calls["preferred_side"] == other)).astype(int),
            "in_slot_A": (flagged & (slot == "A")).astype(int),
            "in_slot_B": (flagged & (slot == "B")).astype(int),
        }))
    return pd.concat(rows, ignore_index=True)


def tally(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = rows.groupby(keys, observed=True)[COUNTS].sum()
    out["share_on_rejected"] = (out["on_rejected"] / out["false_flags"]).round(3)
    return out


def check_against_competence(cells: pd.DataFrame, path: Path) -> list[str]:
    """Differences between this count and syllable_competence.csv (false_flags, correct_total)."""
    comp = pd.read_csv(path).set_index(["judge_model", "persona"])
    mine = cells.reset_index().astype({"persona": str}).set_index(["judge_model", "persona"])
    problems = []
    for key, row in comp.iterrows():
        if key not in mine.index:
            if row["false_flags"] or row["correct_total"]:
                problems.append(f"{key}: missing here, competence table has {row['false_flags']}/{row['correct_total']}")
            continue
        got = mine.loc[key]
        if (got["false_flags"], got["correct_calls"]) != (row["false_flags"], row["correct_total"]):
            problems.append(f"{key}: {got['false_flags']}/{got['correct_calls']} here, "
                            f"{row['false_flags']}/{row['correct_total']} in the competence table")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN, help="results folder with pairs.csv")
    args = parser.parse_args()

    pairs = pd.read_csv(args.run / "pairs.csv")
    truth = [f"syllable_perfect_actual_{side}" for side, _, _ in SIDES]
    missing = [c for c in truth if c not in pairs.columns]
    if missing:
        print(f"{args.run / 'pairs.csv'} has no {', '.join(missing)}: it predates the CMU truth columns.")
        return 2
    if "persona" not in pairs.columns:
        pairs["persona"] = "none"
    extra = sorted(set(pairs["persona"]) - set(PERSONA_ORDER))
    pairs["persona"] = pd.Categorical(pairs["persona"], PERSONA_ORDER + extra)

    rows = flag_rows(pairs)
    cells = tally(rows, ["judge_model", "persona"])
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print("False flags by judge x persona: calls on CMU 5-7-5 haikus, false flags, and how many landed on the rejected haiku\n")
        print(cells.to_string())
        print("\nBy judge\n")
        print(tally(rows, ["judge_model"]).to_string())
        print("\nBy persona, all judges\n")
        print(tally(rows, ["persona"]).to_string())
    total = rows[COUNTS].sum()
    print(f"\nAll: {total['on_rejected']} of {total['false_flags']} false flags "
          f"({total['on_rejected'] / total['false_flags']:.1%}) landed on the haiku the judge didn't pick.")

    competence = args.run / "syllable_competence.csv"
    if competence.exists():
        problems = check_against_competence(cells, competence)
        if problems:
            print("\nMISMATCH with syllable_competence.csv:\n  " + "\n  ".join(problems))
            return 1
        print("Totals match syllable_competence.csv (false_flags and correct_total in every cell).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
