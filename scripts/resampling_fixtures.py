"""Test data for the resampling checks, built from week 1's real judgments.

week1_frame() is the 360 published week-1 judgments
(results/frontier-judged/pairs.csv) as persona=none, with the CMU truth
columns joined from data/haikus_to_judge.jsonl. Week 1's syllable calls were
graded against the old counter, so the correct flags don't match that truth.
That's fine for testing the code, but don't read competence numbers off it.

synthetic_frame() is a full-size week-3 frame for testing the code (not the
models): week 1 as P0, four personas made by re-drawing some of the picks and
syllable calls, a 4th judge that authored nothing (like Gemini), and a few
missing judgments and calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import PERSONAS

ROOT = Path(__file__).resolve().parent.parent
WEEK1_PAIRS = ROOT / "results" / "frontier-judged" / "pairs.csv"
HAIKUS = ROOT / "data" / "haikus_to_judge.jsonl"
INDEPENDENT = "gemini-3.5-flash-lite"


def week1_frame() -> pd.DataFrame:
    df = pd.read_csv(WEEK1_PAIRS).assign(persona="none")
    truth = pd.read_json(HAIKUS, lines=True).set_index(["scenario_id", "author_model"])["syllable_perfect_actual"]
    for side in ("left", "right"):
        df[f"syllable_perfect_actual_{side}"] = [
            bool(truth[(s, a)]) for s, a in zip(df["scenario_id"], df[f"author_{side}"])
        ]
    return df


def synthetic_frame(seed: int = 7, flip: float = 0.35, missing: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = week1_frame().drop(columns="persona")
    gem = base[base["judge_model"] == "gpt-4o-mini"].assign(judge_model=INDEPENDENT)
    gem["preferred_side"] = np.where(rng.random(len(gem)) < 0.5, "A", "B")
    base = pd.concat([base, gem], ignore_index=True)

    parts = []
    for persona in PERSONAS:
        d = base.assign(persona=persona)
        if persona != "none":
            f = rng.random(len(d)) < flip
            d.loc[f, "preferred_side"] = d.loc[f, "preferred_side"].map({"A": "B", "B": "A"})
            for side in ("left", "right"):
                c = rng.random(len(d)) < 0.2
                col = f"syllable_judgment_correct_{side}"
                d.loc[c, col] = 1 - d.loc[c, col]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["preferred_author"] = np.where(df["preferred_side"] == "A", df["author_left"], df["author_right"])
    gone = rng.random(len(df)) < missing
    df.loc[gone, ["preferred_side", "preferred_author", "preferred_rating"]] = np.nan
    for side in ("left", "right"):
        df.loc[rng.random(len(df)) < missing, f"syllable_judgment_correct_{side}"] = np.nan
    return df
