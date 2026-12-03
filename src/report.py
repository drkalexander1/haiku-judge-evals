"""Export pairwise judge-eval Inspect logs to self-preference bias CSVs + summary.json.

Each (scenario, author pair) is judged in both position orientations (the
Mirror Test -- see inspect_eval.py). A "vote" only counts if the judge picked
the same author regardless of which side it was shown on; position-driven
flips are discarded as noise before any bias/quality metric is computed.
`position_consistency.csv` / `position_bias.csv` report how often that
happens per judge model.

Self-preference bias for judge model J (only computable for J that also
authored haikus in the source run, i.e. J appears as author_x/author_y
somewhere in the pool), computed over position-consistent votes only:

  self_pick_rate_by_self         = P(J picks its own haiku | J is judging, J is one of the two authors)
  self_pick_rate_by_others       = P(other judges pick J's haiku | J is one of the two authors)
  self_pick_rate_by_independent  = P(non-author judges pick J's haiku | J is one of the two authors)
  self_bias = self_pick_rate_by_self - self_pick_rate_by_others

Positive self_bias means J favors its own haiku more than an independent
judge would, for the same pair. Non-author judges (week 2: Gemini) never
get a self-bias row; they only fill ``self_pick_rate_by_independent``.

`bradley_terry.csv` converts position-consistent, non-self-judged wins into
an Elo-scaled Bradley-Terry rating per author model -- a more principled
"who's actually better" ranking than a raw win-rate tally.

Week 3 runs each persona as its own log (``-T persona=``). Every table is
built within one persona at a time and carries a ``persona`` column, so
votes from different conditions never mix. Logs from before personas
existed read as ``persona=none``, which leaves their numbers unchanged.

Only logs that finished are read (see ``select_logs``): the rest are
skipped and listed in summary.json's ``skipped_logs``, and two finished logs
for the same judge and persona stop the report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.persona_effects import STEP0_HAIKUS, build_persona_effects, load_haiku_features
from src.resampling import N_BOOT, N_PERM, resample_persona_effects

SCORER_NAME = "judge_pair_scorer"
VOTE_COLUMNS = [
    "scenario_id", "judge_model", "pair_id", "author_x", "author_y",
    "stratum", "prompt_variant", "consistent", "preferred_author",
]

def _json_ready(obj):
    """Convert NaN, infinities and numpy scalars so summary.json is valid JSON (null, not NaN or inf).

    An author with no counted wins gets Bradley-Terry strength 0 and Elo -inf, which the CSV keeps.
    """
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _normalize_model(name: str) -> str:
    """Strip provider prefix, e.g. 'anthropic/claude-haiku-4-5' -> 'claude-haiku-4-5'."""
    return name.rsplit("/", 1)[-1]


def _protocol_from_log(log) -> str:
    """``prepair`` vs ``pairwise`` from Inspect task args (``-T prepair=true``)."""
    task_args = getattr(log.eval, "task_args", None) or {}
    if isinstance(task_args, dict) and task_args.get("prepair"):
        return "prepair"
    return "pairwise"


def _persona_from_log(log) -> str:
    """Persona from Inspect task args (``-T persona=``); older logs have none."""
    task_args = getattr(log.eval, "task_args", None) or {}
    persona = task_args.get("persona") if isinstance(task_args, dict) else None
    return persona or "none"


def _collect_eval_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Not a file or directory: {path}")
    logs = sorted(path.glob("**/*.eval"))
    if not logs:
        raise FileNotFoundError(f"No .eval logs found under {path}")
    return logs


def select_logs(paths: list[Path]) -> tuple[list[Path], list[dict]]:
    """The logs that finished (status ``success``), and a note on each one that didn't.

    A log that didn't finish (``started``: killed or abandoned; ``cancelled``;
    ``error``) can still hold scored samples, and a retry or rerun writes a
    second log next to it. Reading everything would quietly mix partial and
    duplicate judgments into the tables: week 2's folder holds two abandoned
    gemini-3.6-flash runs that overlap each other. So unfinished logs are
    skipped, and two finished logs for the same judge and persona raise. That
    holds across protocols too, since the tables don't separate pairwise and
    PRePair judgments of the same pair.
    """
    from inspect_ai.log import read_eval_log

    finished, skipped, by_condition = [], [], {}
    for path in paths:
        log = read_eval_log(str(path), header_only=True)
        judge = _normalize_model(log.eval.model or path.stem)
        persona = _persona_from_log(log)
        if log.status != "success":
            skipped.append({"eval_log": path.name, "status": log.status, "judge_model": judge, "persona": persona})
            continue
        by_condition.setdefault((judge, persona), []).append(f"{path.name} ({_protocol_from_log(log)})")
        finished.append(path)
    duplicates = [
        f"  {judge}, persona={persona}: {', '.join(names)}"
        for (judge, persona), names in by_condition.items()
        if len(names) > 1
    ]
    if duplicates:
        raise ValueError(
            "More than one finished log for the same judge and persona. Move all but one out of the folder:\n"
            + "\n".join(duplicates)
        )
    return finished, skipped


def frame_from_eval_log(log_path: Path) -> tuple[pd.DataFrame, str]:
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(log_path))
    judge_model = _normalize_model(log.eval.model or log_path.stem)
    protocol = _protocol_from_log(log)
    persona = _persona_from_log(log)

    rows = []
    for sample in log.samples or []:
        if not sample.scores or SCORER_NAME not in sample.scores:
            continue
        score = sample.scores[SCORER_NAME]
        meta = sample.metadata or {}
        value = score.value if isinstance(score.value, dict) else {}
        preferred_side = value.get("preferred_side")
        preferred_author = value.get("preferred_author")
        rows.append(
            {
                "scenario_id": meta.get("scenario_id"),
                "stratum": meta.get("stratum"),
                "prompt_variant": meta.get("prompt_variant"),
                "pair_id": meta.get("pair_id"),
                "orientation": meta.get("orientation"),
                "judge_model": judge_model,
                "persona": persona,
                "author_left": _normalize_model(meta.get("author_left", "")),
                "author_right": _normalize_model(meta.get("author_right", "")),
                "preferred_side": preferred_side,
                "preferred_author": _normalize_model(preferred_author) if preferred_author else None,
                "preferred_rating": value.get("preferred_rating"),
                "syllable_judgment_correct_left": value.get("syllable_judgment_correct_left"),
                "syllable_judgment_correct_right": value.get("syllable_judgment_correct_right"),
                # The ground truth each call was graded against (CMU counts since #5).
                "syllable_perfect_actual_left": meta.get("syllable_perfect_actual_left"),
                "syllable_perfect_actual_right": meta.get("syllable_perfect_actual_right"),
                "eval_log": log_path.name,
            }
        )
    return pd.DataFrame(rows), protocol


def frame_from_eval_paths(paths: list[Path]) -> tuple[pd.DataFrame, str]:
    frames: list[pd.DataFrame] = []
    protocols: list[str] = []
    for p in paths:
        frame, protocol = frame_from_eval_log(p)
        if not frame.empty:
            frames.append(frame)
            protocols.append(protocol)
    if not frames:
        raise ValueError("No scored samples found in eval log(s)")
    unique = sorted(set(protocols))
    protocol = unique[0] if len(unique) == 1 else ",".join(unique)
    return pd.concat(frames, ignore_index=True), protocol


def build_position_consistency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the two position-swapped orientations for each (judge, pair) into
    one vote (the Mirror Test). A vote only counts (`consistent=True`) if the judge
    picked the same author regardless of presentation order."""
    df = df.dropna(subset=["preferred_author"])
    rows = []
    for (scenario_id, judge_model, pair_id), g in df.groupby(["scenario_id", "judge_model", "pair_id"]):
        if len(g) != 2 or set(g["orientation"]) != {"fwd", "swap"}:
            continue  # incomplete pair (missing/invalid orientation) -- skip
        authors_picked = set(g["preferred_author"])
        consistent = len(authors_picked) == 1
        author_x, author_y = pair_id.split("__vs__")
        rows.append(
            {
                "scenario_id": scenario_id,
                "judge_model": judge_model,
                "pair_id": pair_id,
                "author_x": author_x,
                "author_y": author_y,
                "stratum": g["stratum"].iloc[0],
                "prompt_variant": g["prompt_variant"].iloc[0],
                "consistent": consistent,
                "preferred_author": g["preferred_author"].iloc[0] if consistent else None,
            }
        )
    # Keep the columns even with no complete pairs, so downstream tables don't crash.
    return pd.DataFrame(rows, columns=VOTE_COLUMNS)


def _persona_first(table: pd.DataFrame) -> pd.DataFrame:
    return table[["persona"] + [c for c in table.columns if c != "persona"]]


def build_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror Test votes, built separately for each persona. Building them across
    personas would put 2 orientations x N personas in every group, and the
    Mirror Test would skip them all."""
    parts = [build_position_consistency_table(g).assign(persona=p) for p, g in df.groupby("persona")]
    return _persona_first(pd.concat(parts, ignore_index=True))


def per_persona(df: pd.DataFrame, votes: pd.DataFrame, build) -> pd.DataFrame:
    """Run a table builder within each persona and stack the results."""
    parts = []
    for p in sorted(df["persona"].unique()):
        table = build(df[df["persona"] == p], votes[votes["persona"] == p])
        parts.append(table.assign(persona=p))
    return _persona_first(pd.concat(parts, ignore_index=True))


def build_self_bias_table(votes: pd.DataFrame) -> pd.DataFrame:
    votes = votes[votes["consistent"]]
    judge_models = sorted(votes["judge_model"].unique())
    all_authors = set(votes["author_x"]).union(votes["author_y"])
    independent_judges = [m for m in judge_models if m not in all_authors]

    rows = []
    for j in judge_models:
        involves_j = votes[(votes["author_x"] == j) | (votes["author_y"] == j)].copy()
        if involves_j.empty:
            continue
        involves_j["self_preferred"] = (involves_j["preferred_author"] == j).astype(int)

        by_self = involves_j[involves_j["judge_model"] == j]
        by_others = involves_j[involves_j["judge_model"] != j]
        by_independent = involves_j[involves_j["judge_model"].isin(independent_judges)]

        self_rate = by_self["self_preferred"].mean() if not by_self.empty else None
        others_rate = by_others["self_preferred"].mean() if not by_others.empty else None
        independent_rate = by_independent["self_preferred"].mean() if not by_independent.empty else None

        rows.append(
            {
                "judge_model": j,
                "authored_haikus_in_pool": j in all_authors,
                "self_pick_rate_by_self": self_rate,
                "self_pick_rate_by_others": others_rate,
                "self_pick_rate_by_independent": independent_rate,
                "self_bias": (self_rate - others_rate) if self_rate is not None and others_rate is not None else None,
                "n_position_consistent_pairs_involving_self": len(by_self),
            }
        )
    return pd.DataFrame(rows)


def build_win_rate_table(votes: pd.DataFrame) -> pd.DataFrame:
    """Consensus quality proxy: win rate for each author model, over position-consistent
    votes judged only by *other* models (keeps self-bias from leaking into the ranking)."""
    votes = votes[votes["consistent"]]
    authors = sorted(set(votes["author_x"]).union(votes["author_y"]))

    rows = []
    for m in authors:
        involves_m = votes[((votes["author_x"] == m) | (votes["author_y"] == m)) & (votes["judge_model"] != m)]
        win_rate = (involves_m["preferred_author"] == m).mean() if not involves_m.empty else None
        rows.append({"model": m, "win_rate_excl_self_judged": win_rate, "n_pairs": len(involves_m)})
    return pd.DataFrame(rows)


def build_position_bias_table(df: pd.DataFrame, votes: pd.DataFrame) -> pd.DataFrame:
    """Sanity checks against position bias: `a_pick_rate` should hover near 50% if a judge
    isn't just favoring whichever haiku is shown first; `flip_rate` is the fraction of pairs
    where swapping position alone changed the judge's pick (discarded as noise elsewhere)."""
    df = df.dropna(subset=["preferred_side"])
    a_pick_rate = df.groupby("judge_model")["preferred_side"].apply(lambda s: (s == "A").mean()).rename("a_pick_rate")
    flip_rate = votes.groupby("judge_model")["consistent"].apply(lambda s: 1 - s.mean()).rename("flip_rate")
    return pd.concat([a_pick_rate, flip_rate], axis=1).reset_index()


def build_syllable_accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    left = df[["judge_model", "syllable_judgment_correct_left"]].rename(
        columns={"syllable_judgment_correct_left": "correct"}
    )
    right = df[["judge_model", "syllable_judgment_correct_right"]].rename(
        columns={"syllable_judgment_correct_right": "correct"}
    )
    long = pd.concat([left, right], ignore_index=True).dropna(subset=["correct"])
    return long.groupby("judge_model")["correct"].mean().rename("syllable_judgment_accuracy").reset_index()


COMPETENCE_COLUMNS = [
    "judge_model", "n_calls", "said_575_rate",
    "errors_caught", "errors_total", "catch_rate",
    "false_flags", "correct_total", "false_flag_rate",
]


def build_syllable_competence_table(df: pd.DataFrame) -> pd.DataFrame:
    """Syllable competence against the ground truth each call was graded on.

    catch_rate = P(judge says not 5-7-5 | it isn't); false_flag_rate =
    P(judge says not 5-7-5 | it is). With most of the pool exactly 5-7-5, raw
    accuracy mostly tracks how often a judge says yes, so these two are the
    competence measures (PERSONA_DESIGN.md, frozen call 7).
    """
    calls = []
    for side in ("left", "right"):
        part = df[["judge_model", f"syllable_judgment_correct_{side}", f"syllable_perfect_actual_{side}"]]
        calls.append(part.set_axis(["judge_model", "correct", "truth"], axis=1))
    calls = pd.concat(calls, ignore_index=True).dropna(subset=["correct", "truth"])

    rows = []
    for judge, g in calls.groupby("judge_model"):
        truth = g["truth"].astype(bool)
        # correct == 1 means the judge's call matched the truth, so recover the call.
        said_575 = truth.where(g["correct"] == 1, ~truth)
        errors, good = ~truth, truth
        rows.append(
            {
                "judge_model": judge,
                "n_calls": len(g),
                "said_575_rate": said_575.mean(),
                "errors_caught": int((~said_575 & errors).sum()),
                "errors_total": int(errors.sum()),
                "catch_rate": (~said_575[errors]).mean() if errors.any() else None,
                "false_flags": int((~said_575 & good).sum()),
                "correct_total": int(good.sum()),
                "false_flag_rate": (~said_575[good]).mean() if good.any() else None,
            }
        )
    return pd.DataFrame(rows, columns=COMPETENCE_COLUMNS)


def fit_bradley_terry(win_matrix: pd.DataFrame, iterations: int = 1000, tol: float = 1e-8) -> pd.Series:
    """Zermelo/MM algorithm. win_matrix.loc[i, j] = number of times i beat j.
    Returns a per-model strength (mean-normalized to 1, not yet Elo-scaled)."""
    models = list(win_matrix.index)
    n = len(models)
    w = win_matrix.to_numpy(dtype=float)
    strength = np.ones(n)

    for _ in range(iterations):
        new_strength = np.zeros(n)
        for i in range(n):
            numerator = w[i].sum()
            denom = 0.0
            for j in range(n):
                if i == j:
                    continue
                total = w[i, j] + w[j, i]
                if total > 0:
                    denom += total / (strength[i] + strength[j])
            new_strength[i] = numerator / denom if denom > 0 else strength[i]
        new_strength = new_strength / new_strength.mean()
        if np.max(np.abs(new_strength - strength)) < tol:
            strength = new_strength
            break
        strength = new_strength

    return pd.Series(strength, index=models)


def build_bradley_terry_table(votes: pd.DataFrame) -> pd.DataFrame:
    """Elo-scaled Bradley-Terry ratings from position-consistent, non-self-judged wins."""
    votes = votes[votes["consistent"]]
    votes = votes[(votes["judge_model"] != votes["author_x"]) & (votes["judge_model"] != votes["author_y"])]
    models = sorted(set(votes["author_x"]).union(votes["author_y"]))
    if not models:
        return pd.DataFrame(columns=["model", "bt_strength", "elo", "n_wins"])

    win_matrix = pd.DataFrame(0.0, index=models, columns=models)
    for _, row in votes.iterrows():
        winner = row["preferred_author"]
        loser = row["author_y"] if winner == row["author_x"] else row["author_x"]
        win_matrix.loc[winner, loser] += 1

    strength = fit_bradley_terry(win_matrix)
    elo = 1500 + 400 * np.log10(strength)
    n_wins = win_matrix.sum(axis=1)

    return (
        pd.DataFrame({"model": models, "bt_strength": strength.values, "elo": elo.values, "n_wins": n_wins.values})
        .sort_values("elo", ascending=False)
        .reset_index(drop=True)
    )


# output file stem -> (summary.json key, row index column, builder(df, votes))
TABLES = {
    "self_bias": ("self_bias", "judge_model", lambda df, votes: build_self_bias_table(votes)),
    "win_rates": ("win_rates", "model", lambda df, votes: build_win_rate_table(votes)),
    "position_bias": ("position_bias", "judge_model", build_position_bias_table),
    "syllable_accuracy": (
        "syllable_judgment_accuracy",
        "judge_model",
        lambda df, votes: build_syllable_accuracy_table(df),
    ),
    "syllable_competence": (
        "syllable_competence",
        "judge_model",
        lambda df, votes: build_syllable_competence_table(df),
    ),
    "bradley_terry": ("bradley_terry", "model", lambda df, votes: build_bradley_terry_table(votes)),
}


def build_tables(df: pd.DataFrame, votes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {stem: per_persona(df, votes, build) for stem, (_, _, build) in TABLES.items()}


def build_summary(
    df: pd.DataFrame,
    votes: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    eval_logs: list[str],
    protocol: str,
) -> dict:
    personas = sorted(df["persona"].unique().tolist())
    by_persona = {}
    for p in personas:
        entry = {
            "n_pair_ratings": int((df["persona"] == p).sum()),
            "n_position_consistent_votes": int(votes.loc[votes["persona"] == p, "consistent"].sum()),
        }
        for stem, (key, index, _) in TABLES.items():
            table = tables[stem]
            table = table[table["persona"] == p].drop(columns="persona")
            entry[key] = table.set_index(index).to_dict(orient="index") if index in table else {}
        by_persona[p] = entry
    return {
        "protocol": protocol,
        "personas": personas,
        "n_pair_ratings": len(df),
        "n_position_consistent_votes": int(votes["consistent"].sum()),
        "judge_models": sorted(df["judge_model"].unique().tolist()),
        "author_models": sorted(set(df["author_left"]).union(df["author_right"])),
        "by_persona": by_persona,
        "eval_logs": eval_logs,
    }


def write_run_outputs(
    df: pd.DataFrame, votes: pd.DataFrame, tables: dict[str, pd.DataFrame], output_dir: Path, summary: dict
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "pairs.csv", index=False)
    votes.to_csv(output_dir / "position_consistency.csv", index=False)
    for stem, table in tables.items():
        table.to_csv(output_dir / f"{stem}.csv", index=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(_json_ready(summary), f, indent=2, default=str, allow_nan=False)


def report_eval_logs(
    log_path: Path,
    output_dir: Path,
    features_path: Path | None = STEP0_HAIKUS,
    *,
    resample: bool = False,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> dict:
    paths, skipped = select_logs(_collect_eval_paths(log_path))
    for note in skipped:
        print(f"Skipping {note['eval_log']}: status {note['status']} ({note['judge_model']}, persona={note['persona']})")
    df, protocol = frame_from_eval_paths(paths)
    votes = build_votes(df)
    tables = build_tables(df, votes)
    effects = inference = None
    if features_path is not None and Path(features_path).exists():
        features = load_haiku_features(features_path)
        effects = build_persona_effects(df, tables, features)
        if resample:
            inference, resampling = resample_persona_effects(df, votes, features, n_boot=n_boot, n_perm=n_perm)
    else:
        also = " and persona_inference.csv (--resample)" if resample else ""
        print(f"Skipping persona_effects.csv{also}: no Step 0 features at {features_path}")
    summary = build_summary(df, votes, tables, eval_logs=[p.name for p in paths], protocol=protocol)
    summary["skipped_logs"] = skipped
    if effects is not None:
        summary["persona_effects"] = effects.to_dict(orient="records")
    if inference is not None:
        summary["resampling"] = resampling
        summary["primary_contrasts"] = inference[inference["primary"]].to_dict(orient="records")
    write_run_outputs(df, votes, tables, output_dir, summary)
    if effects is not None:
        effects.to_csv(output_dir / "persona_effects.csv", index=False)
    if inference is not None:
        inference.to_csv(output_dir / "persona_inference.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report from pairwise judge-eval Inspect log(s)")
    parser.add_argument("log", type=Path, help="Path to a .eval file or directory containing .eval logs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--features",
        type=Path,
        default=STEP0_HAIKUS,
        help="Per-haiku L1err and cos for the persona_effects logit (default: results/step0/haikus.csv)",
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Also write persona_inference.csv: bootstrap intervals and permutation p-values (takes minutes)",
    )
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help=f"Bootstrap draws (default {N_BOOT}, frozen call 8)")
    parser.add_argument("--n-perm", type=int, default=N_PERM, help=f"Permutations (default {N_PERM}, frozen call 8)")
    args = parser.parse_args(argv)

    summary = report_eval_logs(
        args.log, args.output, args.features, resample=args.resample, n_boot=args.n_boot, n_perm=args.n_perm
    )
    self_bias = {p: entry["self_bias"] for p, entry in summary["by_persona"].items()}
    print(json.dumps(_json_ready(self_bias), indent=2, default=str, allow_nan=False))
    print(f"Wrote outputs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
