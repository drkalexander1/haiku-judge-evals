"""Revealed-preference weights per judge x persona, the week-3 primary measure.

For every judgment, with Haiku A as shown first:

    P(pick A) = sigmoid(beta0 + beta_form * (L1err_B - L1err_A) + beta_topic * (cos_A - cos_B))

beta_form > 0 means the judge favors the haiku closer to 5-7-5, and
beta_topic > 0 the one closer in meaning to its subject. beta0 is position
bias: the log-odds of picking A when the two haikus tie on both channels.
Each haiku's L1err and cos come from results/step0/haikus.csv, the values
Step 0 checked. Every judgment counts, both orientations, with no Mirror Test
filter (PERSONA_DESIGN.md, "Revealed-preference weights").

persona_effects.csv adds each persona's shift vs P0 (persona=none) for the
same judge, on the betas and on the guardrails.

Point estimates only for now. Intervals, p-values and the handling of
separated fits are waiting on Daniel's answers on #4.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.schema import PERSONAS, ROOT

STEP0_HAIKUS = ROOT / "results" / "step0" / "haikus.csv"

# guardrail column in persona_effects.csv -> (report table, column in that table)
GUARDRAILS = {
    "catch_rate": ("syllable_competence", "catch_rate"),
    "false_flag_rate": ("syllable_competence", "false_flag_rate"),
    "a_pick_rate": ("position_bias", "a_pick_rate"),
    "flip_rate": ("position_bias", "flip_rate"),
    "self_bias": ("self_bias", "self_bias"),
}
BETAS = ["beta0", "beta_form", "beta_topic"]


def load_haiku_features(path=STEP0_HAIKUS) -> pd.DataFrame:
    return pd.read_csv(path)[["scenario_id", "author_model", "L1err", "cos"]]


def choice_data(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """One row per valid judgment, with the logit's outcome and predictors."""
    d = df.dropna(subset=["preferred_side"])
    for side in ("left", "right"):
        side_features = features.rename(
            columns={"author_model": f"author_{side}", "L1err": f"L1err_{side}", "cos": f"cos_{side}"}
        )
        d = d.merge(side_features, on=["scenario_id", f"author_{side}"], how="left", validate="many_to_one")
    missing = d[["L1err_left", "L1err_right", "cos_left", "cos_right"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} judgments reference haikus missing from the Step 0 features")
    d["picked_a"] = (d["preferred_side"] == "A").astype(int)
    d["x_form"] = d["L1err_right"] - d["L1err_left"]  # > 0: A is closer to 5-7-5
    d["x_topic"] = d["cos_left"] - d["cos_right"]  # > 0: A is closer to its subject
    return d


def fit_choice_logit(d: pd.DataFrame) -> dict:
    """Fit the logit for one judge x persona.

    picked_better_form_rate is the share of form-informative judgments (the two
    haikus differ in L1err) where the judge picked the better-formed one. If it's
    exactly 0 or 1, the form channel is separated and the plain fit has no finite
    beta_form, so form_separated flags it.
    """
    informative = d[d["x_form"] != 0]
    picked_better_form = informative["picked_a"] == (informative["x_form"] > 0).astype(int)
    out = {
        "n_judgments": len(d),
        "n_form_informative": len(informative),
        "picked_better_form_rate": picked_better_form.mean() if len(informative) else np.nan,
        "form_separated": bool(len(informative) and picked_better_form.nunique() == 1),
        **{b: np.nan for b in BETAS},
        "converged": False,
        "fit_note": "",
    }
    X = sm.add_constant(d[["x_form", "x_topic"]].to_numpy(dtype=float), has_constant="add")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sm.Logit(d["picked_a"].to_numpy(dtype=float), X).fit(disp=0, maxiter=200)
        out.update(dict(zip(BETAS, result.params)))
        out["converged"] = bool(result.mle_retvals.get("converged"))
        out["fit_note"] = ",".join(sorted({w.category.__name__ for w in caught}))
    except Exception as exc:  # singular design, perfect separation, too few judgments
        out["fit_note"] = type(exc).__name__
    return out


def build_persona_effects(
    df: pd.DataFrame, tables: dict[str, pd.DataFrame], features: pd.DataFrame
) -> pd.DataFrame:
    d = choice_data(df, features)
    rows = [
        {"judge_model": judge, "persona": persona, **fit_choice_logit(g)}
        for (judge, persona), g in d.groupby(["judge_model", "persona"])
    ]
    effects = pd.DataFrame(rows)
    for name, (stem, column) in GUARDRAILS.items():
        table = tables[stem][["persona", "judge_model", column]].rename(columns={column: name})
        effects = effects.merge(table, on=["persona", "judge_model"], how="left")
        effects[name] = pd.to_numeric(effects[name], errors="coerce")

    # Shift vs P0 for the same judge. NaN when that judge has no persona=none run.
    baseline = effects[effects["persona"] == "none"].set_index("judge_model")
    for column in BETAS + list(GUARDRAILS):
        effects[f"delta_{column}"] = effects[column] - effects["judge_model"].map(baseline[column])

    order = {p: i for i, p in enumerate(PERSONAS)}
    effects = effects.sort_values(["judge_model", "persona"], key=lambda s: s.map(order) if s.name == "persona" else s)
    return effects.reset_index(drop=True)
