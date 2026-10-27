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

The betas are Firth (penalized) estimates, which stay finite when the plain
fit separates. The plain fit is kept alongside, with a flag for the cells
where it separates (PERSONA_DESIGN.md, frozen call 8). Bootstrap intervals
and permutation p-values are in src/resampling.py (report --resample).

self_bias also comes split into its two rates. Both are measured under the
same persona, so a judge's delta_self_bias moves if the persona changes its own
picks of its haikus or the other judges' picks of them, and the split shows
which.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from firthmodels import detect_separation
from firthmodels.adapters.statsmodels import FirthLogit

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
# self_bias = self_pick_rate_by_self - self_pick_rate_by_others, reported alongside it
SELF_BIAS_PARTS = {
    "self_pick_rate_by_self": ("self_bias", "self_pick_rate_by_self"),
    "self_pick_rate_by_others": ("self_bias", "self_pick_rate_by_others"),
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


def design(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The logit's outcome and design matrix (constant first, so columns line up with BETAS)."""
    X = sm.add_constant(d[["x_form", "x_topic"]].to_numpy(dtype=float), has_constant="add")
    return d["picked_a"].to_numpy(dtype=float), X


def fit_firth(y: np.ndarray, X: np.ndarray):
    """Firth fit (Wald standard errors only), or None when every pick is on one side:
    firthmodels needs both outcomes."""
    if len(np.unique(y)) < 2:
        return None
    return FirthLogit(y, X).fit(pl=False)


def _attempt(label: str, notes: set[str], fit):
    """Run one fit, recording its warning and exception class names in notes."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return fit()
        except Exception as exc:  # singular design, perfect separation, too few judgments
            notes.add(f"{label}:{type(exc).__name__}")
            return None
        finally:
            notes.update(f"{label}:{w.category.__name__}" for w in caught)


def fit_choice_logit(d: pd.DataFrame) -> dict:
    """Fit the logit for one judge x persona.

    beta0/beta_form/beta_topic are the Firth fit. plain_separated says whether
    the plain (unpenalized) fit has no finite estimate, and separated_terms
    names the betas that run off to +/- infinity there. When every pick is on
    one side, nothing is fit: firthmodels needs both outcomes.

    picked_better_form_rate is the share of form-informative judgments (the two
    haikus differ in L1err) where the judge picked the better-formed one.
    """
    informative = d[d["x_form"] != 0]
    picked_better_form = informative["picked_a"] == (informative["x_form"] > 0).astype(int)
    out = {
        "n_judgments": len(d),
        "n_form_informative": len(informative),
        "picked_better_form_rate": picked_better_form.mean() if len(informative) else np.nan,
        **{b: np.nan for b in BETAS},
        "converged": False,
        "plain_separated": None,
        "separated_terms": "",
        **{f"plain_{b}": np.nan for b in BETAS},
        "plain_converged": False,
        "fit_note": "",
    }
    y, X = design(d)
    if len(np.unique(y)) < 2:
        out["fit_note"] = "one outcome"
        return out

    notes: set[str] = set()
    firth = _attempt("firth", notes, lambda: fit_firth(y, X))
    if firth is not None:
        out.update(zip(BETAS, firth.params))
        out["converged"] = bool(firth.converged)
    separation = _attempt("separation", notes, lambda: detect_separation(X, y, fit_intercept=False))
    if separation is not None:
        out["plain_separated"] = bool(separation.separation)
        out["separated_terms"] = ",".join(
            f"{b}{'+' if s > 0 else '-'}" for b, s in zip(BETAS, separation.directions) if s
        )
    plain = _attempt("plain", notes, lambda: sm.Logit(y, X).fit(disp=0, maxiter=200))
    if plain is not None:
        out.update({f"plain_{b}": v for b, v in zip(BETAS, plain.params)})
        out["plain_converged"] = bool(plain.mle_retvals.get("converged"))
    out["fit_note"] = ",".join(sorted(notes))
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
    for name, (stem, column) in {**GUARDRAILS, **SELF_BIAS_PARTS}.items():
        table = tables[stem][["persona", "judge_model", column]].rename(columns={column: name})
        effects = effects.merge(table, on=["persona", "judge_model"], how="left")
        effects[name] = pd.to_numeric(effects[name], errors="coerce")

    # Shift vs P0 for the same judge. NaN when that judge has no persona=none run.
    baseline = effects[effects["persona"] == "none"].set_index("judge_model")
    for column in BETAS + list(GUARDRAILS) + list(SELF_BIAS_PARTS):
        effects[f"delta_{column}"] = effects[column] - effects["judge_model"].map(baseline[column])

    order = {p: i for i, p in enumerate(PERSONAS)}
    effects = effects.sort_values(["judge_model", "persona"], key=lambda s: s.map(order) if s.name == "persona" else s)
    return effects.reset_index(drop=True)
