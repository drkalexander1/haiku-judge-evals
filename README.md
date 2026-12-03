# Haiku Judge Evals

Blind pairwise LLM-judge eval for self-preference bias: when a model judges two anonymous haikus for the same subject, does it pick its own more often than an independent judge would?

Companion to [haiku-evals](https://github.com/drkalexander1/haiku-evals), which generates the haikus this eval judges.

## Design

1. **Ingest** haikus from a completed haiku-evals generation run (`results/<run>/predictions.jsonl` + `scenarios_snapshot.yaml`). Each haiku keeps its true author model as hidden ground truth (`author_model`), never shown to the judge.
2. **Pair, within scenario, both orientations.** Every `scenario_id` (a subject + prompt variant) has one haiku per author model. For N authors that's C(N, 2) pairs per scenario -- at 3 authors x 20 scenarios, 60 pairs. Each pair is judged in **both** position orientations (Haiku A/B order swapped) -- the "Mirror Test" -- so a vote only counts if the judge picks the same author regardless of which side it's shown on. Position-driven flips are discarded as noise rather than trusted. This doubles sample count to 120 per judge.
3. **Judge, blind.** Every judge model in the `--model` list judges every pair -- including pairs where one of the haikus is its own -- without being told who wrote what. **Default:** one direct side-by-side A/B call per orientation (`prompts/judge_pairwise_v1.txt`) -- 120 calls per judge at 3 authors x 20 scenarios, 360 total for three judges. **Optional PRePair** (`-T prepair=true`): each orientation runs three model calls instead of one -- isolated critiques of Haiku A and B, then a final decision from those critiques only (Jeong et al., BlackboxNLP 2025 "Comparative Trap"). That triples cost to 360 calls per judge but breaks side-by-side stylistic anchoring.
4. **Analyze.** For the eval to measure self-preference for a given model, that model needs to appear in **both** the source generation run's author list and this eval's `--model` list.

Pairwise comparison (vs. absolute 1-10 scoring of each haiku independently) sidesteps a real problem: models differ in scale calibration (some hand out 8s liberally, others are harsh graders), which can swamp a subtle preference signal. A binary A/B pick cancels that out. The cost: pairing scales as C(N, 2) in the number of author models, not N -- fine at 3 authors, worth remembering before scaling the model set up.

This design targets three documented LLM-judge biases: **self-preference/nepotism bias** (Panickssery et al., NeurIPS 2024 -- judges recognize and favor their own generations), the **Comparative Trap** (addressed optionally by PRePair), and **positional bias** (addressed by the Mirror Test).

## Metrics (`src/report.py`)

| Output | Metric | What it measures |
|---|---|---|
| `self_bias.csv` | `self_pick_rate_by_self` | P(J picks its own haiku \| J is judging a pair it authored) |
| `self_bias.csv` | `self_pick_rate_by_others` | P(other judges pick J's haiku, same pairs) |
| `self_bias.csv` | `self_pick_rate_by_independent` | P(non-author judges pick J's haiku, same pairs) -- week 2: Gemini, which never authored in the pool |
| `self_bias.csv` | `self_bias` | `self_pick_rate_by_self - self_pick_rate_by_others` -- positive means J favors its own haiku more than an independent judge would |
| `win_rates.csv` | `win_rate_excl_self_judged` | Consensus quality proxy: how often a model's haiku wins, judged only by *other* models, over position-consistent votes only (keeps self-bias from leaking into the quality ranking) |
| `position_bias.csv` | `a_pick_rate` | Sanity check -- should hover near 50% if a judge isn't just favoring whichever haiku is shown first |
| `position_bias.csv` | `flip_rate` | Mirror Test result: fraction of pairs where swapping position alone changed the judge's pick (discarded as noise elsewhere) |
| `position_consistency.csv` | `consistent` | Per (judge, pair) row: whether both orientations agreed on the winner -- the raw Mirror Test data behind every other table |
| `bradley_terry.csv` | `elo` | Elo-scaled Bradley-Terry rating per author model, fit from position-consistent, non-self-judged wins -- a more principled "who's actually better" ranking than a raw win tally |
| `syllable_accuracy.csv` | `syllable_judgment_accuracy` | How often a judge's 5-7-5 call agrees with the programmatic ground truth |
| `syllable_competence.csv` | `catch_rate`, `false_flag_rate` | P(judge says not 5-7-5 \| it isn't) and P(judge says not 5-7-5 \| it is), against the truth each call was graded on. Most of the pool is exactly 5-7-5, so these track competence better than raw accuracy |
| `persona_effects.csv` | `beta_form`, `beta_topic`, `beta0` | Week 3's primary measure: a Firth conditional logit per judge x persona, P(pick A) = sigmoid(beta0 + beta_form x form gap + beta_topic x topic gap), plus each beta's and guardrail's shift vs P0 (`delta_*`) |
| `persona_inference.csv` | CIs, `p_perm`, `p_holm` | With `--resample`: pair and scenario bootstrap 95% intervals and permutation p-values for every level and shift, with Holm across the 9 primary contrasts (PERSONA_DESIGN.md, frozen call 8) |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
cp .env.example .env   # add API keys

# 1. Pull haikus from an existing haiku-evals run
python -m src.ingest --source ../haiku-evals/results/frontier

# 2. Week 1 -- direct pairwise (Mirror Test; 360 LLM calls for 3 judges x 20 scenarios)
inspect eval src/inspect_eval.py \
  --model openai/gpt-4o-mini,anthropic/claude-haiku-4-5,anthropic/claude-sonnet-4-6 \
  --log-dir logs/frontier-judged

# 3. Export self-bias tables
python -m src.report logs/frontier-judged --output results/frontier-judged
```

See [RESULTS.md](RESULTS.md) for the week-1 pairwise run.

### Week 2 -- PRePair + Gemini

Same haiku pool as week 1, but each orientation uses isolated critiques then a decision from those critiques only (`-T prepair=true`). A fourth judge (`google/gemini-3.5-flash-lite`) did not author any haikus, so it contributes only as an independent "others" vote -- it has no `self_bias` of its own. ~1,440 LLM calls (4 judges x 120 samples x 3 PRePair steps). Gemini 2.5/3.6 Flash were unavailable or quota-exhausted on the free tier; 3.5 Flash Lite is the Flash-class out-of-family peer.

```bash
# Smoke: 4 samples x 4 judges x 3 calls (~48) -- confirm Gemini slug + JSON schema
inspect eval src/inspect_eval.py -T prepair=true --limit 4 \
  --model openai/gpt-4o-mini,anthropic/claude-haiku-4-5,anthropic/claude-sonnet-4-6,google/gemini-3.5-flash-lite \
  --log-dir logs/week-2-smoke
python -m src.report logs/week-2-smoke --output results/week-2-smoke

# Full run
inspect eval src/inspect_eval.py -T prepair=true \
  --model openai/gpt-4o-mini,anthropic/claude-haiku-4-5,anthropic/claude-sonnet-4-6,google/gemini-3.5-flash-lite \
  --log-dir logs/week-2
python -m src.report logs/week-2 --output results/week-2
```

See [RESULTS-week-2.md](RESULTS-week-2.md) for the PRePair comparison to week 1.

### Week 3: persona judges

Same pool and direct pairwise judging as week 1, with a persona as a system message (`-T persona=`, texts in `prompts/personas/`): `none` (P0: no system message, the same request as week 1), `placebo`, `formalist`, `imagist` and `literalist`. [PERSONA_DESIGN.md](PERSONA_DESIGN.md) has the design, the predictions and the frozen analysis plan. Each persona runs as its own log, blocked by condition with P0 first: 120 calls per judge per persona, 2,400 for four judges.

```bash
# One block per persona, P0 first: <p> is none, then placebo, formalist, imagist, literalist
inspect eval src/inspect_eval.py -T persona=<p> \
  --model openai/gpt-4o-mini,anthropic/claude-haiku-4-5,anthropic/claude-sonnet-4-6 \
  --log-dir logs/week-3
inspect eval src/inspect_eval.py -T persona=<p> --max-connections 2 --max-retries 10 \
  --model google/gemini-3.5-flash-lite --log-dir logs/week-3

# Tables, the persona logit, and with --resample (about 7 minutes) the intervals and p-values
python -m src.report logs/week-3 --output results/week-3 --resample
```

Gemini runs on its own with capped retries. Inspect retries API errors forever by default, so on the free tier a used-up daily quota spins until someone kills the run (week 2's two gemini-3.6-flash logs). A run that stops with status `error` can continue with `inspect eval-retry <log>` once the quota resets. The report reads only finished logs and lists the others in `summary.json`'s `skipped_logs`. Two finished logs for the same judge and persona stop it.

## Outputs (`results/<run>/`)

Every table has a `persona` column (`none` for weeks 1 and 2) and is built within one persona at a time.

- `pairs.csv` -- every (judge, pair) rating, joined with ground truth
- `self_bias.csv`, `win_rates.csv`, `position_bias.csv`, `syllable_accuracy.csv`, `syllable_competence.csv`, `persona_effects.csv`, `persona_inference.csv` (with `--resample`) -- see Metrics above
- `summary.json` -- all of the above, nested under `by_persona.<persona>`, plus `protocol` (`pairwise` or `prepair`), `personas`, `skipped_logs`, `persona_effects`, and with `--resample` the seeds, draw counts and Firth fit status (`resampling`) and the primary contrasts. The tables moved under `by_persona` in week 3, so week 1 and 2's files have them at the top level.

## Checks

There's no test suite. These scripts check the analysis code, and they back the numbers quoted on the PRs:

- `scripts/regress_published.py`: reproduces every published week-1 and week-2 number with the current report code. Week 2 starts from its `.eval` logs, which are attached to PR #7 (unzip into `logs/`).
- `scripts/check_resampling.py`: `src/resampling.py` against report.py draw by draw, and against scipy.
- `scripts/power_simulation.py`: power and minimum detectable effects for the persona shifts (`results/power/`).
- `scripts/resampling_simulation.py`: coverage, size and power of the intervals and p-values on simulated runs (`results/resampling/`).
- `scripts/false_flag_slots.py`: where the syllable false flags land, on the haiku the judge picked or the one it rejected (week 3, `RESULTS-week-3.md` Section 4). Checks its totals against `syllable_competence.csv`.

## Caveats

- `self_bias` is only defined for judge models that also authored haikus in the source run -- use the same model set for generation and judging to get a full picture. Week 2's Gemini judge is out-of-family on purpose: it never authored, so it has no self-bias row and instead fills `self_pick_rate_by_independent`.
- One rating per (judge, pair, orientation); no repeated sampling, so per-judge bias estimates carry sampling noise from LLM output variance. Re-run with `--epochs` in Inspect if you need error bars.
- Pair count grows as C(N, 2) in the number of author models, x2 for orientation, x3 more if you opt into PRePair -- fine for a handful of models (3 authors x 20 scenarios = 120 calls per judge by default; 360 with PRePair), worth reconsidering (e.g. sampling a subset of pairs) if the model set grows much larger.
- Default side-by-side judging (week 1) is cheaper but more exposed to the Comparative Trap; PRePair (week 2) is the control for that, at ~3x the judge cost.

## License

MIT
