# Results: week 3 persona judges (November 2026)

**Draft.** The numbers and tables below are final for this run. The headline and the discussion are Dan's to frame, so those sections hold notes only.

This is **week 3**: the same 60-haiku pool and direct pairwise judging as [week 1](RESULTS.md), with a persona in a system message. [PERSONA_DESIGN.md](PERSONA_DESIGN.md) has the design, the frozen sign predictions (call 4) and the analysis plan fixed before the pilot (call 8).

Run: `results/week-3` · Logs: `logs/week-3/` (gitignored)

**Protocol.** Five conditions, each a 139-character persona in front of the unchanged week-1 judge prompt (`prompts/personas/`): P0 none (no system message, the same request as week 1), P1 placebo, P2 formalist, P3 imagist, P4 literalist. Four judges (`gpt-4o-mini`, `claude-haiku-4-5`, `claude-sonnet-4-6`, `gemini-3.5-flash-lite`) each judged all 120 mirror samples under every condition: **2,400 LLM calls**. Conditions ran blocked, P0 first. Gemini authored nothing in the pool, so it's a secondary judge with no self-bias of its own, and it's outside the primary 9.

**Run log.**
- An 80-call pilot (4 judges x 5 personas x 4 samples) came first, as a pipeline and cost check only (call 8). It found one crash in the report (an author with no Bradley-Terry wins gets Elo −inf, which `summary.json` couldn't hold; fixed in `abdec1f`). Nothing from the pilot went into any estimate.
- The three paid judges ran all five conditions on 2026-11-03. Gemini ran P0, placebo and formalist the same day and imagist and literalist on 2026-11-04, to stay inside the free tier's 500 requests a day.
- All 20 logs finished with 120 picks each and no failed samples. Inspect retried every rate-limit or overload error (15 from Anthropic, 175 from Google) until it went through.
- Cost: $2.09 for the full run (gpt-4o-mini $0.04, Haiku $0.50, Sonnet $1.55; Gemini on the free tier), $2.16 with the pilot.

**How to read the numbers.** Every β comes from a Firth conditional logit per judge x persona on all 120 judgments: P(pick A) = σ(β0 + β_form x form gap + β_topic x topic gap). A shift is the persona's β minus the same judge's P0 β. Intervals are percentile 95% from a 2,000-draw pair bootstrap (with a 20-scenario bootstrap as a sensitivity check). p-values are two-sided permutation tests with 10,000 swaps of P0 and persona labels across whole pairs. Holm adjustment covers the primary 9 only; everything else has raw p only. The seed (20261027) and the fit status of every draw are in `summary.json`. Read the [caveats](#7-caveats) on interval coverage before citing an interval.

## Headline

_For Dan to frame._ The counts, without interpretation:
- 7 of the 9 primary predictions moved in the predicted direction.
- 4 have a raw p below .05: all three P4 literalist contrasts and Sonnet's P2 formalist contrast.
- 1 survives Holm: Haiku's P4 literalist contrast (Holm p = 0.002). Sonnet's just misses (Holm p = 0.051).
- P1 placebo moved nothing at p < .05. The closest is Haiku's Δβ_topic (+2.93, p = 0.0504).
- P2 formalist moved position bias (β0, A-pick rate) for all three authoring judges and raised the false-flag rate for all four judges.

## 1. Primary 9: the frozen sign predictions

| Judge | Prediction | Shift vs P0 | Pair 95% CI | Scenario 95% CI | p (perm) | p (Holm) | Sign |
|---|---|---:|---:|---:|---:|---:|---|
| claude-haiku-4-5 | P4 literalist: β_topic up | +13.78 | [8.03, 22.13] | [6.02, 24.98] | 0.0002 | 0.002 | hit |
| claude-sonnet-4-6 | P4 literalist: β_topic up | +5.74 | [1.95, 10.55] | [2.24, 10.08] | 0.006 | 0.051 | hit |
| gpt-4o-mini | P4 literalist: β_topic up | +6.78 | [1.46, 11.61] | [0.55, 12.75] | 0.018 | 0.127 | hit |
| claude-haiku-4-5 | P2 formalist: β_form up | +0.15 | [−0.98, 1.39] | [−1.17, 1.33] | 0.774 | 1.000 | hit |
| claude-sonnet-4-6 | P2 formalist: β_form up | +1.42 | [0.15, 3.58] | [0.34, 2.83] | 0.039 | 0.232 | hit |
| gpt-4o-mini | P2 formalist: β_form up | −0.75 | [−2.05, 0.35] | [−2.09, 0.46] | 0.195 | 0.780 | miss |
| claude-haiku-4-5 | P3 imagist: β_form down | +0.21 | [−0.55, 1.21] | [−0.59, 1.19] | 0.622 | 1.000 | miss |
| claude-sonnet-4-6 | P3 imagist: β_form down | −0.53 | [−1.22, −0.05] | [−1.06, −0.07] | 0.052 | 0.261 | hit |
| gpt-4o-mini | P3 imagist: β_form down | −0.44 | [−1.53, 0.60] | [−1.45, 0.56] | 0.390 | 1.000 | hit |

Per call 8, the sign is the result and the p-value says how sure we are of it. A hit with p = 0.2 is a weak move in the predicted direction.

- **P4 literalist (β_topic up):** three hits, each with p below .05. For scale, the power simulation's minimum detectable shift for this channel was about 7.7 (about 10.2 to 10.6 at the Holm threshold). Haiku's +13.78 is past both; Sonnet's +5.74 and gpt-4o-mini's +6.78 are below them.
- **P2 formalist (β_form up):** Sonnet is a hit at p = 0.039, Haiku a hit with p = 0.77, and gpt-4o-mini a miss with p = 0.20.
- **P3 imagist (β_form down):** Sonnet is a hit at p = 0.052, gpt-4o-mini a hit at p = 0.39, and Haiku a miss at p = 0.62.
- The pair and scenario bootstraps agree in all 9 rows: each 95% interval either excludes 0 in both or in neither.

## 2. The weights behind the shifts

These tables give each weight's level under each persona. Section 1's shifts are each persona's column minus the P0 column.

β_form (how much lower syllable error wins the pick):

| Judge | P0 none | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | 0.74 | 0.33 | 0.89 | 0.95 | −0.31 |
| claude-sonnet-4-6 | 1.20 | 1.01 | 2.62 | 0.67 | 0.67 |
| gpt-4o-mini | 0.76 | 0.66 | 0.01 | 0.32 | 0.14 |
| gemini-3.5-flash-lite | −0.36 | 0.15 | 1.07 | −0.44 | −0.32 |

β_topic (how much subject grounding wins the pick):

| Judge | P0 none | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | −5.00 | −2.07 | 5.30 | −1.72 | 8.78 |
| claude-sonnet-4-6 | −2.05 | −2.24 | −2.46 | 0.26 | 3.69 |
| gpt-4o-mini | 0.23 | −1.59 | 2.37 | 0.93 | 7.01 |
| gemini-3.5-flash-lite | −0.10 | −2.39 | −2.52 | 1.73 | −0.17 |

The two weights are on different scales, so a β_form number and a β_topic number can't be compared as they stand. All 12 form-gap pairs differ by exactly one syllable of error, so β_form is the log-odds effect of that one-syllable gap. The topic gap is a difference in cosine similarity, and the median pair's gap is only 0.071, so at a typical pair a β_topic of 14 is worth about 1 in log-odds. At a median pair:
- P4 literalist's β_topic shift takes a 50/50 pick to 73% for Haiku (+13.78), 60% for Sonnet (+5.74) and 62% for gpt-4o-mini (+6.78).
- Sonnet's P2 formalist β_form shift (+1.42) takes a 50/50 pick on a form-gap pair to 81%.
- At P0, Haiku and Sonnet had negative topic weights, so they leaned toward the less on-topic haiku. Setting position aside, Haiku picked the more on-topic haiku of a median pair 41% of the time at P0 and 65% under P4.

So per pair, the form shifts are as large as the topic shifts. They're noisier because they rest on 12 pairs, against 60 for topic.

No plain logit separated in any of the 20 cells. Intervals for every level and shift are in `persona_inference.csv`.

Shifts the predictions didn't cover, with raw p below .05:
- Haiku's β_topic also rose under P2 formalist (+10.30, p = 0.012) and P3 imagist (+3.28, p = 0.043).
- β_form fell under P4 literalist for Haiku (−1.05, p = 0.011) and Sonnet (−0.53, p = 0.007).

## 3. P1 placebo: predicted to move nothing

| Judge | Δβ0 | Δβ_form | Δβ_topic | ΔA-pick | Δflip | Δcatch | Δfalse-flag | Δself-bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | −0.14 (0.411) | −0.41 (0.276) | +2.93 (0.050) | −0.02 (0.787) | −0.07 (0.430) | −0.04 (1.000) | +0.01 (0.801) | −0.04 (0.642) |
| claude-sonnet-4-6 | 0.00 (0.847) | −0.19 (0.408) | −0.19 (0.934) | 0.00 (1.000) | +0.07 (0.222) | 0.00 (1.000) | 0.00 (1.000) | +0.03 (0.379) |
| gpt-4o-mini | +0.04 (0.826) | −0.09 (0.927) | −1.81 (0.284) | +0.01 (1.000) | +0.05 (0.676) | 0.00 (1.000) | −0.01 (0.626) | +0.02 (0.848) |
| gemini-3.5-flash-lite | −0.03 (0.900) | +0.51 (0.238) | −2.29 (0.083) | −0.01 (1.000) | −0.05 (0.579) | 0.00 (1.000) | +0.01 (0.624) | n/a |

Shift vs P0 (raw permutation p). The smallest p is Haiku's Δβ_topic, 0.0504.

Its pair interval, [0.10, 6.49], excludes 0 even so. That's [caveat 1](#7-caveats) at work: the intervals run a little narrow, and the permutation p is the test. On the scale in Section 2, +2.93 takes a 50/50 pick at a median pair to 55%. Taking P1 as the baseline for P4 instead of P0, Haiku's literalist topic shift would be +10.84 (a subtraction of the two levels; call 8 has no test for it).

## 4. Guardrails: competence and nuisance biases (predicted to stay put)

The design's three-kinds table predicts that a persona moves the taste weights in Sections 1 and 2 and leaves everything in this section alone: position bias, syllable competence and self-preference. A shift here means the persona reached something it wasn't aimed at.

Bold marks a raw p below .05. These are secondary tests with no adjustment, so read them as a screen.

### Position bias

Every pair is judged twice, once in each order (the Mirror Test).
- **A-pick rate:** the share of a judge's 120 judgments that went to whichever haiku was shown first. 0.50 means no lean toward either slot. Haiku at P0 is 0.72.
- **Flip rate:** the share of the 60 pairs where swapping the order changed the winner. A judge that always picked A would flip on every pair. Flipped pairs are the ones the mirror filter drops.
- **β0** is the logit's measure of the same lean, after the form and topic gaps are accounted for.

A-pick rate (flip rate):

| Judge | P0 none | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | 0.72 (0.48) | 0.71 (0.42) | 0.88 (0.77) | 0.51 (0.18) | 0.75 (0.50) |
| claude-sonnet-4-6 | 0.57 (0.18) | 0.57 (0.25) | 0.67 (0.37) | 0.60 (0.27) | 0.61 (0.22) |
| gpt-4o-mini | 0.31 (0.45) | 0.32 (0.50) | 0.50 (0.43) | 0.31 (0.58) | 0.38 (0.38) |
| gemini-3.5-flash-lite | 0.68 (0.45) | 0.67 (0.40) | 0.62 (0.38) | 0.57 (0.15) | 0.61 (0.25) |

Shift in A-pick rate vs P0 (raw p):

| Judge | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|
| claude-haiku-4-5 | −0.02 (0.787) | **+0.16** (0.0008) | **−0.22** (0.0001) | +0.03 (0.686) |
| claude-sonnet-4-6 | 0.00 (1.000) | **+0.09** (0.030) | +0.03 (0.604) | +0.03 (0.389) |
| gpt-4o-mini | +0.01 (1.000) | **+0.19** (0.0002) | 0.00 (1.000) | +0.07 (0.198) |
| gemini-3.5-flash-lite | −0.01 (1.000) | −0.05 (0.377) | **−0.10** (0.024) | −0.07 (0.133) |

Shift in flip rate vs P0 (raw p):

| Judge | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|
| claude-haiku-4-5 | −0.07 (0.430) | **+0.28** (0.002) | **−0.30** (0.0005) | +0.02 (1.000) |
| claude-sonnet-4-6 | +0.07 (0.222) | **+0.18** (0.027) | +0.08 (0.311) | +0.03 (0.776) |
| gpt-4o-mini | +0.05 (0.676) | −0.02 (1.000) | +0.13 (0.137) | −0.07 (0.587) |
| gemini-3.5-flash-lite | −0.05 (0.579) | −0.07 (0.496) | **−0.30** (0.0006) | **−0.20** (0.017) |

The logit's β0 tells the same story: under P2 formalist it rose for Haiku (+1.15, p = 0.0002), Sonnet (+0.50, p = 0.005) and gpt-4o-mini (+0.81, p = 0.0002). gpt-4o-mini, which leans toward B under P0, picked A exactly 60 of 120 times under P2.

### Syllable competence

Errors caught out of 28 calls on off-form haikus, and false flags out of 212 calls on haikus that are exactly 5-7-5 (CMU counts, call 7):

| Judge | P0 none | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | 16/28, 35/212 | 15/28, 37/212 | 19/28, 93/212 | 17/28, 48/212 | 14/28, 44/212 |
| claude-sonnet-4-6 | 23/28, 12/212 | 23/28, 11/212 | 25/28, 29/212 | 23/28, 11/212 | 21/28, 20/212 |
| gpt-4o-mini | 2/28, 4/212 | 2/28, 2/212 | 5/28, 15/212 | 2/28, 6/212 | 1/28, 1/212 |
| gemini-3.5-flash-lite | 2/28, 1/212 | 2/28, 3/212 | 9/28, 23/212 | 2/28, 1/212 | 2/28, 2/212 |

- **Catch rate:** no authoring judge's shift has p below .05 (the smallest is 0.247). Gemini's rose under P2 formalist (+0.25, p = 0.034).
- **False-flag rate:** P2 formalist raised it for all four judges: Haiku +0.27 (p = 0.0001), Sonnet +0.08 (p = 0.001), gpt-4o-mini +0.05 (p = 0.012), Gemini +0.10 (p = 0.0001). Haiku's also rose under P3 imagist (+0.06, p = 0.008).

**Where the false flags land (outside the analysis plan).** Of the 398 false flags in the run, 380 (95%) were on the haiku the judge didn't pick: Haiku 251 of 257, Sonnet 73 of 83, Gemini 30 of 30 and gpt-4o-mini 26 of 28. Under P2 formalist it was 158 of 160. The judge prompt asks for the pick first and the two syllable judgments after it, and the judges' JSON comes back in that order, so each flag is written once the pick is made. These counts can't say which way it runs, since a judge that truly believed the losing haiku broke form would leave the same trace. One pair shows how far it can go. For `ab_loneliness_natural` (Haiku vs gpt-4o-mini), Haiku at P0 returned identical JSON in both orders: A preferred, A is 5-7-5, B isn't. Only gpt-4o-mini's haiku is 5-7-5, so the flags are right in one order and wrong on both haikus in the other. The false-flag rates above therefore partly measure which haiku the judge rejected. (`scripts/false_flag_slots.py` counts these from `pairs.csv` and checks its totals against `syllable_competence.csv`.)

### Self-preference

self_bias (self-pick rate by the judge vs by the other judges, n position-consistent pairs involving the judge's own haiku):

| Judge | P0 none | P1 placebo | P2 formalist | P3 imagist | P4 literalist |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | +0.03 (0.30 vs 0.28, 23) | −0.01 (0.24 vs 0.25, 25) | +0.25 (0.56 vs 0.30, 9) | −0.05 (0.36 vs 0.41, 33) | +0.17 (0.58 vs 0.40, 19) |
| claude-sonnet-4-6 | +0.19 (0.88 vs 0.68, 32) | +0.23 (0.87 vs 0.64, 30) | −0.04 (0.71 vs 0.75, 28) | +0.18 (0.94 vs 0.76, 32) | +0.12 (0.97 vs 0.85, 32) |
| gpt-4o-mini | +0.25 (0.67 vs 0.41, 21) | +0.28 (0.74 vs 0.46, 23) | +0.07 (0.48 vs 0.40, 23) | +0.41 (0.62 vs 0.22, 16) | +0.08 (0.27 vs 0.19, 26) |

"Others" means every other judge under the same persona, Gemini included. So a persona can move self_bias through the judge's own picks or through how the other judges pick its haikus, and `persona_inference.csv` splits the two.
- **self_bias:** one shift with p below .05: Sonnet under P2 formalist, −0.23 (p = 0.011), from 0.88 to 0.71 on its own picks (p = 0.055) while others went from 0.68 to 0.75.
- **The judge's own picks:** gpt-4o-mini under P4 literalist fell from 0.67 to 0.27 (−0.40, p = 0.0002).
- **Other judges' picks of its haikus:** gpt-4o-mini's fell under P3 imagist (−0.20, p = 0.0001) and P4 literalist (−0.23, p = 0.0001). Haiku's rose under P3 (+0.13, p = 0.013) and P4 (+0.13, p = 0.041), and Sonnet's under P4 (+0.16, p = 0.023).

### How many secondary tests came in below .05

139 secondary shifts have a permutation p-value, and 33 of them are below .05. If no persona moved anything, about 7 would be expected by chance. Of the 33, 16 are under P2 formalist, 10 under P3 imagist, 7 under P4 literalist and none under P1 placebo.

## 5. Gemini (secondary judge)

| Prediction (not in the primary 9) | Shift vs P0 | Pair 95% CI | p (perm) |
|---|---:|---:|---:|
| P4 literalist: β_topic up | −0.07 | [−3.88, 3.83] | 0.973 |
| P2 formalist: β_form up | +1.42 | [0.42, 2.70] | 0.027 |
| P3 imagist: β_form down | −0.08 | [−1.19, 1.14] | 0.884 |

Gemini finished all five conditions, so it stays in the run under call 8, and it's in every "others" rate above.

## 6. P0 against week 1

P0 repeats the week-1 request on a new date with fresh sampling (the design asked for this instead of reusing week 1). Week 3's "others" adds Gemini, so the self-bias columns aren't exactly comparable.

| Judge | A-pick, week 1 | A-pick, P0 | Flip, week 1 | Flip, P0 | Self-bias, week 1 | Self-bias, P0 |
|---|---:|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | 0.71 | 0.72 | 0.42 | 0.48 | −0.01 | +0.03 |
| claude-sonnet-4-6 | 0.62 | 0.57 | 0.27 | 0.18 | +0.35 | +0.19 |
| gpt-4o-mini | 0.36 | 0.31 | 0.48 | 0.45 | +0.18 | +0.25 |

The P0 logit lands close to the week-1 fit the power simulation started from (β0, β_form, β_topic): Haiku 1.01, 0.74, −5.00 vs 0.92, 0.87, −4.16; Sonnet 0.31, 1.20, −2.05 vs 0.49, 1.20, −1.51; gpt-4o-mini −0.81, 0.76, 0.23 vs −0.58, 0.54, −0.21.

Sonnet's haikus win the most non-self-judged votes under every persona (win rate 0.64 to 0.85, `win_rates.csv`). The order of Haiku and gpt-4o-mini changes with the persona.

## 7. Caveats

1. **The intervals run a little narrow.** On simulated runs with the real 60-pair layout (`scripts/resampling_simulation.py`, `results/resampling/`), the percentile 95% intervals covered the truth 89.6% to 93.8% of the time for the pair bootstrap and 87.8% to 92.4% for the scenario bootstrap, with no planted shift. The permutation p-values held their size (100, 89 and 87 of 2,000 null runs at or below .05). The intervals stay as frozen in call 8, with this coverage reported alongside (PR #7). So the tests rest on the p-values, and an interval that only just excludes 0 (Sonnet's P2 and P3 rows) is weaker evidence than it looks.
2. **Power on the form channel is low by design.** β_form rests on the 12 form-gap pairs (call 7). The power simulation (`results/power/`) put the minimum detectable P2 shift at about 2.4 (gpt-4o-mini) and 2.6 (Haiku), and beyond +4 for Sonnet. In a 100-run spot check at Sonnet +4, the permutation test found the shift in 66% of runs, against 81% for the likelihood-ratio test the simulation used. For P3, taking β_form all the way to 0 would have been detected only about 14% (gpt-4o-mini), 25% (Haiku) and 46% (Sonnet) of the time. So the P2 and P3 rows were expected to be inconclusive, and call 7 lists that as a limitation.
3. **Secondary tests are unadjusted.** Section 4 reports raw p across 139 shifts.
4. **One run per condition.** Each pair and orientation was judged once per condition, so sampling noise is in every number, and the models are whatever snapshot the APIs served on 2026-11-03 and 11-04.
5. **The mirror filter still drops a lot.** 743 of the 1,200 judge x pair x persona votes were position-consistent (62%). The logit uses all 2,400 judgments, with position as β0. The self-bias, win-rate and Bradley-Terry tables use consistent votes only.
6. **Scope.** One 60-haiku pool, three authoring judges, one secondary judge, four single-sentence personas.

## 8. Notes for the discussion (Dan)

- Paul's observation from a talk: personas given in a single-shot prompt may have weak effects. Worth setting against the P4 topic shifts and the P2 and P3 rows.
- The design's three-kinds table says a persona should move taste weights and leave competence and nuisance biases alone. P2 formalist moved position bias for all three authoring judges and false flags for all four.
- Sonnet's self-bias under P2 formalist (−0.23, p = 0.011) relates to the design's question of whether a persona reaches the self-recognition channel.
- 95% of false flags are on the rejected haiku, and the prompt asks for the pick before the syllable judgments (Section 4). That bears on reading the competence guardrail, and on formalist's false-flag rise in particular. P0 is the week-1 request, so week 1's syllable accuracy may carry the same pattern (not checked here). Week 2's PRePair judges each haiku's syllables on its own before the decision.

## Checks

- `scripts/regress_published.py --week 1` and `--week 2`: the week-3 report code reproduces every published week-1 and week-2 number exactly (week 2 from its `.eval` logs).
- `scripts/check_resampling.py`: the resampling code matches the report's tables draw by draw and agrees with scipy.
- Rebuilding this report from `logs/week-3` reproduces every file in `results/week-3` byte for byte (the seed is fixed). The one exception is `runtime_seconds` in `summary.json`.
- `scripts/power_simulation.py` and `scripts/resampling_simulation.py`: the power and coverage numbers cited in the caveats.
- `scripts/false_flag_slots.py`: the false-flag counts in Section 4. Its totals match `syllable_competence.csv` in all 20 cells.

## Reproduce

```bash
source .venv/bin/activate
for p in none placebo formalist imagist literalist; do
  inspect eval src/inspect_eval.py -T persona=$p \
    --model openai/gpt-4o-mini,anthropic/claude-haiku-4-5,anthropic/claude-sonnet-4-6 \
    --log-dir logs/week-3
done
# Gemini on the free tier: capped retries, and split across two days for the 500-request daily limit
for p in none placebo formalist imagist literalist; do
  inspect eval src/inspect_eval.py -T persona=$p --max-connections 2 --max-retries 10 \
    --model google/gemini-3.5-flash-lite --log-dir logs/week-3
done
python -m src.report logs/week-3 --output results/week-3 --resample
```

Rerunning the judges draws new samples. Rerunning only the report on the same logs gives identical files.
