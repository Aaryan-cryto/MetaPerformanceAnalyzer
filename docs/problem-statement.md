# Problem statement

Status: **active** (2026-12-01). Every task in the roadmap is judged against this document.

## 1. Problem

Choosing a model for deployment is a multi-objective decision: predictive quality vs. inference latency vs. memory, **on the device the model will run on**. Today a practitioner either trains every candidate (expensive) or guesses.

**We predict, for an unseen tabular dataset and a given device, the quality, latency, memory and training time of each candidate model — before training any of them — with calibrated prediction intervals, and recommend the models that satisfy the user's latency/memory budget with stated confidence.**

## 2. Formal definition

| Symbol | Meaning |
|---|---|
| `d` | a tabular classification dataset, described by meta-features `φ(d)` (`mpa/engine/advisor/meta_features.py`, scale-free subset) |
| `m ∈ M` | a candidate model: one of K fixed scikit-learn configurations (§4) |
| `h` | a device, described by `ψ(h)` from the environment manifest (CPU model, cores, RAM, OS) |
| `y(d,m,h)` | measured targets: `bal_acc` (test balanced accuracy), `lat1` (median latency of one prediction, batch 1), `lat256` (median per-row latency at batch 256), `mem` (peak RSS increase of the job), `train` (training wall time) |

**Task.** Learn `f(φ(d), m, ψ(h)) → (ŷ, [ŷ⁻, ŷ⁺])` for each target, where the interval has nominal coverage `1-α` (α = 0.1).

**Decision.** Given budgets `L` (latency) and `B` (memory), return
`S = { m : ŷ⁺_lat(m) ≤ L and ŷ⁺_mem(m) ≤ B }` (conservative: the *upper* bound must fit), ranked by predicted `bal_acc`, plus its Pareto-optimal subset over (bal_acc ↑, lat1 ↓, mem ↓).

## 3. What is new relative to closest work

Checked 2026-12-01 against HAPEns (arXiv 2408.02280) and Caml (arXiv 2306.16913); TabRepo, MAPLE/HELP noted, not yet read in full.

| | HAPEns | Caml | This work |
|---|---|---|---|
| Predicts for an unseen dataset *before training* | no (searches over trained models) | partly (meta-model picks an AutoML config, then trains) | **yes** |
| Cost targets | inference time, ensemble size (precomputed) | search/train/inference time, pipeline size | **latency (2 regimes), memory, training time, measured** |
| Calibrated intervals | no | no | **yes (split-conformal)** |
| Device as model input | no | no (calibration between 2 machines) | **yes — blocked on data (§6)** |

## 4. Experimental protocol (v1, executable)

- **Datasets:** OpenML-CC18 (72 classification tasks, public licences; `scripts/fetch_openml_cc18.py`). Real data only.
- **Candidates (K = 9, default hyperparameters):** LogisticRegression, GaussianNB, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, MLPClassifier, SVC. Hyperparameters are *not* varied in v1.
- **Per (dataset, model) job:** one isolated worker process (`mpa.engine.jobs.worker`); stratified 75/25 split, seed 0; leakage-free preprocessing inside the pipeline; benchmark warm-up 3, 30 repetitions at batch 1, 10 at batch 256, ≤10 s per batch size. Jobs run **sequentially** (parallel jobs would contaminate each other's timings). Timeout 900 s and memory limit 8 GiB per job; a timed-out or killed pair is recorded and excluded from the targets (reported as a count).
- **Evaluation (grouped 10-fold CV over datasets — a dataset's rows are never in train and test at once):**
  1. *Prediction:* MAE per target (costs on log10 scale) and within-dataset Spearman ρ between predicted and actual model ranking, vs. baseline **B1** (each model's median over training datasets).
  2. *Calibration:* empirical coverage and mean width of 90% split-conformal intervals (calibration residuals from an inner grouped 5-fold CV).
  3. *Decision:* for latency × memory budgets at the 25/50/75th percentiles of observed costs (9 combinations): **regret** = best actually-feasible bal_acc − bal_acc of the pick, and **violation rate** = share of picks that actually exceed a budget. Policies: ours (upper bounds), ours with point estimates (ablation: value of intervals), B1, and B2 = "always HistGradientBoosting".
  4. *Pareto:* precision / recall of the predicted Pareto set against the measured one.

## 5. Success criteria (decided before seeing results)

- Beats B1 on MAE for ≥ 3 of 5 targets and on within-dataset Spearman ρ for bal_acc.
- Empirical interval coverage within 0.85–0.95 for every target.
- Lower violation rate than the point-estimate ablation at comparable regret.

If these fail, that is a result and will be reported as such.

## 6. Scope limits and blockers

- **Single device.** All measurements so far come from one MacBook Pro (M4 Pro). With one device, `ψ(h)` is constant, so the "given device" claim is **not testable yet**. Testing it needs the same protocol run on ≥ 3 different machines (leave-one-device-out). The collector records the full hardware manifest per row so those runs can be merged later.
- Classification only; default hyperparameters only; CPU only (scikit-learn).
- `mem` is the peak RSS increase of the whole job after imports, so it includes the loaded dataset (shared by all models of that dataset) as well as the model's working set.

## 7. Interim results (2026-12-01, NOT final)

31 of 72 CC18 datasets (the *smallest* ones, since collection runs small-first), 276 (dataset, model) pairs, 0 failures, one device (M4 Pro), seed 0. Grouped 10-fold CV over datasets. The remaining datasets were still being collected in parallel, at lower priority.

| Target | MAE ours | MAE B1 | Spearman ρ ours | ρ B1 | 90% coverage | mean width |
|---|---|---|---|---|---|---|
| bal_acc (linear) | 0.173 | **0.149** | **0.37** | 0.27 | 0.855 | 0.74 |
| lat1 (log10) | **0.049** | 0.145 | 0.90 | 0.91 | 0.895 | 0.31 |
| lat256 (log10) | **0.068** | 0.175 | 0.94 | 0.93 | 0.917 | 0.39 |
| mem (log10) | **0.033** | 0.041 | 0.86 | 0.84 | 0.920 | 0.15 |
| train (log10) | **0.092** | 0.150 | 0.95 | 0.94 | 0.902 | 0.45 |

Decisions (204 dataset × budget cases):

| Policy | Mean regret | Violation rate | Abstain rate |
|---|---|---|---|
| ours, upper bounds | 0.024 | **0.00** | **0.78** |
| ours, point estimates | 0.023 | 0.21 | 0.11 |
| B1 medians | 0.041 | 0.20 | 0.08 |
| B2 always HistGradientBoosting | — | 1.00 | 0.03 |

Pareto set: precision 0.67, recall 0.72.

**Against the pre-registered criteria (§5), interim:**
1. MAE beats B1 on 4 of 5 targets, and within-dataset ρ beats it for bal_acc → **met**. *But absolute accuracy (MAE) is worse than B1*: the meta-features do not yet predict the accuracy *level* of an unseen dataset.
2. Coverage is 0.855–0.920 on all targets → **met**. bal_acc is at the edge of the range.
3. Zero violations vs 0.21, at equal regret → **met as written, but the criterion was under-specified.** It ignores abstention, and the conservative policy abstains in 78% of cases. Mostly that comes from the very wide bal_acc intervals (±0.37) and latency intervals (about ×2). A useful policy needs a better trade-off between violations and abstention. This gap is recorded here rather than fixed by editing §5 after seeing results.

Not yet known: whether this holds on the larger datasets, across seeds, or on other devices.

## 8. Results, protocol v1, device 1 (2026-12-01)

All 72 CC18 datasets, 648 jobs: 645 ok, 3 timeouts at 900 s (Devnagari-Script SVC, CIFAR_10 MLPClassifier, CIFAR_10 SVC), which are excluded. One device (M4 Pro), seed 0, grouped 10-fold CV over datasets. Full output: `results/tradeoff_cc18_m4pro_v1.json`; reproduce with `python -m mpa.engine.advisor.tradeoff data/meta_runs/Apple_M4_Pro_12c_24GiB_Darwin.jsonl`.

| Target | MAE ours | MAE B1 | Spearman ρ ours | ρ B1 | 90% coverage | mean width |
|---|---|---|---|---|---|---|
| bal_acc (linear) | 0.166 | **0.151** | **0.55** | 0.45 | 0.888 | 0.73 |
| lat1 (log10) | **0.082** | 0.289 | **0.84** | 0.81 | 0.921 | 0.52 |
| lat256 (log10) | **0.120** | 0.349 | **0.94** | 0.91 | 0.924 | 0.75 |
| mem (log10) | **0.102** | 0.294 | **0.88** | 0.83 | 0.940 | 0.70 |
| train (log10) | **0.198** | 0.530 | **0.95** | 0.93 | 0.915 | 1.12 |

Decisions (365 dataset × budget cases):

| Policy | Mean regret | Violation rate | Abstain rate |
|---|---|---|---|
| ours, upper bounds | 0.022 | **0.00** | 0.81 |
| ours, point estimates | **0.018** | 0.08 | 0.13 |
| B1 medians | 0.027 | 0.06 | 0.41 |
| B2 always HistGradientBoosting | 0.049 | 0.95 | 0.00 |

Pareto set: precision 0.66, recall 0.70.

**Against §5:**
1. **Met.** MAE beats B1 on 4 of 5 targets, by a factor of about 3 on the cost targets, and within-dataset ρ for bal_acc is 0.55 vs 0.45. The one loss is absolute bal_acc: the meta-features do not predict how hard an unseen dataset is better than a per-model median does.
2. **Met.** Coverage is 0.888–0.940 for every target.
3. **Met as written, not useful in practice.** Zero violations vs 0.08, at regret 0.022 vs 0.018, but the conservative policy abstains in 81% of cases. As noted in §7, the criterion ignores abstention. The intervals are too wide for joint upper-bound filtering: latency ±0.26 log10 (about ×1.8) and memory ±0.35 (about ×2.2).

**Measurement noise (test-retest).** The 12 smallest datasets (108 jobs) were re-measured on the same machine on the same day, sequentially, into `data/meta_runs_retest/`. The table shows the absolute difference between the two runs (log10 for costs):

| Target | median | p90 | max | vs. our MAE |
|---|---|---|---|---|
| bal_acc | 0.000 | 0.000 | 0.000 | deterministic (seed 0) |
| lat1 | 0.017 | 0.050 | 0.474 | 0.082 |
| lat256 | 0.008 | 0.095 | 0.391 | 0.120 |
| mem | 0.014 | 0.035 | 0.059 | 0.102 |
| train | 0.065 | 0.187 | 0.434 | 0.198 |

The typical noise is a small fraction of the prediction error, so most of the interval width comes from the predictor, not from measurement noise. Training time is the exception: its noise is about a third of the error, with a heavy tail. A few latency measurements differ by up to ×3, which shows timing outliers occur even on an idle machine.

What this supports: on one device, the cost of a default-configured scikit-learn model on an unseen tabular dataset can be predicted about 3× more accurately than per-model medians, with calibrated 90% intervals. What it does not support: absolute accuracy prediction, a usable conservative recommender, or any claim about other devices (§6).

## 9. Protocol v2 — registered 2026-12-01, before any v2 code was run

v1 (§8) found two weaknesses: absolute accuracy (MAE worse than B1) and an unusable conservative rule (81% abstention). v2 changes exactly two things; data, folds, models and everything else are as in v1.

**Change A, relative accuracy.** `bal_acc(d,m) = level(d) + rel(d,m)`, where `level(d)` is the mean bal_acc over the models measured on `d`. Two default random forests (`make_learner("rf")`, untuned): one predicts `level` from meta-features with **one row per dataset**, the other predicts `rel` from meta-features plus the model one-hot. The prediction is the sum of the two. The within-dataset ranking depends only on `rel`. The conformal interval is computed on the summed out-of-fold prediction, as before.

**Change B, risk-controlled decision rule.** For a margin `λ ∈ {0, 0.05, …, 1}`, a model is admitted if `pred_t + λ·q_t ≤ budget_t` (log10 scale) for both latency and memory. So λ = 0 is the point policy and λ = 1 is the v1 upper-bound policy. λ is chosen per outer fold, using training datasets only: their inner out-of-fold predictions are evaluated on budgets at the 10th, 20th, …, 90th percentiles of the training costs (81 combinations). The rule picks the smallest λ with `(violations + 1) / (picks + 1) ≤ ε`, where ε = 0.10 is the stated tolerated violation rate among picks. If no λ satisfies this, it uses λ = 1. This is an empirical calibration in the spirit of Learn-then-Test. It is not a finite-sample guarantee, because the cases within a dataset are dependent and violations need not be monotone in λ.

**v2 success criteria (decided now):**
1. bal_acc within-dataset ρ > 0.55 (v1) and bal_acc MAE ≤ B1.
2. Risk-controlled policy: violation rate ≤ 0.10, abstain rate ≤ 0.30, and mean regret ≤ the point policy's + 0.01.
3. Coverage still within 0.85–0.95 for every target.

v1 results stay as recorded; v2 is reported next to them.

## 10. Results, protocol v2 (2026-12-01)

Same 645 rows, folds and device as §8. Full output: `results/tradeoff_cc18_m4pro_v2.json`; reproduce with `python -m mpa.engine.advisor.tradeoff data/meta_runs/Apple_M4_Pro_12c_24GiB_Darwin.jsonl`. With `--v1`, the same code reproduces `results/tradeoff_cc18_m4pro_v1.json` exactly (checked).

| Target | MAE v1 | **MAE v2** | MAE B1 | ρ v1 | **ρ v2** | ρ B1 | coverage v2 | width v2 |
|---|---|---|---|---|---|---|---|---|
| bal_acc | 0.166 | **0.150** | 0.151 | 0.55 | **0.59** | 0.45 | 0.890 | 0.64 |
| cost targets | | unchanged from v1 (change A touches bal_acc only) | | | | | 0.915–0.940 | |

Decisions (365 cases):

| Policy | Mean regret | Violation rate | Abstain rate |
|---|---|---|---|
| ours, upper bounds (λ = 1) | 0.019 | 0.00 | 0.81 |
| ours, point (λ = 0) | 0.015 | 0.066 | 0.13 |
| **ours, risk-controlled, ε = 0.10 (registered)** | 0.015 | 0.066 | 0.13 |
| B1 medians | 0.027 | 0.065 | 0.41 |
| B2 always HistGradientBoosting | 0.049 | 0.95 | 0.00 |

Calibration chose λ = 0 in all 10 folds: on the training datasets the point policy already violated less than 10% of the time. **At the registered ε, change B therefore equals the point policy.**

*Exploratory, not registered* (ε chosen after seeing the registered result, reported to show that the knob works):

| ε | λ per fold | Regret | Violation rate | Abstain rate |
|---|---|---|---|---|
| 0.05 | 0.05 (all folds) | 0.020 | 0.026 | 0.17 |
| 0.02 | 0.05–0.15 | 0.021 | 0.015 | 0.28 |

Realized violations stayed below ε in all three settings.

**Against the v2 criteria (§9):**
1. **Met, narrowly on MAE.** ρ rose from 0.55 to 0.59. MAE 0.150 vs B1 0.151 is a tie rather than a win: the decomposition removed v1's loss on absolute accuracy, but the meta-features still predict dataset difficulty no better than a per-model median does.
2. **Met** (violations 0.066 ≤ 0.10, abstention 0.13 ≤ 0.30, regret equal to the point policy), **but trivially**, because λ = 0. The exploratory sweep shows the rule does trade abstention for violations as intended. Going from 81% abstention at zero violations to 17% abstention at 2.6% violations is the practical gain over v1.
3. **Met.** Coverage is 0.890–0.940.

Still open: absolute accuracy prediction, seeds, other devices.

## 11. More candidates: XGBoost and LightGBM — registered 2026-12-16, not yet measured

Gradient boosting libraries are a common first choice for tables, and the Advisor could not recommend them. `scripts/collect_meta.py` now also measures `XGBClassifier` and `LGBMClassifier` with their default settings. Protocol, folds, seed and decision rule stay as in v2 (§9); only the candidate set grows from 9 to 11.

**Condition for measuring.** The new rows are added to rows measured on 2026-12-01, so the machine must behave as it did then. Before collecting, `scripts/collect_meta.py --check` measures 24 known rows (LogisticRegression and HistGradientBoosting on the 12 smallest datasets) again. The median absolute difference in lat1 must be at most 0.05 log10 (the retest noise in §8 was 0.017, p90 0.050).

**First attempt, 2026-12-16: condition not met, nothing collected.** The laptop was in macOS low power mode, with other programs running.

| Target | signed median (log10) | median absolute | p90 |
|---|---|---|---|
| lat1 | +0.141 | 0.181 | 0.209 |
| lat256 | +0.148 | 0.183 | 0.214 |
| mem | +0.006 | 0.009 | 0.030 |
| train | −0.007 | 0.053 | 0.178 |

Balanced accuracy was identical in all 24 runs. Latency was about 1.4 times longer, which is more than the predictor's own error (0.082). Low power mode is the likely main cause, but it was not separated from the other load. The script now refuses to run in that mode, and the Advisor warns about it.

**Success criteria (decided now), on all 11 candidates:**
1. Within-dataset ρ for bal_acc, and MAE for the four cost targets, beat B1.
2. Coverage is within 0.85–0.95 for every target.
3. The risk-controlled policy has a violation rate ≤ 0.10 and an abstain rate ≤ 0.30.

The gain in the best reachable accuracy (best feasible model among 11 against 9) will be reported whatever it is.
