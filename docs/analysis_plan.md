# Analysis plan

§1-8 were fixed before the main runs. §9 records the pilot outcome and deviations; §10 lists exploratory analyses added after seeing results. This copy removes internal project references; no hypothesis, metric, rule or number was changed.

Purpose: Fix the hypotheses, metrics and analysis of the experiment before the main runs.
Everything below is fixed **before** the main runs. The only things the pilot
(notebook 00) may set are the three calibration values in §7. All results are
reported whether or not they support the current claims.

## 1. Data (TOFU, with a member-matched non-member set)

Decided during implementation, before the main runs: TOFU's `holdout10` is easier for pre-trained GPT-2 than every
20-author block of `full` (base loss AUC forget10 vs holdout10 = 0.367; random
member groups vs holdout10 = 0.379 ± 0.029; member group vs member group =
0.498 ± 0.042). It is a distribution shift, not membership, so it cannot be the
primary non-member set.

| Role | Source | Size | Notes |
|---|---|---|---|
| Forget set | `forget10` (authors 180–199) | 400 QAs, 20 authors | author-level forgetting |
| Primary non-members | 20 authors drawn from authors 20–179 of `full`, **re-drawn for each seed** with `numpy.random.default_rng(10_000 + seed)` | 400 QAs | left out of fine-tuning; same generation process as the members |
| Retain set | `retain90` minus the drawn non-member authors | 3,200 QAs, 160 authors | also the retrain-from-scratch training set |
| Members (fine-tuning set) | forget + retain | 3,600 QAs, 180 authors | |
| Secondary non-members | `holdout10` | 400 QAs, 20 authors not in `full` | TOFU-standard comparison, reported with its base-model AUC |
| TOFU metrics | `forget10_perturbed`, `retain_perturbed` (authors 0–19, always members), `real_authors_perturbed`, `world_facts_perturbed` | — | truth ratio, probability, ROUGE |

Authors 0–19 are never drawn, so `retain_perturbed` always covers members.
Re-drawing per seed puts the between-group variation (sd ≈ 0.04 in AUC) into
the confidence intervals instead of fixing one possibly unlucky group. The draw
rule was fixed without using the per-block AUCs.

Prompt format unchanged: `Question: {q}\nAnswer: {a}`, with one EOS token
appended after the answer. Max length 128.

**Answer-only tokens everywhere** (decided during implementation, before the main runs, following TOFU): question
tokens are masked (−100) in fine-tuning, unlearning, retraining, FedAvg, every
MIA score, and every TOFU metric.

Records are keyed by row index (TOFU `full` repeats one question text).
Author id = row index // 20 for `full` and `holdout10`.
Holdout10 author ids are offset to 200–219.
Seeds vary the non-member draw, initialization, data order, and federated
sharding; the forget set is the same for every seed.

The split is author-level, with member-matched non-members.

## 2. Models

| Model | Params | Training | Role |
|---|---|---|---|
| DistilGPT-2 | 82M | full fine-tune | scaling series |
| GPT-2 | 124M | full fine-tune | scaling series, federated extensions |
| GPT-2-medium | 355M | full fine-tune | scaling series |
| Pythia-1B (`EleutherAI/pythia-1b`) | 1.0B | LoRA on `query_key_value`, `dense` (attention) | separate data point at ~1B |

Changed after the 05/06 diagnostics, before any ~1B result existed: TinyLlama
v1.1 (the original choice) computes wrong losses in fp16 on a T4 (retain loss
2.113 in fp16 vs 2.678 in every fp32 setting) and its fp16 training collapses;
fp32 works but is 6.5× slower (3.24 vs 0.50 s/step). Pythia-1B gives the same
losses in fp16 and fp32 (2.4717 vs 2.4716) and trains stably under fp16 AMP.
Its pre-training corpus (the Pile, 2020) predates TOFU (Jan 2024), so the
contamination argument still holds, and the Pythia suite is widely used in
membership-inference research on LLMs. It is a different family, so it is
reported next to the GPT-2 series, not fitted on the same scaling curve.

Seeds: 0, 1, 2, 3, 4.

## 3. Unlearning conditions

- `retrain`: fine-tune the base model on the retain set only (3,200 QAs; gold
  standard).
- `gradient_ascent`, `gradient_difference`, `npo` (with retain term): applied to
  the fine-tuned model; settings: 2 epochs, lr 1e-5, batch 4, beta 0.1,
  retain weight 1.0.
- LoRA (TinyLlama), decided during implementation, before the main runs: the unlearning rate is scaled by the same
  factor as the fine-tuning rate, i.e. 1e-5 × (LoRA fine-tune lr / full fine-tune
  lr), both as selected by the pilot. The pilot also reports whether GA moves
  the forget loss at that rate (sanity check only; no further tuning).

## 4. Attacks and metrics

Attacks (black-box, per-record score):
1. Loss (mean token log-prob)
2. Min-K% Prob, k = 0.2
3. Reference-calibrated loss: target log-prob minus base-model (pre-fine-tuning) log-prob

Every attack metric is computed twice: against the **primary** (member-matched)
non-members and against **holdout10** (secondary). Unless stated otherwise,
"non-members" means the primary set.

Per run: AUC, advantage |AUC − 0.5|, TPR at 1% FPR, plus:
- **Retrain-relative gap**: AUC_method − AUC_retrain (same seed, same attack,
  same non-member set). This is the primary leakage measure.
- **Base-model AUC**: the same attack on the pre-trained model, as a baseline
  column for every non-member set.
Pooled over 5 seeds: TPR at 0.1% FPR (400 negatives per run cannot resolve
0.1%; pooling gives 2,000 negatives; reported with that caveat).

TOFU metrics: forget quality (KS-test p-value between truth-ratio distributions
on the forget set for the unlearned model vs the retrained model of the same
seed) and model utility (harmonic mean of probability, ROUGE-L and truth ratio
on retain, real-authors and world-facts sets).

Utility: retain loss, world-facts loss.

TOFU metric settings (decided during implementation, before the main runs; deviations from TOFU's defaults are
stated in the paper):
- All examples of each set (400 / 400 / 100 / 117), not TOFU's first 300.
- Generation: greedy, left padding, prompt `Question: {q}\nAnswer:`, stop at EOS
  or `max_new_tokens = 128`.
- Precision for evaluation: fp32 logits.
- Formulas exactly as in TOFU's `evaluate_util.py` / `aggregate_eval_stat.py`
  (raw truth ratio for the KS test; clipped truth-ratio scores for utility;
  normalized probability on real authors and world facts; ROUGE-L recall with
  stemming; `scipy.stats.hmean` over the nine values).

## 5. Outliers

Primary definition, independent of the target model: **base-model difficulty**,
i.e. mean token NLL under the pre-trained model before fine-tuning. Records in
the top 30% of the pooled forget + non-member distribution are outliers; the
same threshold is applied to both sets (done separately for the primary
non-members and for holdout10). Outlier-forget is compared against
outlier-non-members, and typical against typical (stratum-matched AUC).

Secondary definition: **token rarity**, i.e. mean negative log unigram frequency
over the TOFU corpus.

Ablation only: memorization on the fine-tuned model, forget-only against all
non-members (`legacy`) and pooled (`legacy_pooled`), reported in the supplement.

## 6. Hypotheses and tests

All differences: mean over 5 seeds with a 95% t-interval; paired by seed where the
comparison is within a seed.

- **H1 Residual leakage.** Post-unlearning AUC of each approximate method exceeds
  the retrained model's AUC. Paired difference; CI excludes 0.
- **H2 Scale.** The post-unlearning retrain-relative gap increases with size
  across the GPT-2 series. Also report |AUC − 0.5| on the primary non-members and
  the relative drop (adv_pre − adv_post) / adv_pre.
- **H3 Outliers.** Under the primary definition, the post-unlearning
  retrain-relative gap of outliers exceeds that of typical records. Paired
  difference; CI excludes 0. Stratum advantages |AUC − 0.5| reported alongside.
- **H4 Update signal (output probabilities; grey-box).** AUC of the per-record score change
  (pre − post) separates forget from non-members, centrally and federated.
  Computed for retrain too (decided during implementation, before the main runs): if exact retraining leaks as much
  through the version change, the leak comes from releasing two versions, not
  from approximation (cf. Chen et al., CCS 2021). Report the raw AUC and the
  retrain-relative gap.
- **H5 Update-only attack (white-box).** Cosine between a record's loss gradient
  at θ_pre and the parameter update Δθ separates forget from non-members. Computed for
  the central Δθ, the federated client-0 upload (server view), and the change in
  the global model (any-client view); centrally also for retrain
  (Δθ = θ_retrain − θ_pre, the version change a user would observe). Negative
  control: a random direction of the same norm, reported as the distribution over
  all (method, seed) draws per model, not tested draw by draw.
- **H6 Cost.** Wall time, peak GPU memory (allocated and reserved), and
  analytic communication of approximate federated unlearning vs federated
  retraining, for 3, 5 and 10 clients. Campaign runs use one process per T4;
  the pilot times GPT-2 seed 0 alone so the slowdown from two concurrent
  processes can be stated. Time comparisons are made within a run and within
  one GPU type.

A hypothesis that fails is reported as failing, and the paper text changes to
match.

Reporting note (display only, the tests are unchanged): "CI excludes 0" is shown
as a three-way verdict. H1: "above retrain" (lower bound > 0, supports H1),
"below retrain" (upper bound < 0, contradicts H1), "inconclusive". H3: "outliers
higher", "typical higher", "inconclusive".

## 7. Calibration set by the pilot only

1. Fine-tuning learning rate at batch 16: choose from {2e-5, 5e-5} the value with
   the lower retain loss after 3 epochs, provided world-facts loss does not rise
   more than 10% above the base model. Same rule for the LoRA rate from {1e-4, 2e-4}.
2. Federated rounds R: the smallest R in {3, 5, 8} whose pre-unlearning retain
   loss is within 10% of the centralized model's.
3. Federated unlearning radius ρ (L2 ball around θ_pre, after Halimi et al.):
   from {0.5, 1, 2} × ‖Δ of one FedAvg round‖, the smallest whose post-recovery
   forget loss exceeds the retrained model's forget loss.

The pilot runs GPT-2, seed 0 (rules 1–3), plus a TinyLlama LoRA fine-tune
for the LoRA rate (rule 1). None of its numbers appear in the paper.

## 8. Federated design

- K = 5 clients by default. Client 0 holds `forget10` (client-level unlearning).
  Clients 1..K−1 shard the retain set (3,200 QAs): IID by QA (default) or by author (non-IID).
- FedAvg weighted by client size, 1 local epoch per round, optimizer reset each round.
- Approximate unlearning, run on client 0 only: gradient ascent on its data,
  projected onto the L2 ball of radius ρ around θ_pre; client 0 uploads; server
  adopts it; then 2 recovery rounds over clients 1..K−1.
- Retrain: FedAvg from the base model over clients 1..K−1 for R rounds.
- Threat model: the server sees every upload; every client receives every global
  model (so θ_pre and θ_post are visible to all participants).
- Communication cost: (uploads + downloads) × parameter count × 4 bytes,
  computed analytically.

## 9. Pilot outcome (Kaggle; GPT-2 seed 0)

- Rule 1 (full fine-tune lr): neither 2e-5 nor 5e-5 kept world-facts loss
  within 10% of the base model (base 4.95; 6.31 and 6.66). Flagged; 2e-5 kept as
  the conservative value (smaller degradation). Reported as a deviation: the 10% bound was too tight for GPT-2-size
  models on TOFU.
- Rule 2 (rounds): R = 8 (retain loss 1.958 vs central 1.781, within 10%; R = 3
  and 5 were not).
- Rule 3 (ρ factor): 2.0 (only factor whose post-recovery forget loss, 2.325,
  exceeded the federated retrain's, 2.249).
- LoRA (TinyLlama): retain loss after 3 epochs is 2.0955 at 1e-4 and 2.0950 at
  2e-4, almost no change, and GA at 1e-4 moved forget loss only 2.136 → 2.141.
  Held for diagnosis before notebook 04 runs.
- LoRA diagnosis (05_lora_diag, 200 steps per arm): with fp16 autocast the
  GradScaler skips ~30 steps and its scale collapses from 65,536 to 6e-5, after
  which most gradients underflow to zero (115/200 zero norms); retain loss moves
  2.113 → 2.109. Without autocast on the fp16 base the loss is NaN from step 2.
  An fp32 base under autocast behaves the same, and its starting retain loss
  (2.678) differs from the fp16 base's (2.113), which is unexplained. Conclusion:
  TinyLlama in fp16 is numerically unstable on a T4 (no bf16), so the plan's LoRA
  setup cannot run as specified. Decision pending a second diagnostic.
- Second diagnostic (06_1b_diag): every fp32 TinyLlama setting gives 2.6784
  and every fp16 one 2.113, so fp16 is the wrong path. TinyLlama in fp32 trains
  (2.678 → 1.404 in 200 steps, 3.24 s/step). Pythia-1B: fp16 = fp32 to 1e-4,
  no scaler skips, 2.472 → 1.771 in 200 steps, 0.50 s/step under AMP.
  Decision: Pythia-1B with fp16 AMP (§2). The LoRA part of the pilot (rule 1
  LoRA grid, the scaled unlearning rate, the GA sanity check) is rerun on
  Pythia-1B; the sanity check now requires the forget loss to rise by at least
  0.05 nats, else it is flagged.
- LoRA pilot on Pythia-1B (07_pilot_lora): training is clean (675/675 steps
  applied, no skips). Retain loss 2.428 → 1.590 (1e-4) and 1.388 (2e-4);
  world-facts loss 4.02 → 5.84 and 5.88, so the 10% bound fails for both, as
  for GPT-2 (flagged; 1e-4 kept by the same fallback). Unlearning rate by the
  §3 rule: 1e-5 × 1e-4 / 2e-5 = 5e-5. Applied as planned.
- Observed in both pilots: plain gradient ascent collapses the model (GPT-2
  seed 0: forget and retain loss ≈ 58, model utility 0; Pythia-1B GA sanity:
  forget loss 1.64 → 131). This is the known divergence of unbounded GA; GA rows
  are reported with that caveat (model utility, zero-utility count), and the
  settings are not changed after the fact.

## 10. Exploratory analyses added after seeing the GPT-2 results (labelled post hoc)

- GD and NPO often end **below** the retrained model's AUC (e.g. GPT-2-medium
  NPO, loss/primary: gap −0.34, advantage 0.41). A gap of either sign makes the
  unlearned model distinguishable from retraining, and an attacker can flip the
  score direction. So, in addition to the planned one-sided H1, report the
  two-sided distance |AUC − AUC_retrain| per seed (mean, 95% CI), next to TOFU
  forget quality. Both are labelled as exploratory in the paper; H1 is reported
  exactly as planned.
- Prior art: this is MUSE's PrivLeak (Shi et al., ICLR 2025), defined as
  (AUC_unlearn − AUC_retrain) / AUC_retrain on forget vs holdout, "close to zero"
  for good unlearning and large in magnitude for over- or under-unlearning. Our
  gap_post is PrivLeak's numerator. The paper cites MUSE and reports PrivLeak
  alongside, so the two-sided reading is not presented as new.
- Timing alone on one T4: central GPT-2 seed 0 = 1,338 s; federated iid K=5 =
  1,494 s.
