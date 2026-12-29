# RL4LLM Experiments Archive (E0–E8)

Full experimental protocol, E0 data decontamination audit, raw 72-run CSV (`experiments.csv`), and complete numerical tables for the blog post [**Reinforcement Learning for Large Language Models**](https://maosong.website/blog/rl4llm/).

- Raw 72-run metrics: [`experiments.csv`](./experiments.csv)

---

## 1. Unified Control Protocol & E0 Data Audit

### Control Protocol

- **Base Models**: **Tier-S** `Qwen3-1.7B-Base` (68 runs, $L_{\max}=3072$); **Tier-M** `Qwen3-4B-Base` (4 runs, $L_{\max}=4096$). Deliberately avoided `Qwen2.5-Math` (which can improve even under random/wrong rewards and confound algorithm comparisons).
- **Cleaned Mixed Training Pool (Pool B)**: **9,067 problems** (cleaned `MATH Lv3–5` 4,765 + `4B-Base`-screened mixed-group `DAPO-17k-en` 4,302), plus fixed `dev` (256) and `probe` (256) splits. Initial mixed-group ratio: **55.4%** on 1.7B (no same-model selection bias) and **86.9%** on 4B.
- **Budget Alignment**: Strictly **512 trajectories per step** ($\text{prompts} \times G = 512$) for **300 steps** (153,600 trajectories per run); `vLLM` rollout ($T=1.0, p=1.0$) + `FSDP BF16` training, $\text{lr}_{\text{actor}}=10^{-6}$, $\text{lr}_{\text{critic}}=5\times 10^{-6}$, $\gamma=1.0$, `math-verify` 0/1 rule reward (truncated responses scored 0, no format reward).
- **Offline Evaluation Suite (630 problems)**: `MATH-500` (500) + `AIME24` (30) + `AIME25` (30) + `AIME26` (30; also reporting `AIME26-29` with 1 DAPO overlap removed) + `AMC23` (40). Core arms run across 3 seeds, reporting `mean ± SD` and paired bootstrap 95% CI relative to same-scale `G0`.

```yaml
# Unified RL4LLM Control Protocol (E0-E8, 72 runs, verl + vLLM + FSDP BF16)
model_and_data:
  tier_s_model: "Qwen/Qwen3-1.7B-Base" # 68 runs, L_max = 3072
  tier_m_model: "Qwen/Qwen3-4B-Base"   #  4 runs, L_max = 4096
  train_pool_b: "9,067 cleaned problems" # MATH Lv3-5 (4,765) + 4B-screened DAPO-17k-en (4,302)
  eval_suite: "630 problems" # MATH-500 (500) + AIME24/25/26 (90) + AMC23 (40)
  reward: "math-verify 0/1" # deterministic, truncated -> 0, no format reward
  sampling: { temperature: 1.0, top_p: 1.0 }

budget_alignment:
  trajectories_per_step: 512 # prompts x G = 512 strictly invariant
  total_steps: 300 # 153,600 trajectories per run
  actor_lr: 1.0e-6
  critic_lr: 5.0e-6 # E4 / E5 / E6 PPO arms only
  gamma: 1.0
  seeds: [0, 1, 2]
```

### E0 Data Cleaning & Decontamination Findings

1. **Raw `DAPO-Math-17k` duplicates & leakage**: Raw parquet contains **1,791,700 rows** (~100× duplication). Exact dedup yields 17,188 problems, which still contain **992 normalized near-duplicates**, **49 conflicting-answer groups**, **2,734 Chinese problems** (including proofs/yes-no labeled `0`), **552 `[asy]` diagram problems**, **21/40 (52.5%) AMC23 paraphrase leaks**, and **18 MATH-500 leaks**.
2. **Base rollout screening (285,616 trajectories)**: On unfiltered `DAPO-17k-en` (12,822 problems), `1.7B-Base` gets **73.97% all-wrong (0/8)** (only 3,335 problems provide gradient signal), wasting 2.5× sampling budget; hence Pool B balances signal density and competition difficulty.
3. **AIME26 cross-check**: Merged `MathArena/aime_2026` and `math-ai/aime26` (30/30 exact answer match, 0 conflicts); found 1 overlap (`idx=0`, answer `277`) with `train_dapo`, so tables report both `AIME26 (30)` and `AIME26-29 (clean)`.

### Unbiased `pass@k` Estimator (E1)

For each problem we sample $n = 256$ independent completions ($T=1.0, p=1.0$), count correct completions $c$, and compute the unbiased Codex estimator (Chen et al., 2021):

$$\widehat{\text{pass}@k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}.$$

---

## 2. E1–E5 Complete Tables

### E1 · 10 Anchor Models `pass@1..256` (590 problems × 256 samples)

| Model | MATH-500 `pass@1` | `pass@16` | `pass@64` | **`pass@256`** (Solved) | AIME-90 `pass@1` | `pass@16` | `pass@64` | **`pass@256`** (Solved) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_4B` | 35.9% | 86.8% | 94.1% | 97.2% (486/500) | 2.0% | 18.3% | 35.1% | **54.4% (49/90)** |
| `4B GRPO (G0)` | **79.3%** | **92.5%** | **95.4%** | **97.4% (487/500)** | 12.3% | **29.9%** | **38.4%** | 47.8% (43/90) |
| `4B PPO (MC+W20)` | 78.4% | 90.7% | 93.4% | 95.4% (477/500) | 11.6% | 27.3% | 36.8% | 48.9% (44/90) |
| `4B GRPO+A1N1` | 78.2% | 92.0% | 94.8% | 96.0% (480/500) | **12.8%** | 27.4% | 37.2% | 48.9% (44/90) |
| `Base_1p7B` | 26.6% | 79.0% | 90.8% | 95.8% (479/500) | 0.6% | 7.9% | 20.3% | 38.9% (35/90) |
| `1.7B GRPO (G0)` | 66.9% | 88.3% | 92.5% | 95.8% (479/500) | 5.0% | 21.7% | 32.7% | **47.8% (43/90)** |
| `1.7B PPO (MC+W20)` | 66.3% | 87.9% | 92.6% | 95.8% (479/500) | 5.4% | 21.9% | **33.4%** | 46.7% (42/90) |
| `1.7B N1` | 67.8% | 88.3% | 93.1% | 96.0% (480/500) | 4.7% | 21.2% | 30.9% | 42.2% (38/90) |
| `1.7B A1N1C2` | **69.0%** | **89.8%** | 93.3% | 95.4% (477/500) | **5.9%** | **22.3%** | 30.4% | 38.9% (35/90) |
| `1.7B DPPO-TV (C3)` | 68.2% | **89.8%** | **94.0%** | **97.0% (485/500)** | 5.7% | 22.1% | 33.2% | 45.6% (41/90) |

### E2b · Prefix-Tree MDP Overestimation Bias ($V^*(s_0)=0.5$, 10 seeds × 5,000 trials)

| $\sigma$ | $T$ | $\|V\|=2$ | $\|V\|=128$ | $\|V\|=1{,}024$ | $\|V\|=32{,}768$ | Clipped `[0,1]` ($\|V\|=32{,}768$) | Double-Q ($\|V\|=32{,}768$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | 1 | +0.0057 | +0.0260 | +0.0325 | +0.0413 | +0.0413 | -0.0000 |
| 0.01 | 16 | +0.0901 | +0.4152 | +0.5196 | +0.6615 | **+0.5000 (saturated)** | +0.0001 |
| 0.01 | 64 | +0.3611 | +1.6603 | +2.0787 | **+2.6458** | **+0.5000 (saturated)** | +0.0002 |
| 0.05 | 16 | +0.4507 | +2.0758 | +2.5980 | **+3.3074** | **+0.5000 (saturated)** | +0.0007 |
| 0.05 | 64 | +1.8054 | +8.3017 | +10.3935 | **+13.2291** | **+0.5000 (saturated)** | +0.0010 |

### E3a / E3b · Gradient Variance Probes & 3-Seed Baseline Evaluation (Tier-S 1.7B, $K=1, G=4$)

| Checkpoint | Accuracy | `raw` | `ema` | `loo` (Prompt) | `critic_v` ($R-V$) | `gae_0.95` (biased) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0 Base | 19.70% | 1.000× | **1.080×** | **1.282×** | — | — |
| Step 300 GAE95 | 51.09% | 1.000× | 0.914× | **0.581×** | **0.532×** | 0.005× (`cos=-0.069`) |
| Step 300 PPO-MC | 58.82% | 1.000× | 0.517× | **0.263×** | **0.328×** | 0.004× (`cos=+0.042`) |

| Arm (3 seeds) | MATH-500 `greedy` | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | AIME24 | AIME25 | AIME26 (29) | AMC23 | Avg Len |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E3_Raw4` | 68.3 ± 0.7% | 63.2 ± 0.9% | -3.8 [-5.3, -2.2] | 5.8% | 3.1% | 2.6% (1.7%) | 37.3% | 813 |
| `E3_EMA4` | 67.5 ± 0.2% | 65.5 ± 0.5% | -1.6 [-2.9, -0.3] | 6.1% | 3.1% | 2.9% (1.9%) | 38.1% | 603 |
| `E3_LOO4` | **69.9 ± 0.5%** | **66.1 ± 0.3%** | -0.9 [-2.2, +0.3] | **7.1%** | **3.8%** | **3.6% (2.8%)** | **39.1%** | 665 |

### E4b · GAE $\lambda$ & Critic Warmup Evaluation (Tier-S 1.7B)

| Arm | Config | Seeds | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | AIME24 | AIME25 | AIME26 (29) | AMC23 | Avg Len |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E4_TD0` | $\lambda=0.0, K=1$ | 3 | **0.0 ± 0.0%** | -67.0 [-70.2, -63.8] | 0.0% | 0.0% | 0.0% | 0.0% | 198 |
| `E4_GAE90` | $\lambda=0.90, K=1$ | 1 | **15.9%** | -50.8 [-54.6, -47.1] | 0.6% | 0.2% | 0.0% | 13.9% | 11 |
| `E4_GAE95` | $\lambda=0.95, K=1$ | 3 | **45.8 ± 18.8%** | -21.2 [-41.8, -6.3] | 1.9% | 0.9% | 1.0% (0.8%) | 21.3% | 277 |
| `E4_Warm20` | $\lambda=0.95, K=1$, W20 | 1 | **54.3%** | -12.4 [-14.6, -10.3] | 0.6% | 0.6% | 0.2% (0.2%) | 26.4% | 403 |
| `E4_MC` | $\lambda=1.0, K=1$ | 1 | **64.8%** | -2.0 [-3.3, -0.7] | 7.3% | 4.6% | 2.1% (1.7%) | 35.9% | 667 |
| `E5_PPO4_MC_W20` | **$\lambda=1.0, K=4$, W20** | 3 | **66.5 ± 0.3%** | **-0.5 [-1.6, +0.6]** | **8.0%** | **4.7%** | **4.2% (3.2%)** | **42.1%** | 678 |

### E5a / E5c · Sample Reuse $K \times$ Clipping & KL Placement (Tier-S 1.7B)

| $K$ | Unclipped IS ($\lambda=0.95$) | PPO Clip $\epsilon=0.2$ ($\lambda=0.95$) | PPO Clip + MC+W20 | Failure Mode |
| :---: | :---: | :---: | :---: | :--- |
| $K=1$ | 45.8 ± 18.8% | 45.8 ± 18.8% | 64.8% (`E4_MC`) | On-Policy baseline |
| $K=4$ | **18.4 ± 19.8%** (len=47) | 41.8 ± 7.0% (len=211) | **66.5 ± 0.3%** (len=678) | Unclipped IS: 1 seed collapsed to 0, 1 to 15.9% |
| $K=8$ | **0.0%** (len=3045, ent=1.71) | 45.8% (len=205) | — | Unclipped IS: entropy explosion + max-len collapse |
| $K=16$ | **0.0%** (len=1) | **0.0%** (len=3071, cap=99.97%) | — | Exceeded trust-region limit |

| Algorithm | KL Setting | MATH-500 `avg@16` | $\Delta$ vs Baseline | Avg Len |
| :--- | :--- | :---: | :---: | :---: |
| PPO ($\lambda=0.95, K=4$) | $\beta = 0$ / `loss (k3) 0.01` / **`reward (k1) 0.01`** | 41.8% / 40.0% / **0.0%** | — / -1.8 / **-41.8 pp** | 211 / 129 / **1** |
| GRPO ($G=8, K=4$) | $\beta = 0$ / `loss (k3) 0.001` / **`loss (k3) 0.04`** | **67.0%** / 66.1% / **59.4%** | — / -0.6 / **-7.3 pp** | 795 / 739 / 701 |

---

## 3. E6–E8 Complete Tables

### E6a · PPO vs. GRPO System Cost & Accuracy

| Scale | Arm | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | AIME24/25/26 | AMC23 | Peak VRAM Alloc/Res (GB/GPU) | Step Time (s) | Compute (GPU·h/run) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.7B** | `GRPO G0` (3s) | **67.0 ± 0.3%** | — | 8.1 / 4.2 / 3.5% | 38.9% | **24.2 / 26.3** | **40.5s** | **6.71** |
| **1.7B** | `PPO4 MC+W20` (3s) | 66.5 ± 0.3% | -0.5 [-1.6, +0.6] | 8.0 / 4.7 / 4.2% | **42.1%** | 33.8 / 38.2 (+40%) | 53.0s | 8.79 (+31%) |
| **1.7B** | `PPO4 GAE95` (3s) | 41.8 ± 7.0% | -25.2 [-32.2, -18.4] | 1.1 / 0.3 / 0.5% | 21.7% | 33.7 / 39.0 | 25.5s\* | 5.83\* |
| **1.7B** | `PPO4 G=8` (3s) | 43.4 ± 2.3% | -23.6 [-27.3, -20.2] | 1.5 / 0.4 / 0.5% | 22.7% | 33.9 / 39.2 | 47.5s | 9.29 |
| **4B** | `GRPO G0` | **78.7%** | — | **14.8** / 9.2 / **14.6%** | 55.5% | **27.6 / 30.1** | **51.1s** | **17.05** |
| **4B** | `PPO4 MC+W20` | 78.4% | -0.2 [-2.0, +1.5] | 7.7 / **16.0** / 11.0% | **61.7%** | 39.7 / 44.2 (+44%) | 59.0s | 19.59 (+15%) |
| **4B** | `GRPO+A1N1` | 78.5% | -0.2 [-2.0, +1.6] | **15.0** / 10.6 / 11.5% | 54.1% | **27.6 / 30.1** | **45.8s** | **15.39** |

### E6b · Group Size $G$ Sweep (1.7B, fixed $\text{prompts} \times G = 512$)

| Arm | $G \times \text{Prompts}$ | Zero-Variance Groups (All-0 + All-1) | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | AIME24/25/26 | AMC23 | GPU·h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E6_Group2` | $2 \times 256$ | **77.1%** (41.0% + 36.1%) | 66.3% | -0.4 [-1.7, +0.9] | 7.7 / 3.8 / 2.5% | 39.4% | 6.50 |
| `E6_Group4` | $4 \times 128$ | **58.8%** (30.5% + 28.3%) | **67.7%** | +1.0 [-0.2, +2.1] | 6.0 / 5.2 / 3.5% | 39.1% | 6.74 |
| `E6_G0` (3s) | $8 \times 64$ | **44.6%** (22.3% + 22.3%) | 67.0 ± 0.3% | — | 8.1 / 4.2 / 3.5% | 38.9% | 6.71 |
| `E6_Group16` | $16 \times 32$ | **33.5%** (15.9% + 17.6%) | 67.5% | +0.8 [-0.7, +2.1] | 8.1 / 4.4 / 3.1% | **42.3%** | **6.37** |

### E7 · Modern Variants Single-Knob & Recipe Ablations (Tier-S 1.7B)

| Dimension | Arm | Change vs `G0` | Seeds | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | AIME24/25/26 (29) | AMC23 | Correct/Wrong Len | Cap Hit | Final Entropy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `G0` | GRPO ($\sigma_G$ + `seq/tok` + $\epsilon=0.2$) | 3 | 67.0 ± 0.3% | — | 8.1 / 4.2 / 3.5 (2.6)% | 38.9% | 542 / **1309** | **8.39%** | 0.044 |
| Advantage | `A1` | w/o $\sigma_G$ | 3 | 67.0 ± 0.3% | -0.0 [-1.2, +1.1] | 7.9 / 3.7 / 4.5 (2.6)% | 37.4% | 513 / 1188 | 6.51% | 0.050 |
| Advantage | `A2` | RLOO adv | 1 | 66.9% | +0.1 [-1.4, +1.6] | 8.8 / 3.8 / 2.7 (1.7)% | 38.3% | 545 / 1219 | 5.71% | 0.050 |
| Advantage | `RFPP_G1` | REINFORCE++ ($G=1$) | 1 | 66.3% | -0.4 [-1.9, +1.1] | 6.5 / 5.8 / 2.5 (0.9)% | 38.1% | 538 / 1091 | 3.74% | 0.045 |
| Length Norm | **`N1`** | **`token-mean` (DAPO)** | 3 | **68.4 ± 0.4%** | **+1.4 [+0.3, +2.5] \*** | 6.9 / 5.2 / 3.1 (1.8)% | 39.9% | 543 / **1151** | **4.25%** | 0.043 |
| Length Norm | **`N2`** | **`÷ L_max` (Dr.GRPO)** | 1 | **68.3%** | **+1.5 [+0.1, +3.0] \*** | **11.5 / 7.7 / 5.8 (4.5)%** | 39.7% | 672 / 1296 | **3.01%** | 0.017 |
| Trust Region | `C1` | `clip-higher 0.28` | 3 | 65.8 ± 0.8% | -1.2 [-2.7, +0.3] | 7.8 / 3.3 / 1.9 (1.3)% | 40.1% | 544 / 1232 | 4.01% | **0.363** |
| Trust Region | **`C2`** | **CISPO ($\epsilon=0.2$)** | 3 | **68.1 ± 1.0%** | +1.1 [-0.3, +2.6] | 9.0 / 4.9 / 3.4 (2.2)% | 41.7% | 555 / 1287 | 6.12% | **0.088** |
| Trust Region | **`C2u2`** | **CISPO (upper=2)** | 1 | **68.1%** | **+1.4 [+0.1, +2.6] \*** | 9.8 / 4.8 / 4.6 (3.0)% | 39.1% | 556 / 1166 | 4.19% | 0.093 |
| Trust Region | **`C3_0.05`** | **DPPO-TV ($\delta=0.05$)** | 1 | **68.5%** | **+1.7 [+0.5, +3.0] \*** | 9.0 / 5.4 / 4.4 (3.7)% | 42.5% | 553 / 1192 | 4.57% | **0.119** |
| Recipe | `A1N1` | `A1 + N1` | 3 | 67.1 ± 0.5% | +0.1 [-1.0, +1.3] | 8.3 / 4.9 / 3.8 (2.5)% | 40.3% | 532 / **932** | **1.41%** | 0.044 |
| Recipe | `N1C1` | `N1 + C1` | 1 | 64.9% | -1.9 [-3.4, -0.4] \* | 6.7 / 3.8 / 3.1 (2.2)% | 39.2% | 506 / 1004 | 2.13% | 0.398 |
| Recipe | `R_dr` | `A1 + N2` (Dr.GRPO) | 1 | 67.4% | +0.6 [-0.8, +2.0] | 7.7 / 6.5 / 4.6 (2.4)% | 40.0% | 513 / 959 | 1.92% | 0.011 |
| Recipe | **`A1N1C2`** | **`A1 + N1 + CISPO`** | 1 | **69.0%** | **+2.2 [+0.9, +3.5] \*** | 9.8 / 3.5 / 3.8 (3.7)% | 43.1% | 694 / 1255 | **1.67%** | **0.099** |
| Recipe | **`R_cispo`** | **`CISPO + N1 + 0.28`** | 1 | **69.2%** | **+2.5 [+1.0, +4.0] \*** | **11.0** / 2.7 / 3.8 (2.4)% | **44.8%** | 738 / 1417 | 4.61% | **0.092** |

### E8 · Tier-M (`Qwen3-4B-Base`, $L_{\max}=4096$) Summary

| Model / Arm | MATH-500 `greedy` | MATH-500 `avg@16` | $\Delta$ vs `G0` (95% CI) | MATH-500 `pass@8` | AIME24 | AIME25 | AIME26 (29) | AMC23 | Avg Len | GPU·h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_4B` | 60.0% | 35.8% | — | 78.7% | 2.9% | 1.2% | 1.5% (0.9%) | 19.1% | 587 | — |
| `E5_PPO4` (GAE95) | 65.4% | 66.7% | -11.9 [-14.7, -9.3] | 77.8% | 4.4% | 0.8% | 2.1% (0.9%) | 40.0% | 222 | 16.7 |
| **`E5_PPO4_MC_W20`** | **78.6%** | 78.4% | -0.2 [-2.0, +1.5] | 88.6% | 7.7% | **16.0%** | 11.0% (8.0%) | **61.7%** | 585 | 19.6 |
| **`E6_G0` (GRPO)** | 77.8% | **78.7%** | — | 89.6% | 14.8% | 9.2% | **14.6% (11.8%)** | 55.5% | 789 | 17.1 |
| **`E7_A1N1`** | 77.4% | 78.5% | -0.2 [-2.0, +1.6] | **90.0%** | **15.0%** | 10.6% | 11.5% (9.1%) | 54.1% | 741 | **15.4** |
