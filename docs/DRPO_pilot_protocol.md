# DRPO Pilot Protocol

## 0. Purpose

**Standalone document.** Supersedes v1–v14. Mechanism validation, not a benchmark run. Performance is read only after §8's mechanism questions are answered. Setting (offline/online) and backbone (TD3/SAC) are not decided by this pilot — §13.

Depends on `DRPO_implementation_spec.md` (Tier 1 acceptance tests pass before Stage 0).

**User-supplied fields:** official TD3 repo + pinned commit hash, conda/environment spec, exact environment version strings. Seed values and step counts below are concrete recommended defaults (implementation spec §10).

**Binding-defaults principle.** Defaults in this document are binding for the reference pilot as written. Any compute-budget override must be written into a new frozen run manifest before the affected stage begins; once a stage has started, its steps, seeds, diagnostic cadence, batch sizes, and thresholds cannot be changed. "Adjustable" elsewhere in this document means adjustable at manifest-freeze time, never mid-run or after seeing partial results.

**Unresolved-field abort rule.** Before Stage 0, every `[USER-SUPPLIED]` field (implementation spec §0) must be resolved in the frozen environment manifest. If any remains unresolved, the runner aborts with `ABORT_UNRESOLVED_STATIC_FIELD` and Stage 0 does not start.

---

## 1. Staging Overview

```
Stage 0   Toolchain/instrumentation sanity        (mechanical checklist, no geo critics)
Stage 1   Geometry substrate development           (Pass A raw → Pass B fixed-window ε_scale freeze)
Stage 2   Substrate health check & freeze           (λ-independent v_raw, per-seed majority)
Stage 3A  Frozen operator smoke test                (λ→R→usefulness→c→matched-rate→η̄ screen, in that order)
Stage 3B  Actor realization smoke test               (actor copies, seed-majority, hard safety veto)
Stage 4A  Mechanism screen                          (fresh run, 9 arms, 3 seeds)
Stage 4B  Confirmatory pilot                        (fresh run, 9 arms, 5 seeds)
Stage 5A  Ant Fixed-Substrate Transfer Check & Calibration
Stage 5   Replication                               (Ant, only if 4B passes and 5A succeeds)
```

No run switches substrate, gate constants, λ, ε_scale, η̄, or actor LR mid-training. Everything is frozen by the end of Stage 3B (Walker2d) / Stage 5A (Ant).

---

## 2. Stage 0 — Toolchain/Instrumentation Sanity

Not a TD3-correctness check — the base path is official, unmodified code. Checks environment/toolchain sanity and our own logging/eval/RNG scaffolding, using the **fully mechanical pass checklist** in `DRPO_implementation_spec.md` §12 (no subjective "looks reasonable" judgment calls — exception-free completion, no NaN/Inf anywhere, no bound violations, replay/update counts as expected, evaluation episodes terminate normally with finite return, checkpoint save/restore reproduces identical actions; **return improvement is not checked**).

**Scope:** seeds 0, 1 (implementation spec §10), 100k steps. **Not reused as "Arm 1" later** — Arm 1 reruns fresh in Stage 4A/4B at whatever code revision is current then.

---

## 3. Stage 1 — Geometry Substrate Development

Base critics via official code; shadow-geo critics added; no DRPO actor update. Seeds 10, 11, 12 (development seeds used throughout Stages 1–3B).

### 3.1 Window definitions (fully specified — fixes an earlier gap)

For a training horizon H: W_current = [H-50k, H), W_prior = [H-100k, H-50k). Evaluated at H ∈ {500k, 750k, 1M}.

### 3.1b Diagnostic record construction (which states populate the statistics below)

At every 5k environment steps, sample 1024 replay states using `rng_diagnostic_batch` (without replacement within that snapshot, where replay capacity permits). Save transition IDs and the checkpoint step alongside each snapshot. Each 50k-step window (§3.1) therefore contains 10 snapshots, i.e. 10,240 state records per seed per window. All of §3.2–3.4's and Stage 2's per-window statistics ($q_\text{valid,raw}$, median $D_\text{rel}$, median $\cos_{\text{iso,aniso}}$, collapse proportions) are computed from these records — not from the full replay buffer, the most recent training batch, or an arbitrary sample. $\epsilon_\text{scale}$'s fit population (§3.3) uses the same records restricted to the 450k–500k window and to $N_\text{valid}\ge N_\min$.

### 3.2 Pass A — raw collection

Finite-gradient check only. N_valid(s) < 2: log count only. 2 ≤ N_valid(s) < N_min: log raw scale for trend, validity forced False. N_valid(s) ≥ N_min: log raw scale (λ-independent), ‖μ(s)‖², D_rel(s) (also raw, λ-independent — implementation spec §4) normally. cos_iso,aniso(s) additionally logged using a fixed reference λ=0.10 for monitoring only.

### 3.3 Pass B — fixed-window threshold freeze

ε_scale fit on states with N_valid ≥ N_min only, pooled across all three development seeds, in the fixed window **steps 450k–500k** (implementation spec §4's formula). If too few eligible states exist in this window (below the total or any per-seed minimum, implementation spec §10): do not fit.

**Fit-failure control flow (resolves an earlier ambiguity — v_raw cannot be defined without ε_scale, so this cannot be resolved by the ordinary Stage-2 majority vote):** failure of either the total or any per-seed fitting minimum is a **substrate-level** calibration failure, not a single-seed vote, and Stage 2's ordinary majority rule is never entered without ε_scale in hand. If the current substrate is shadow-geo: reject it immediately and repeat Stage 1 with recursive-geo. If the current substrate is already recursive-geo (the fallback): halt with `HALT_EPS_SCALE_FIT_FAILURE`.

Once fit, ε_scale is permanently frozen; extension (§3.4) never re-fits it.

### 3.4 Extension rule

**Evaluated per development seed independently, not pooled** (an earlier draft left this ambiguous — a pooled statistic could pass while one seed is still visibly drifting). At H=500k, for each seed $r$ separately, compare $W_\text{current}^{(r)}$ vs. $W_\text{prior}^{(r)}$ on **four** per-metric absolute bounds: $|\Delta q_\text{valid,raw}^{(r)}|\le0.05$, $|\Delta\ell_D^{(r)}|\le0.1$ (using the log-floor $\ell_D$ defined below), $|\Delta\,\text{median}\cos^{(r)}|\le0.02$, and $\min(q_{\cos,\text{defined}}(W_\text{prior}^{(r)}),\ q_{\cos,\text{defined}}(W_\text{current}^{(r)}))\ge0.90$ (ensuring that the cosine stability comparison is evaluated on a substantial fraction of valid states, not a vanishingly small defined-fraction that could make the comparison vacuous). Seed $r$ is "seed-stable" only if all four hold. (Per-metric absolute bounds, not one relative threshold — a cosine move 0.01→0.02 is a 100% relative change but negligible; 0.98→0.99 is small in relative terms but can be mechanistically important.)

**Log-floor for $D_\text{rel}$ (fixes an undefined-log edge case):** near-identical critic gradients can drive median $D_\text{rel}$ to (near) zero, making $\log(\text{median}\,D_\text{rel})$ diverge to $-\infty$ and the delta between two such windows undefined ($-\infty-(-\infty)$). Define
$$\ell_D(W) := \log\left[\max\left\{\text{median}_{s\in W}\,D_\text{rel}(s),\ \epsilon_{\log D}\right\}\right], \qquad \epsilon_{\log D}=10^{-12}$$
(implementation spec §10) and use $\ell_D$ everywhere a $\log$-median-$D_\text{rel}$ comparison appears in this document (here and in Stage 2's collapse indicator, §4).

**Proceed if $\ge2$ of 3 seeds are seed-stable** at the same horizon $H$ (majority vote — consistent with Stage 2's, Stage 3A's, and Stage 4's majority-vote aggregation elsewhere in this protocol; an earlier alternative considered requiring all three seeds, by analogy to Stage 3B's hard veto, but Stage 3B's veto is a distinct kind of check — a safety net, not a readiness gate — so majority is the more consistent choice here). If $<2$ seeds stable and $H<1M$: extend **all three seeds together** to the next $H\in\{750k,1M\}$ (+250k), re-evaluate. If still $<2$ stable at $H=1M$: halt with `HALT_SUBSTRATE_NONSTATIONARY`.

---

## 4. Stage 2 — Substrate Health Check & Freeze

Uses **only λ-independent raw validity** v_raw (implementation spec §4) — Cholesky-failure rate and condition number are properties of a specific (not-yet-selected) λ and belong to Stage 3A instead. Evaluated on the same W_current/W_prior windows as §3.1/3.4, at the H that passed the extension rule.

**Per-seed indicators, majority-vote aggregation** (state pooling across a trajectory treats correlated samples as independent — the same problem corrected for Stage 4's Go/No-Go, §9). For each development seed, over W_current, flagged "rejected" if **any** of:

- **Raw-scale collapse:** Pr_s[raw scale(s) ≤ 10·ε_scale] > 0.5
- **Validity failure:** q_valid,raw < 0.90
- **Relative-disagreement collapse:** $\ell_D(W_\text{current}) - \ell_D(W_\text{prior}) < -0.5$ (using the log-floored $\ell_D$ from §3.4, avoiding the undefined-log case when median D_rel is near zero in both windows) **and** final median D_rel < 1e-4 (both conditions required — decline alone would misclassify ordinary critic convergence as collapse; the 1e-4 threshold is operational, not theoretical, but is binding for this protocol, not optional)
- **Numerical instability:** non-finite-gradient or critic-output NaN/Inf rate > 0.01

**Substrate-level decision:** shadow-geo rejected (triggers recursive-geo) if ≥2 of 3 development seeds flagged. Majority-vote design choice, not statistically derived.

**Not used as a rejection trigger:** low effective rank alone; high raw pairwise gradient cosine alone; cos_iso,aniso ≈ 1 alone (Stage-3A operator-usefulness question, not substrate health).

If shadow-geo is rejected, activate the preimplemented recursive-geo branch and rerun Stage 1 from environment step 0 under the fresh-run rules in `DRPO_implementation_spec.md` §3.4. No shadow checkpoint, replay buffer, optimizer state, or diagnostic record is inherited.

Selection uses no performance data. Once selected, frozen through Stage 5.

---

## 5. Stage 3A — Frozen Operator Smoke Test

After Stage 1 accepts the common horizon $H_\text{accept}$, freeze each development seed's replay buffer at that horizon for Stage-3 sampling. Using `rng_calibration_batch`, sample exactly 8192 transition IDs without replacement from that seed's replay snapshot at $H_\text{accept}$ (where replay capacity permits). Save the IDs in one deterministic frozen order. This manifest is sampled exactly once per seed and reused unchanged throughout Stage 3A and Stage 3B — it is not resampled when candidates, geometries, gates, $\bar\eta$, or actor learning rates change.

Fixed calibration/diagnostic batch, N=8192 states per development seed (not pooled into one cross-seed batch) — **not a statistical held-out set** (critics likely saw these transitions in training); the purpose is a fixed, reproducible evaluation set. No actor update.

**Operational order (corrected — the earlier bullet-list order implied c_R/matched-rate could be computed before λ was chosen, which is impossible since both require R):**

λ → R → operator-usefulness check → c_I, c_R → c_I^match, c_R^match → η̄ screening

1. **λ:** per development seed, evaluate each candidate {0.05, 0.10, 0.20, 0.40, 0.70} against valid rate ≥0.95 (full v), Cholesky-failure ≤0.01, 95th-percentile condition number ≤κ_max, median direction-cosine agreement ≥0.95 with the next-larger grid value (λ=1.0 is the fixed comparison point for 0.70). **Direction-cosine agreement is computed only on the common valid-state set** V_λ,λ+ = V_λ ∩ V_λ+ (validity sets can differ between candidates); if |V_λ,λ+| falls below 90% of the seed's 8192-state calibration batch, that candidate fails on this indicator regardless of the cosine value (a shrinking common set could otherwise produce spuriously high agreement on a small, easy subset). A candidate passes if ≥2 of 3 seeds satisfy all four. Select the smallest passing candidate; freeze; recompute R.
2. **Operator-usefulness check:** per seed, let $q_{\cos,\text{defined}}$ be the fraction of valid states where $\cos_{\text{iso,aniso}}$ is defined (implementation spec §5's $\epsilon_{\cos}$ guard). Require **all three**: $q_{\cos,\text{defined}}\ge0.90$ (closes a gap where a criterion evaluated on a tiny defined-fraction could pass vacuously), median $\cos_{\text{iso,aniso}}\le0.98$ **among defined values**, and $\Pr[\cos_{\text{iso,aniso}}\le0.95\mid\text{defined}]\ge0.25$ — the same quantified criterion Stage 4 uses. $\ge2$ of 3 seeds must pass; otherwise stop, report a negative operator-usefulness result — do not proceed to Stage 4 or switch substrate.
3. **c_I, c_R** (independently): for each seed $r$ and geometry $G\in\{I,R\}$, compute $q_{r,G}(c)$ = active rate at candidate $c\in\{0.5,1.0,2.0\}$. Cross-seed selection statistic: $\tilde q_G(c)=\text{median}_{r}q_{r,G}(c)$. Select single global $c_G^*$: $c_G^*=1.0$ if $\tilde q_G(1.0)\in[0.2,0.8]$; else $c_G^*=\arg\min_c|\tilde q_G(c)-0.5|$, tie-break larger $c$. Verify majority acceptance: $|\{r:q_{r,G}(c_G^*)\in[0.2,0.8]\}|\ge2$; else halt.

**Note on λ's condition-number/Cholesky checks (non-blocking, documentation only):** for the shrinkage grid used here, $\kappa(\Sigma_\text{shrunk}) \le (d_a-(d_a-1)\lambda)/\lambda$ in the worst case (verified: rank-1 raw covariance). At $\lambda=0.05$ this gives $\le115$ for Walker2d ($d_a=6$) and $\le153$ for Ant ($d_a=8$) — both far below $\kappa_\max=10^3$, and the eigenvalue floor only tightens this further. In practice, condition-number and Cholesky-failure checks are near-universal passes across the candidate grid and function as **numerical implementation sanity checks**, not as the effective discriminator among λ candidates — that role is played by the common-valid-set and cross-λ direction-stability checks. This does not change the selection rule; it is noted here so the rule's actual behavior is not misread as conditioning-driven.
4. **Matched-rate** c_I^match, c_R^match: for seed r with finite full-valid scores z_{r,1..n_r}, the equal-seed-weighted active rate at threshold c is
   $$\hat q(c) = \frac{1}{3}\sum_{r=1}^{3}\frac{1}{n_r}\sum_{i=1}^{n_r}\mathbf{1}\{z_{r,i}>c\}$$
   Candidate set: the union of all three seeds' finite full-valid scores. Select $c^\text{match}=\arg\min_{c}|\hat q(c)-0.5|$ over that candidate set; tie-break larger c (avoids library-dependent continuous-quantile interpolation and matches the strict-inequality gate used at runtime). After selection, verify the achieved rate for each geometry $G\in\{I,R\}$:
   $$\left|\widehat q_G(c_G^\text{match})-0.50\right|\le0.02$$
   If either geometry violates this tolerance, halt Stage 3A with `HALT_MATCHED_RATE_FIT_FAILURE`. **Per-seed minimum failure rule:** if any development seed has fewer than 2048 finite full-valid scores for a given geometry, matched-rate fitting for that geometry also fails with `HALT_MATCHED_RATE_FIT_FAILURE` — too few scores make the pooled estimate unreliable regardless of the other seeds' counts.
5. **η̄ screen:** per seed, max over k∈{3,5,6} of q_reject^(k)(η̄) ≤0.10; candidate survives if ≥2 of 3 seeds pass. Only {0.01, 0.025} are eligible as Stage-3B primary candidates; 0.05 is diagnostic only.

---

## 6. Stage 3B — Actor Realization Smoke Test

For each of the 3 development seeds, a **copy** of that seed's actor checkpoint at the common accepted Stage-1 horizon $H_{\mathrm{accept}}$ (original untouched, fresh Adam-optimizer state per candidate and per arm family — never chained across candidates or families). No environment interaction. **The update minibatch for Stage-3B is the first $B$ states of that seed's Stage-3A calibration batch** ($\mathcal{B}_\text{update}=\{1,\ldots,B\}$, where $B$ is the real training batch size, implementation spec §10), with $\mathcal{B}_\text{eval}=\{B+1,\ldots,8192\}$ serving as the held-apart evaluation manifest — no additional sampling is needed. This minibatch split is identical across all candidate $(\bar\eta,\text{LR})$ pairs and all three arm families evaluated for a given seed.

Candidates: {0.01, 0.025} × {1e-4, 3e-4}, lexicographic order (0.025,3e-4) → (0.025,1e-4) → (0.01,3e-4) → (0.01,1e-4).

**Primary criterion.** For each seed and each Stage-3B arm family $k\in\{3,5,6\},$ take exactly one Adam step on \(\mathcal B_{\mathrm{update}}\). On the held-apart evaluation batch, compute intended–realized direction and norm metrics only on $s\in\mathcal S_{\mathrm{exec}},$ comparing \(d_{\mathrm{real}}(s)\) against \(\delta_{\mathrm{exec}}(s)\):

\[
\operatorname{median}_{s\in\mathcal S_{\mathrm{exec}}}
\cos
\left(
d_{\mathrm{real}}(s),
\delta_{\mathrm{exec}}(s)
\right)
\ge0.9,
\]

\[
\operatorname{median}_{s\in\mathcal S_{\mathrm{exec}}}
\frac{
\|d_{\mathrm{real}}(s)\|_2
}{
\|\delta_{\mathrm{exec}}(s)\|_2
}
\in[0.5,1.5].
\]

Separately, compute $q_{\mathrm{postbound}}^{(k)}\le0.01$ over the full \(\mathcal B_{\mathrm{eval}}\), including inactive and invalid states, as defined in implementation spec §6.

**10-step hard safety veto (any single failure rejects).** For every surviving candidate, across all 3 seeds × all 3 arm families independently: start from a **fresh copy of the original actor checkpoint at $H_\text{accept}$** (not a continuation of the primary 1-step update) with a fresh Adam optimizer state. Execute exactly **10 consecutive actor steps** on the same frozen $\mathcal{B}_\text{update}$, frozen targets, and frozen geometry — a **10-step run in total**, not 1+10=11. Evaluate on $\mathcal{B}_\text{eval}$ after every step. Any NaN/Inf, actor loss $>10\times$ step-0 value, or $q_\text{postbound}>0.01$ in any seed–arm-family at any step → reject, move to next lexicographic candidate. ($q_\text{postbound}$ is the arm-specific realized trust-region violation rate defined in implementation spec §6, computed over the full $\mathcal{B}_\text{eval}$.)

If no candidate passes: halt.

---

## 7. Stage 4 — Mechanism Pilot

### 7.1 Arms

| # | Arm | Direction | Gate | Realized-margin |
|---|---|---|---|---|
| 1 | Standard TD3 | — | — | — |
| 2 | Base+Geo substrate control | — | — | — |
| 3 | Isotropic / no gate | iso | off | M_I |
| 4 | Isotropic / gate | iso | on (c_I) | M_I |
| 5 | Anisotropic-R / no gate | aniso-R | off | M_R |
| 6 | Anisotropic-R / gate | aniso-R | on (c_R) | M_R — canonical DRPO |
| 7 | Euclidean-matched aniso / no gate | aniso-E | off | M_R |
| 8 | Isotropic / matched-rate gate | iso | on (c_I^match) | M_I |
| 9 | Anisotropic-R / matched-rate gate | aniso-R | on (c_R^match) | M_R |

Arms 8–9 run unconditionally in both 4A and 4B — central to the geometry/gate separation claim.

### 7.2 Stage 4A (seeds 20, 21, 22) / Stage 4B (seeds 30–34)

4A: **500k environment steps**, all 9 arms, 3 seeds. Purpose: catch structural failures (broken realization, degenerate geometry, divergence) before committing the full confirmatory budget. No performance claims. 4B: **1M environment steps**, all 9 arms, 5 seeds.

---

## 8. Metrics (read before performance, every arm)

**Diagnostic logging cadence** (implementation spec §7.2): per-actor-update (cheap, current-minibatch-only), periodic (default every 5k env steps, 1024-state batch), major-checkpoint (default every 100k env steps, full 8192-state batch) — binding defaults per §0's manifest-freeze principle.

**Geometry alive:** cos_iso,aniso distribution (excluding `undefined`, exclusion rate logged); √κ_R distribution; R eigenvalue spread/effective rank/condition number; Euclidean-norm distributions across arms; action-bound rejection rate; seed-to-seed direction stability.

**Gate selective:** validity/active/execution rates; correlation of ‖μ‖ with gate decision; iso-gate vs. aniso-gate decision overlap (diagnostic only); per-state threshold distribution.

**Realization:** on \(\mathcal S_{\mathrm{exec}}\), report intended–realized cosine, norm ratio, residual \(\|r_\theta\|\), and arm-appropriate realized margin \(\widetilde M_I/\widetilde M_R\). On the full diagnostic set, report uncertified-leakage and post-update bound-violation rates.

Episodic return and sample efficiency read only after the above.

---

## 9. Go/No-Go — Seed-Level, Arm-Mapped

State-level pooling across a trajectory is pseudo-replication (correlated samples treated as independent). **Unit of decision is the seed**, and each criterion is sourced from specified arms. Stage 4 uses a **paired-seed design** (implementation spec §9): every listed seed is run once for every arm — seeds 20–22 each index 9 separate Stage-4A runs, seeds 30–34 each index 9 separate Stage-4B runs, using the same top-level seed and child-stream derivation order across arms.

**Fixed decision windows (new — resolves an earlier gap where "whole trajectory," "final checkpoint," and "best checkpoint" were all plausible readings):** Stage 4A statistics are computed only from the 5k-periodic 1024-state diagnostic records (§3.1b) falling within $W_\text{decision}^{4A}=[400k,500k)$. Stage 4B: $W_\text{decision}^{4B}=[900k,1M)$. Best-checkpoint selection, whole-trajectory averages, and post hoc subwindows are never used for Go/No-Go. Per seed this yields 20 snapshots × 1024 states = 20,480 decision-window state records, aggregated within-seed into that seed's median/proportion for each criterion; the final pass/fail unit remains the seed, not the state.

**Three primary mechanism criteria** (fixed before Stage 4, evaluated within each seed, from the decision window above):

1. **Direction nontriviality** (sourced from Arm 6's trajectory — the canonical DRPO arm; Arms 3/5/7 logged as cross-checks): $q_{\cos,\text{defined}}\ge0.90$ (fraction of valid states where $\cos_{\text{iso,aniso}}$ is defined — without this, a criterion evaluated on a tiny defined-fraction could pass vacuously), median $\cos_{\text{iso,aniso}}\le0.98$ among defined values, and $\ge25\%$ of defined-cosine valid states with $\cos_{\text{iso,aniso}}\le0.95$.
2. **Actor realization** (requires Arms 3, 5, **and** 6 all pass): median intended–realized cosine ≥0.9; median norm ratio ∈[0.5,1.5].
3. **Gate nondegeneracy** (requires Arms 4 **and** 6 both pass; Arms 8–9 excluded — their active rate is calibration-forced): 0.2≤q_active≤0.8; q_exec≥0.8·q_active.

**Go requires:** Stage 4A — ≥2 of 3 seeds pass each criterion. Stage 4B — ≥4 of 5 seeds pass each criterion. (Majority-vote design choice, not statistically derived.)

**Performance/return association is not a Go requirement** — secondary, interpretive result in Stage 4B.

**Stop or redesign** if: seed-level majority fails any primary criterion at Stage 3A/3B or 4A; direction flips inconsistently across the shrinkage grid (already screened by §5's λ-selection); substrate fails Stage 2 under both shadow and recursive.

**Arm 1 vs. Arm 2 — diagnostic, not automatic halt (corrected).** The actual causal-leakage test happens at Tier 2 (implementation spec §13) — a short paired run with exact/tolerance-based parameter and RNG-state equality checks, run *before* Stage 1 even begins. Over a full 1M-step Stage-4 trajectory, RL training is effectively a chaotic dynamical system: floating-point-level initial differences (well within Tier-2's tolerance) can amplify into substantial return differences over a million steps through nothing but sensitive dependence on initial conditions — this is not evidence of a bug, and treating "Arm 2's return differs from Arm 1's" as an automatic Stage-4 halt would produce false-positive halts (or false reassurance if they happen to stay close by chance). Within Stage 4, Arm 1 vs. Arm 2 differences are logged as a diagnostic. Automatic halt is reserved for **specific renewed leakage evidence** — e.g., RNG-stream cross-consumption detected in logs, or a direct code-level leak flag — not for outcome divergence alone.

**Dropped from automatic-halt (redundant or inconsistent with other choices):** "gate decisions statistically indistinguishable from a raw ‖μ(s)‖-threshold rule" — the Arm 4-vs-8 and Arm 6-vs-9 matched-rate comparisons already answer this quantitatively. "Matched-rate comparison erases the arm-4/6 performance difference" — performance is secondary throughout, so this is recorded as an interpretive note instead.

**Both geometry substrates fail Stage 2:** halt before Stage 3A. Report as a substantive negative result.

---

## 10. Stage 5A — Ant Fixed-Substrate Transfer Check and Calibration

What transfers is the Walker2d-selected substrate **result** (shadow or recursive), not the selection procedure re-run on Ant — a deliberately stricter fixed-substrate replication test. **All failures in Stage 5A halt with `HALT_ANT_SUBSTRATE_TRANSFER_FAILURE`** — no fallback to the alternative substrate, no continuation to Stage 5. This Stage-5A rule explicitly overrides the Walker2d fallback control flow in §§3.3–4: under Ant Stage 5A, the generic shadow-to-recursive transition and the $\epsilon_\text{scale}$-fit-failure-to-recursive transition must not execute. This includes: $\epsilon_\text{scale}$ fit failure, Stage-1 nonstationarity, Stage-2 health failure, and Stage-3A/3B failure.

**Three explicit categories:**

- **Result that transfers from Walker2d (not re-decided):** substrate type (shadow vs. recursive) only.
- **Procedure that transfers (fixed algorithm, re-applied fresh to Ant's own data):** the selection algorithms for $\lambda$, $c$, matched-rate, $\bar\eta$, actor LR; $N_\min=8$, $q_\star=0.50$, $q_\text{reject}$ threshold $0.10$; the majority/aggregation rules; $\epsilon_\text{scale}$ formula ($\max\{10^{-12},\ 10^{-6}\cdot\text{median}\,s_\Sigma^2\}$); the window-definition principle (steps 450k–500k, reused as-is per §3.1, not re-selected for Ant's dynamics — a mismatch is recorded as a transfer limitation, not adjusted post hoc).
- **Results recomputed fresh for Ant (never transferred as values):** $\lambda$ itself, $\epsilon_\text{scale}$, $c_I,c_R,c_I^\text{match},c_R^\text{match}$, $\bar\eta$ itself, the realized $\eta=\bar\eta\sqrt{d_a}$ (using Ant's $d_a=8$), and actor LR.

**Procedure:** Stage 1 on Ant with the transferred substrate type, **3 development seeds (40, 41, 42)**. The $\epsilon_\text{scale}$ fitting window is [450k, 500k), so Ant must train to at least 500k steps. Extension is permitted using the same rule as Walker2d (§3.4): if $<2$ of 3 seeds are seed-stable at 500k, extend to 750k then 1M — all with the same `HALT_ANT_SUBSTRATE_TRANSFER_FAILURE` code on failure. Budget:

| Stage 5A | Steps | Seeds |
|---|---|---|
| Initial | 500k | 40, 41, 42 |
| Extension (+250k, cap 1M) | conditional on §3.4 stability rule | same seeds |

Stage 2's per-seed indicators recomputed on Ant as a sanity check (not a re-run of the shadow-vs-recursive decision). Stage 3A/3B-equivalent calibration run fresh to freeze the environment-specific constants above.

---

## 11. Stage 5 — Ant Replication

Only if Stage 4B passes **and** Stage 5A succeeds. Seeds 50–54. **Arms 1–6 only, unconditionally** (corrected from an earlier "add arms 7–9 if Walker2d showed a confound" clause, which required a subjective human judgment call that an unattended runner cannot execute). Any Ant follow-up involving the diagnostic (Arm 7) or matched-rate (Arms 8–9) arms is a separate, preregistered extension written after Stage 5's results are in — not an automatic part of this protocol.

---

## 12. Seeds and Budget (recommended default, overridable)

| Stage | Env | Steps/run | Seeds |
|---|---|---|---|
| 0 | Walker2d | 100k | 0, 1 |
| 1 (initial) | Walker2d | 500k | 10, 11, 12 |
| 1 (extension) | Walker2d | +250k, cap 1M | same |
| 3A/3B | — | 0 (frozen batch) | Stage-1 checkpoints |
| 4A | Walker2d | 500k | 20, 21, 22 |
| 4B | Walker2d | 1M | 30, 31, 32, 33, 34 |
| 5A (initial) | Ant | 500k | 40, 41, 42 |
| 5A (extension) | Ant | +250k, cap 1M | same seeds |
| 5 | Ant | 1M | 50, 51, 52, 53, 54 (Arms 1–6 only) |

Seed sets do not overlap across stages.

---

## 13. Explicitly Deferred Past This Pilot

Offline vs. online as the paper's setting; TD3 vs. SAC as the paper's backbone; geometry-centered vs. abstention-centered vs. full-DRPO framing; any theoretical claim beyond "the operator behaves as specified" (Theorems 2/3/Proposition 1 remain idealized analysis). Addressed only after Stage 5.

---

## 14. Future Extensions (not part of this pilot)

**Base-gradient distillation control:** δ_base(s) = η·∇_aQ_1^base(s,a)/‖∇_aQ_1^base(s,a)‖, applied via the same unified distillation loss — isolates the actor-objective family (MSE distillation vs. Q-maximization) from the geometry choice. Add before any "DRPO outperforms TD3" claim, not as a mechanism-pilot arm now.


---

## 15. Revision History (brief)

- **v1–v3:** initial staging; substrate-health/operator-usefulness split; matched-rate formalized (arms 8–9); deterministic constant-selection rules.
- **v4:** seed-level Go/No-Go; Stage 5A introduced; arms 8–9 unconditional.
- **v5:** fully standalone; fixed-calendar-window ε_scale; λ-independent Stage 2; per-arm-family q_reject; arm-mapped Go/No-Go.
- **v6:** Stage 3A's operational order corrected (λ→R must precede gate/matched-rate/η̄-screening); Stage 3A/3B seed-aggregation rules specified throughout; Stage 1 window boundaries fully defined and reused by Stage 2; Stage 3B loss now mirrors real training exactly (full minibatch) with evaluation on a held-apart diagnostic batch; 10-step veto changed to any-failure; D_rel corrected to be λ-independent; ε_scale population restricted to N_valid≥N_min; Stage 0 given a fully mechanical checklist; Stage 5A window kept fixed (removed a flexibility clause that contradicted its own fixed-substrate philosophy); concrete seeds specified; Arm 1/2 "parity" in Stage 4 reframed as diagnostic, not automatic halt, since the actual causal-leakage test is Tier 2 and chaotic trajectory divergence over 1M steps is not itself evidence of a bug.
- **v7:** added explicit diagnostic-record population for Stage 1/2 statistics (§3.1b — 1024 states every 5k steps, 10,240 records per seed per 50k window); removed the optional "drop this indicator" language from Stage 2's D_rel criterion, making it binding; added the common valid-state-set requirement (with a 90% floor) for λ direction-agreement comparisons, preventing spuriously high agreement on a shrunk common set; spelled out the exact equal-seed-weighted formula for matched-rate threshold fitting, plus a minimum-score failure rule; clarified that Stage 3B's update minibatch is fixed and reused across all candidates (not resampled per candidate); added fixed Go/No-Go decision windows ($[400k,500k)$ for 4A, $[900k,1M)$ for 4B), replacing an unresolved choice among whole-trajectory, final-checkpoint, and best-checkpoint readings; fixed Stage 5 to Arms 1–6 unconditionally, removing a subjective "confound" judgment call that an unattended runner cannot execute; added the binding-defaults/frozen-manifest principle and the unresolved-`[USER-SUPPLIED]`-field abort rule.
- **v8:** Stage 1 stability now evaluated per development seed with majority (≥2 of 3) pass requirement; $\epsilon_{\log D}$ log-floor added; explicit control-flow rule for $\epsilon_\text{scale}$ fit failure with `HALT_EPS_SCALE_FIT_FAILURE`; minimum defined-cosine-rate requirement added; Stage 5A constant-transfer list corrected to include $\lambda$ and $\bar\eta$ themselves; condition-number/Cholesky note (non-blocking).
- **v9:** Stage-3B update minibatch is now defined as the first $B$ states of the Stage-3A calibration batch — eliminates a separate `rng_actor_smoke_batch` stream and removes ambiguity about fixed-vs-fresh sampling at Stage-3B; Stage-4A step count is an explicit binding default (500k) rather than the vague "reduced step budget"; Stage-5A "reduced-scope" qualifier removed — 500k steps are mandatory for Ant because the $\epsilon_\text{scale}$ fitting window ends at 500k; Stage 5 table row confirms Arms 1–6 binding constraint.
- **v10:** updated all cross-references from implementation spec v8 to v11; replaced "If triggered: implement recursive-geo" with "activate the preimplemented recursive-geo branch" with pointer to spec §3.4; fixed Supersedes line.
- **v11:** added fourth bound to Stage-1 extension rule; Stage-3B updated to H_accept and B_eval; matched-rate tolerance (HALT_MATCHED_RATE_FIT_FAILURE) added to Stage 3A; Stage 5A restructured with HALT_ANT_SUBSTRATE_TRANSFER_FAILURE; ε_rel/ε_num replaced with inline values; extension table added.
- **v12:** added explicit c_I/c_R selection formula to Stage 3A §5; added Stage 5A extension row to §12 budget table; fixed paste artifact in revision history.
- **v13:** explicitly gave Stage-5A transfer failure rules priority over the Walker2d fallback control flow (§§3.3–4) and updated all implementation-spec references to v14.
- **v14:** added calibration manifest sampling timing to §5 ($H_\text{accept}$ replay snapshot, sampled once, reused unchanged); clarified 10-step veto in §6 as a 10-step total run from fresh $H_\text{accept}$ checkpoint (not 1+10=11); added $q_\text{postbound}$ definition cross-reference to §6; updated cross-references to implementation spec v15.
- **v15 (this version):** fixed structural issues found in final proofreading — (1) v14 changelog bullet moved from §14 Future Extensions body into §15 Revision History where it belongs; (2) $q_\text{postbound}$ cross-reference in §6 clarified to specify $k\in\{3,5,6\}$ (Stage-3B arm families only); updated cross-references to implementation spec v16.
