# DRPO Implementation Specification

## 0. Status and Scope

**Fields the user supplies:** 
official TD3 repository URL and pinned commit hash, conda/environment specification, exact `Walker2d-v?` / `Ant-v?` version strings. Marked `[USER-SUPPLIED]`.

**Reference substrate.**
The reference base implementation is the user-maintained Gymnasium TD3 port located at `./original_td3`, derived from `sfujim/TD3`.

The unused DDPG and OurDDPG variants are deliberately excluded. The reference is pinned by a parent-repository Git commit together with the `original_td3` subtree path.

The pinned local reference is authoritative for actor/critic architecture, TD3 optimization behavior, update cadence, target-network behavior, evaluation semantics, and command-line defaults.

After the environment manifest is approved, any change to the `original_td3` subtree requires a new source commit and regeneration of the environment manifest.

**Binding-defaults principle.** Numeric defaults in this document (steps, seeds, cadence, batch sizes, thresholds) are binding for the reference pilot as written. Any compute-budget override must be written into a new frozen run manifest **before** the affected stage begins; once a stage has started, its steps, seeds, diagnostic cadence, batch sizes, and thresholds cannot be changed mid-run. "Adjustable for compute budget" elsewhere in this document means adjustable *at manifest-freeze time*, not during execution or after seeing partial results.

**Unresolved-field abort rule.** Before Stage 0, every `[USER-SUPPLIED]` field must be resolved and written into the frozen environment manifest: TD3 repository URL, pinned commit hash, conda environment specification, Python/PyTorch/Gym/MuJoCo versions, `Walker2d-v?` version, `Ant-v?` version, the pinned convex-solver identity and version for S1 (§11), the official TD3 implementation's warmup/learning-start semantics (needed for Tier 2's stopping criterion, §13), and the **evaluation protocol** (below). If any field remains unresolved, the runner aborts with `ABORT_UNRESOLVED_STATIC_FIELD` and does not start Stage 0.

**Evaluation protocol (previously unspecified).** Mirror the pinned official TD3 implementation's evaluation cadence, episode count, and exploration-noise setting (deterministic actor, no exploration noise, per standard TD3 practice — but the pinned repo's exact behavior must be recorded, not assumed) exactly, and record these in the frozen manifest rather than choosing new values. Use the paired top-level seed's `rng_eval_env` child stream identically across all arms within a stage (consistent with §9's paired-seed design). If evaluation and a scheduled major diagnostic occur at the same environment step, run the evaluation episodes normally and run exactly one scheduled 8192-state diagnostic computation. Do not trigger a second diagnostic computation merely because evaluation also occurs at that step.

---

## 1. Critic Architecture

| | Base critics | Geometry critics |
|---|---|---|
| Notation | $Q^\text{base}_1, Q^\text{base}_2$ | $Q^\text{geo}_1,\ldots,Q^\text{geo}_{N_G}$, $N_G=10$ |
| Role | TD3 target generation; Standard-TD3-arm actor objective | Supply $\mu,\Sigma,R$ only |
| Source | Official code, unmodified | New code |
| Independence | N/A | Fully independent — no shared trunk (§3.5) |
| Target network | Yes | Shadow: no. Recursive: yes |

Base and geometry critics are never stacked into one ensemble — `official_td3.base_critic` and `geometry_ensemble` (plus `geometry_target_ensemble` only in the recursive branch) are separate objects.

---

## 2. Base Critic Learning (official code, unmodified)

$$a' = \text{clip}_{\mathcal{A}}(\pi_{\bar\theta}(s')+\epsilon), \quad \epsilon\sim\text{clip}(\mathcal{N}(0,\sigma_\text{smooth}^2),-c,c)$$

$$y_\text{base} = r+\gamma(1-d)\min_{k\in\{1,2\}}Q^{\text{base,target}}_k(s',a')$$

$Q^\text{base}_1,Q^\text{base}_2$ regress to $\text{sg}[y_\text{base}]$. Target networks Polyak-updated at official code's rate. Online actor ascends $Q^\text{base}_1$ **only** in the Standard TD3 arm; DRPO arms use §7. Target actor Polyak-updated from current $\theta$ regardless of which loss produced it. Do not modify beyond §9's RNG discipline.

---

## 3. Geometry Critic Learning

### 3.1 Reference architecture

`nn.ModuleList` of $N_G=10$ fully independent `SingleQCritic` networks, architecturally identical to the official code's per-critic network. Independent per-critic optimizers:

```python
geo_optimizers = [torch.optim.Adam(c.parameters(), lr=critic_lr) for c in geometry_ensemble.critics]
```

Action-gradient extraction with action as an independent leaf tensor per critic:

```python
gradients = []

for critic in geometry_ensemble.critics:
    a_i = action.detach().clone().requires_grad_(True)
    q_i = critic(state, a_i)
    g_i = torch.autograd.grad(
        outputs=q_i.sum(),
        inputs=a_i,
        create_graph=False,
        retain_graph=False,
    )[0]
    gradients.append(g_i)

g = torch.stack(gradients, dim=0)  # [N_G, B, d_a]
```

`g` must contain one action-gradient vector per critic. Differentiating an ensemble-reduced scalar such as `q.mean(dim=0)` before gradient extraction is prohibited because it returns only the ensemble-mean gradient and destroys the covariance sample.

Vectorized/`vmap` implementation permitted only after numerical-equivalence validation against this reference.

### 3.2 Training rule (shadow-geo, primary)

Same minibatch as base critics. $y_\text{base}$ computed once (base branch's own forward pass, detached) and reused. Geometry optimizer steps after the base step.

$$\mathcal{L}_{\text{geo},j} = \frac{\sum_b m_{j,b}(Q^\text{geo}_j(s_b,a_b)-\text{sg}[y_{\text{base},b}])^2}{\max(1,\sum_b m_{j,b})}$$

$\sum_b m_{j,b}=0\Rightarrow$ skip that critic's optimizer step entirely for that batch.

### 3.3 Bootstrap mask

`uint16` bitmask per transition, stored in the replay buffer at insertion (10 bits for $N_G=10$), bit $j$ set with probability $p_\text{mask}$ via `rng_geo_mask`. Not a runtime hash. $p_\text{mask}=0.8$ primary; $\{0.5,1.0\}$ diagnostic only.

### 3.4 Recursive-geo (prespecified fallback)

The recursive-geo branch must be fully implemented, unit-tested, checkpoint-compatible, and available before Stage 1 begins. It remains inactive unless the prespecified Walker2d fallback condition fires. “Fallback” means runtime activation of a preimplemented branch, not writing or modifying code after observing Stage-2 results.

When shadow-geo is rejected on Walker2d, recursive-geo restarts Stage 1 from environment step 0 using the same development seed values `10, 11, 12`, but with:

- fresh geometry-network initialization,
- fresh target-network initialization,
- fresh optimizer state,
- a fresh replay buffer,
- a separate run namespace,
- no inherited shadow-geo checkpoint, replay contents, optimizer state, or diagnostic records.

The base TD3 initialization and all child RNG streams are reconstructed from the same top-level seed according to §9. Shadow and recursive runs are separate experimental runs, not continuation checkpoints.

Own target networks. One subset per gradient update, shared across the minibatch: $I_u\sim\text{Uniform}\{I\subseteq\{1,\ldots,N_G\}:|I|=2\}$, $y_\text{geo}^{(u)}=r+\gamma(1-d)\min_{i\in I_u}\bar Q^\text{geo}_i(s',a')$, using the base branch's $a'$. Same masking/normalization as §3.2. UTD equals base UTD. No EDAC-style regularizer in the primary pilot.

**Recursive geometry-target update contract.**

Let \(\tau_{\mathrm{base}}\) and the target-update event \(\mathcal U_t^{\mathrm{base}}\) be the Polyak coefficient and update cadence used by the pinned official TD3 base-critic target networks.

Recursive geometry-target critics mirror that contract exactly. After the online geometry-critic optimizer block at update \(t\), if and only if \(\mathcal U_t^{\mathrm{base}}=1\), update every geometry target critic by

\[
\bar\phi_j
\leftarrow
(1-\tau_{\mathrm{base}})\bar\phi_j
+
\tau_{\mathrm{base}}\phi_j,
\qquad
j=1,\ldots,N_G.
\]

No recursive geometry-target update occurs when \(\mathcal U_t^{\mathrm{base}}=0\).

Target-network parameters are never part of an autograd graph. The update coefficient, cadence, and within-iteration ordering must be recorded in the frozen environment manifest after inspection of the pinned official TD3 source.

### 3.5 Independence requirement

No shared encoder/trunk.

---

## 4. Risk Geometry Construction

$g_j(s)=\nabla_aQ^\text{geo}_j(s,a)|_{a=m_\text{old}(s)}$, $\mathcal{J}_\text{valid}(s)=\{j:g_j(s)\text{ finite}\}$, $N_\text{valid}(s)=|\mathcal{J}_\text{valid}(s)|$:

$$\mu(s)=\frac{1}{N_\text{valid}(s)}\sum_{j\in\mathcal{J}_\text{valid}(s)}g_j(s), \qquad \hat\Sigma(s)=\frac{1}{N_\text{valid}(s)-1}\sum_{j\in\mathcal{J}_\text{valid}(s)}(g_j-\mu)(g_j-\mu)^\top$$

$N_{\min} = \max\{3,\lceil0.8N_G\rceil\}=8$; $N_{\text{valid}}(s) < N_{\min} \Rightarrow v(s)=0$.

**Diagnostic-computation guard** 
outside the full validity pipeline, e.g. Stage-1 Pass A: $N_\text{valid}<2\Rightarrow\hat\Sigma$ undefined, log count only; $2\le N_{\text{valid}}<N_{\min} \Rightarrow \hat\Sigma, s_{\Sigma}^2$ loggable for trend, $v(s)$ forced `False`; $N_{\text{valid}}\ge N_{\min}\Rightarrow$ eligible for the full pipeline.

**Raw validity** 
decouples Stage-2 substrate health from the not-yet-selected $\lambda$: $v_\text{raw}(s):=\mathbf{1}\{N_\text{valid}(s)\ge N_{\min} \text{ and } s_\Sigma^2(s)>\epsilon_\text{scale}\}$, $s_\Sigma^2(s)=\text{tr}(\hat\Sigma(s))/d_a$. Independent of shrinkage, flooring, Cholesky, condition number — all of which depend on $\lambda$ (selected in Stage 3A, after Stage 2). `DRPO_pilot_protocol.md` Stage 2 uses $v_\text{raw}$, not $v$.

**Construction order (full validity $v(s)$, operational once $\lambda,\epsilon_\text{scale}$ frozen):**
1. Finite-gradient check ($N_\text{valid}<N_{\min}\Rightarrow v(s)=0$).
2. Raw-scale check ($s_\Sigma^2(s)\le\epsilon_\text{scale}\Rightarrow v(s)=0$, stop) — equivalent to $v_\text{raw}(s)=0$.
3. Symmetrization.
4. Shrinkage: $\Sigma_\text{shrunk}=(1-\lambda)\hat\Sigma+\lambda\frac{\text{tr}\hat\Sigma}{d_a}I$.
5. Eigen-decompose and apply the relative floor (eigenvalues denoted $\xi_i$ here — distinct from the shrinkage coefficient $\lambda$, which they were previously confusable with):
   $$
   \Sigma_{\text{shrunk}} = U\, \text{diag}(\xi_1, \ldots, \xi_{d_a})\, U^\top,
   $$
   $$
   \bar{\xi} = \frac{1}{d_a} \sum_{i=1}^{d_a} \xi_i, \qquad \tilde{\xi}_i = \max\{\xi_i,\ \epsilon_{\text{floor}}\bar{\xi}\},
   $$
   $$
   \Sigma_{\text{floored}} = U\, \text{diag}(\tilde{\xi}_1, \ldots, \tilde{\xi}_{d_a})\, U^\top,
   $$
   $$
   \Sigma_{\text{floored}} \leftarrow \tfrac{1}{2}\left(\Sigma_{\text{floored}} + \Sigma_{\text{floored}}^\top\right) \quad \text{(numerical resymmetrization; the reconstruction above is already symmetric in exact arithmetic — this guards only against floating-point asymmetry)}.
   $$
   (An earlier draft omitted the trailing $U^\top$ in the $\Sigma_\text{floored}$ reconstruction line — without it the result is not even square-symmetric before resymmetrization, and does not reconstruct the intended floored covariance. The equation above is the corrected, complete form. It also merges what were previously two separate steps — "apply floor" and "re-symmetrize" — into one, since resymmetrization is already part of this reconstruction and listing it twice was redundant.)
6. Trace normalization: $R(s)=\Sigma_{\text{floored}}/(\text{tr}\Sigma_{\text{floored}}/d_a)$.
7. Validation ($\lambda$-dependent): trace, $\lambda_{\min}>0$, condition number $\le\kappa_{\max}$, Cholesky, finite. Failure $\Rightarrow v(s)=0$.

Float64 for geometry; float32 cast only for the actor-facing target.

**$\epsilon_\text{scale}$ determination (fixed calendar window, restricted population — corrected):**

$$\epsilon_\text{scale} = \max\{10^{-12},\ 10^{-6}\cdot\text{median}\,s_\Sigma^2(s)\}$$

The median pools **only states with $N_\text{valid}(s)\ge N_{\min}$** (excluding the noisy, low-degrees-of-freedom $2\le N_\text{valid}<N_{\min}$ regime, whose covariance estimates would distort the median) across all development seeds, restricted to the **fixed window, steps 450k–500k** of each seed's Stage-1 run (§`DRPO_pilot_protocol.md` §3, window definitions there). Fixed in advance, independent of any stability determination. 

$$N_{\text{fit, total}} \geq 8192,\;\; N_{\text{fit, } r} \geq 2048 \;\;\;\; \text{for every development seed } r.$$

The $\epsilon_{\text{scale}}$ fit is permitted only when both the total minimum and every per-seed minimum are satisfied. Otherwise, threshold fitting fails and the current substrate is flagged as a Stage-2 health failure. No fallback threshold is invented.

Once computed, $\epsilon_\text{scale}$ is **permanently frozen**. Environment-specific: recomputed fresh for Ant in Stage 5A, using the same window (450k–500k), not re-tuned for Ant's dynamics — a window mismatch on Ant is recorded as a transfer limitation, not adjusted post hoc.

**Monitoring-only geometry during Stage 1 — corrected, $D_\text{rel}$ and $\cos_{\text{iso,aniso}}$ have different dependencies:**
- $D_\text{rel}(s)=\text{tr}(\hat\Sigma(s))/(\|\mu(s)\|_2^2+\epsilon_D)$ uses only the **raw** (pre-shrinkage) $\hat\Sigma,\mu$ — it does **not** depend on $\lambda$ or $R$ at all, and must never be computed from a shrunk/floored covariance.
- $\cos_{\text{iso,aniso}}(s)=\mu^\top R^{-1}\mu/(\|\mu\|_2\|R^{-1}\mu\|_2)$ requires $R$, hence $\lambda$. For Stage-1 monitoring purposes only (informing the extension rule, not the final $\lambda$ selection which happens in Stage 3A with the full grid), use a **fixed reference $\lambda=0.10$**.

---

## 5. DRPO Operator Computation

**Realized budget $\eta$ (binding for every RL environment in this pilot).** $\bar\eta$ is the dimension-normalized action-shift budget selected in Stage 3A/3B (§7.1). The operator uses the realized budget $\eta=\bar\eta\sqrt{d_a}$, expressed in the environment's native action coordinates, where $d_a$ is that environment's action dimension ($d_a=6$ for Walker2d, $d_a=8$ for Ant — consistent with `DRPO_pilot_protocol.md` §10's statement of this relation for Ant). All Stage-3A feasibility screens, Stage-3B realization tests, Stage-4 training arms, and Stage-5 runs use this realized $\eta$. This is distinct from the fixed test value $\eta=0.05\sqrt{d_a}$ used only in the S1 synthetic fixture generator (§11), which is unrelated to $\bar\eta$ screening and never appears in any RL-environment computation.

$$s_\text{disp}(s)=\sqrt{\text{tr}(\hat\Sigma(s))/d_a}$$

**Isotropic:** $T_I=\|\mu\|_2^2$, $\text{Act}_I=\{\|\mu\|_2>\rho_I\}$, $\rho_I=c_I\cdot s_\text{disp}$, $\delta_\text{iso}=\eta\mu/\|\mu\|_2$ if active else 0.

**Anisotropic (canonical):** $T_R=\mu^\top R^{-1}\mu$, $\text{Act}_R=\{\sqrt{T_R}>\rho_R\}$, $\rho_R=c_R\cdot s_\text{disp}$, $\delta_\text{aniso}^R=\eta R^{-1}\mu/\sqrt{T_R}$ if active else 0.

**Required computation method — Cholesky solve, never explicit inverse:** $R^{-1}$ and $R^{-2}$ must never be formed explicitly (e.g. via a general matrix-inverse routine). The Cholesky factor $L$ of $R$ (with $R=LL^\top$) is already available from the geometry construction's validation step — if Cholesky succeeds there, reuse that $L$ here rather than factoring again. Solve $x=R^{-1}\mu$ via a triangular solve (`cholesky_solve` or equivalent). Then $T_R=\mu^\top x$, $\delta_\text{aniso}^R=\eta\,x/\sqrt{T_R}$, and $\kappa_R=x^\top x/T_R$ — all downstream quantities are expressed in terms of $x$, not a formed inverse. This is required, not merely preferred: explicit inversion is a strictly worse-conditioned operation for no benefit here, since the Cholesky factor is already available from construction.

**Euclidean-matched (diagnostic):** $\delta_\text{aniso}^E=\eta R^{-1}\mu/\|R^{-1}\mu\|_2$ if $\|R^{-1}\mu\|_2>0$, else inactive.

$\delta=0$ if invalid. Tie-break at gate equality: inactive.

**Safe-division guards:** $\kappa_R=x^\top x/T_R$ where $x=R^{-1}\mu$ is obtained via the Cholesky solve above, not an explicit inverse (only if $v=1$, $T_R>\epsilon_T$); $\cos_{\text{iso,aniso}}$ (only if $\|\mu\|_2>\epsilon_{\cos}$ **and** $\|x\|_2>\epsilon_{\cos}$, using the same $x$); $D_\text{rel}$ ($\epsilon_D$ guards the denominator; **raw** $\hat\Sigma$, no $R$). Below threshold: `undefined`, never silently 0; exclusion rate logged.

**Geometric feasibility, per arm family** ($\delta$ differs by direction formula):
$$q_\text{reject}^{(k)}(\bar\eta) := \Pr_s[m_\text{old}(s)+\delta^{(k)}(s)\notin\mathcal{A} \mid s\in\mathcal{S}_\text{act}], \quad k\in\{3,5,6\}$$
Screen: $\max_k q_\text{reject}^{(k)}(\bar\eta)\le0.10$.

**Rate-quantity denominators (fixes an earlier omission — these were used throughout without a pinned convention):** for a diagnostic batch of size $N$, $q_\text{valid}=|\mathcal{S}_\text{valid}|/N$, $q_\text{active}=|\mathcal{S}_\text{act}|/N$, $q_\text{exec}=|\mathcal{S}_\text{exec}|/N$ — all relative to the total batch size $N$. $q_\text{reject}$ (above) is relative to $|\mathcal{S}_\text{act}|$ specifically, not $N$ — it answers "of the active states, what fraction are infeasible," a different question from the others. Consequently $q_\text{exec}\ge0.8\,q_\text{active}$ (used in Stage 4's gate-nondegeneracy criterion) means "at least 80% of active states are also execution-feasible." **Edge case:** if $|\mathcal{S}_\text{act}|=0$ for a given arm-family $k$ at a given seed $r$, then $q_\text{reject}^{(k)}$ is `undefined` for that (arm-family, seed) pair — not $0/0\to0$. That specific (arm-family, seed) pair is treated as **failing** the feasibility screen; it does not make the seed fail as a whole. The $\bar\eta$ candidate $h$ fails to survive at seed $r$ only if the max-over-arm-families expression $\max_{k\in\{3,5,6\}}q_\text{reject}^{(k)}(h,r)$ cannot be evaluated (because at least one arm-family's $q_\text{reject}$ is undefined) or exceeds $0.10$ — in either case seed $r$ does not count as "passing" candidate $h$, and the 2-of-3 majority requirement applies as usual at the seed level.

**Gate candidates:** `fixed` (Stage 3A sensitivity only), `norm-scale` (primary), `matched-rate`, `none`.

**Scale-invariance:** $(R,\rho,\eta)\mapsto(cR,\rho/\sqrt c,\sqrt c\,\eta)$ unchanged output. **Isotropic-limit:** $R=I\Rightarrow\delta_\text{aniso}^R=\delta_\text{iso}$.

**Required logged quantities, every arm/state:** $\kappa_R$, $\|\delta\|_2^2$ ($=\eta^2\kappa_R$ for canonical arms), $\cos_{\text{iso,aniso}}$, $D_\text{rel}$, all safe-guarded.

*The operator outputs $\delta_\text{iso}$, $\delta_\text{aniso}^R$, $\delta_\text{aniso}^E$ produced in this section are the raw operator displacement $\delta_\text{op}$ referred to in §7's execution filter. The distinction matters only for active states where $m_\text{old}+\delta_\text{op}\notin\mathcal{A}$; at those states $\delta_\text{exec}=0$ regardless of $\delta_\text{op}$.*

---

## 6. Realized-Shift Diagnostics (arm-specific)

\[
d_{\mathrm{real}}(s)
=
m_{\theta^+}(s)-m_{\mathrm{old}}(s),
\qquad
r_\theta(s)
=
d_{\mathrm{real}}(s)-\delta_{\mathrm{exec}}(s).
\]
$$\widetilde M_I(s)=\mu^\top d_\text{real}-\rho_I\|d_\text{real}\|_2 \ \text{(isotropic arms)}, \qquad \widetilde M_R(s)=\mu^\top d_\text{real}-\rho_R\|d_\text{real}\|_R \ \text{(anisotropic arms)}$$
Realized-margin quantities are evaluated only on execution states: $s\in\mathcal S_{\mathrm{exec}}$. On this set, the required geometry is valid and \(\delta_{\mathrm{exec}}\neq0\).

For inactive, infeasible, or invalid states, realized margins are reported as `undefined`; their behavior is instead captured by \(q_{\mathrm{uncertified}}\), \(q_{\mathrm{postbound}}\), active/execution rates, and action-feasibility diagnostics.

### Uncertified-leakage rate

Define the uncertified-leakage rate on evaluation set \(\mathcal B\) as

$$q_\text{uncertified} = \frac{1}{|\mathcal B|}\sum_{s\in\mathcal B}\mathbf{1}\left\{v(s)=0 \text{ and } \|d_\text{real}(s)\|_2 > \epsilon_\text{post}\right\}.$$

The denominator is the full evaluation-set size. This diagnostic is **distinct from $q_\text{postbound}$** and serves a different purpose: it records non-negligible policy movement at states for which no risk-geometry certificate exists (i.e., $v(s)=0$), regardless of whether that movement stays within the operational radius $\eta$. The shared threshold $\epsilon_\text{post}$ acts here as a "non-negligible movement" numerical floor — the same value is appropriate because both quantities use it to distinguish genuine displacement from floating-point noise. $q_\text{uncertified}$ is a diagnostic quantity only; it is not a Stage 3B pass/fail criterion.

### Post-update trust-region violation rate

For arm family \(k\), define the operational realized-shift norm

\[
\|d_{\mathrm{real}}(s)\|_{\widetilde G_k}
=
\begin{cases}
\|d_{\mathrm{real}}(s)\|_2,
&
k\in\{3,4,7,8\},
\\[6pt]
\sqrt{
d_{\mathrm{real}}(s)^\top
R(s)
d_{\mathrm{real}}(s)
},
&
k\in\{5,6,9\}
\ \text{and}\ v(s)=1,
\\[6pt]
\|d_{\mathrm{real}}(s)\|_2,
&
k\in\{5,6,9\}
\ \text{and}\ v(s)=0.
\end{cases}
\]

Arms 3, 4, and 8 use an isotropic Euclidean-radius construction. Arm 7 also uses the Euclidean norm because its intended displacement is Euclidean-normalized, even though its direction is derived from \(R^{-1}\mu\).

For anisotropic-\(R\) arms, the \(R\)-norm is used only when \(R(s)\) is valid. At an invalid state, where \(R(s)\) is undefined, the Euclidean norm is used solely as an operational global-safety fallback. This fallback does not constitute an \(R\)-geometry certificate.

Define

\[
\epsilon_{\mathrm{post}}
=
10^{-6}\max\{1,\eta\}.
\]

The post-update trust-region violation rate on an evaluation set \(\mathcal B\) is

\[
q_{\mathrm{postbound}}^{(k)}
=
\frac{1}{|\mathcal B|}
\sum_{s\in\mathcal B}
\mathbf 1
\left\{
\|d_{\mathrm{real}}^{(k)}(s)\|_{\widetilde G_k}
>
\eta+\epsilon_{\mathrm{post}}
\right\}.
\]

This rate is computed over the full evaluation set, including inactive and invalid states. It measures whether the realized policy change exceeds the arm's operational radius. It does not assert that invalid states possess an \(R\)-geometry certificate.

Action-box feasibility is a separate diagnostic and is not the definition of \(q_{\mathrm{postbound}}\).

---

## 7. Actor Realization

**Frozen snapshot:** $m_\text{old}$, ensemble, $\mu,\hat\Sigma,R,T$, validity, gate, execution mask, target action fixed (stop-gradient) during one actor-update block.

**Execution filter and executed displacement.**

Let \(\delta_{\mathrm{op}}(s)\) denote the raw operator displacement produced by §5 before action-feasibility filtering.

Define

\[
\mathcal S_{\mathrm{exec}}
=
\left\{
s\in\mathcal S_{\mathrm{act}}:
m_{\mathrm{old}}(s)+\delta_{\mathrm{op}}(s)
\in\mathcal A
\right\}.
\]

The executed displacement is

\[
\delta_{\mathrm{exec}}(s)
=
\mathbf 1\{s\in\mathcal S_{\mathrm{exec}}\}
\delta_{\mathrm{op}}(s).
\]

The actor target is

\[
a_{\mathrm{target}}(s)
=
m_{\mathrm{old}}(s)
+
\delta_{\mathrm{exec}}(s).
\]

The raw displacement \(\delta_{\mathrm{op}}\) is retained for gate, active-rate, and action-feasibility diagnostics. The executed displacement \(\delta_{\mathrm{exec}}\) is used for actor targets and intended–realized realization diagnostics.

**Unified actor loss — computed on the full minibatch (not restricted to execution states):**
$$\mathcal{L}_\text{actor}=\mathbb{E}_{s\sim\beta}[\|m_\theta(s)-\text{sg}[a_\text{target}(s)]\|_2^2]$$
The piecewise $a_\text{target}$ already encodes "prescribed shift on execution states, zero shift elsewhere" — no separate masking needed.

**Evaluation metrics.** Direction-cosine and norm-ratio metrics are computed only on $s\in\mathcal S_{\mathrm{exec}},$ and compare \(d_{\mathrm{real}}(s)\) against \(\delta_{\mathrm{exec}}(s)\). Do not infer execution membership from \(\delta_{\mathrm{op}}(s)\neq0\): an active but action-infeasible state has \(\delta_{\mathrm{op}}(s)\neq0\) but \(\delta_{\mathrm{exec}}(s)=0\).

*Interpretation.*
Let

\[
d_\theta(s)
=
m_\theta(s)-m_{\mathrm{old}}(s).
\]

The implemented per-state surrogate is

\[
\frac12
\left\|
d_\theta(s)-\delta_{\mathrm{exec}}(s)
\right\|_2^2
=
\frac12\|d_\theta(s)\|_2^2
-
\delta_{\mathrm{exec}}(s)^\top d_\theta(s)
+
\frac12
\|\delta_{\mathrm{exec}}(s)\|_2^2.
\]

The final term is independent of \(\theta\). At \(d_\theta(s)=0\), its actor-parameter gradient is proportional to

\[
J_\pi(s)^\top\delta_{\mathrm{exec}}(s).
\]

Thus the implementation is a critic-derived proximal policy-improvement surrogate using the **executed** displacement. At an active but action-infeasible state,

\[
\delta_{\mathrm{op}}(s)\neq0,
\qquad
\delta_{\mathrm{exec}}(s)=0,
\]

so the actor is trained to preserve its old action at that state.

### 7.1 $(\bar\eta,\text{LR})$ joint selection — full procedure

**Operational order (fixes an earlier documentation-order ambiguity: gate/matched-rate constants require $R$, hence require $\lambda$ to already be selected):**
$$\lambda \;\to\; R \;\to\; \text{operator-usefulness check} \;\to\; c_I,c_R \;\to\; c_I^\text{match},c_R^\text{match} \;\to\; \bar\eta \text{ screening (Stage 3A)} \;\to\; (\bar\eta,\text{LR}) \text{ joint selection (Stage 3B)}$$

*Stage 3A — geometric screening, per-seed then majority (no actor):*
- $\lambda$: for each candidate in $\{0.05,0.10,0.20,0.40,0.70\}$, evaluate per development seed: valid rate $\ge0.95$ (using full $\lambda$-dependent $v$), Cholesky-failure rate $\le0.01$, 95th-percentile condition number $\le\kappa_{\max}$, median direction-cosine agreement $\ge0.95$ with the next-larger grid value ($\lambda=1.0$ is the fixed comparison point for $0.70$, itself never selectable) **computed only on the common valid-state set** $V_{\lambda,\lambda^+}=V_\lambda\cap V_{\lambda^+}$; if $|V_{\lambda,\lambda^+}|<0.90\times8192$ for any seed, that candidate fails on this indicator. A candidate passes if $\ge2$ of 3 development seeds satisfy all four criteria. Select the smallest passing candidate; freeze $\lambda$, recompute $R$ with it.
- **Operator-usefulness check** (uses the frozen $R$): per seed, let $q_{\cos,\text{defined}}$ be the fraction of valid states where $\cos_{\text{iso,aniso}}$ is defined. Require **all three**: $q_{\cos,\text{defined}}\ge0.90$, median $\cos_{\text{iso,aniso}}\le0.98$ (among defined values), and $\ge25\%$ of defined-cosine valid states with $\cos_{\text{iso,aniso}}\le0.95$. If $<2$ of 3 seeds pass: stop, report a negative operator-usefulness result (do not proceed to Stage 4, do not switch substrate).
- $c_I,c_R$ (independently, using frozen $R$): for each seed $r$ and geometry $G\in\{I,R\}$, compute $q_{r,G}(c)$ = active rate at candidate $c\in\{0.5,1.0,2.0\}$ on that seed's calibration manifest. Form the cross-seed selection statistic $\tilde q_G(c) = \text{median}_{r\in\{1,2,3\}} q_{r,G}(c)$. Select a single global $c_G^*$: if $\tilde q_G(1.0)\in[0.2,0.8]$ then $c_G^*=1.0$; otherwise select $c_G^*=\arg\min_c|\tilde q_G(c)-0.5|$, tie-break larger $c$. After selecting $c_G^*$, verify that $|\{r: q_{r,G}(c_G^*)\in[0.2,0.8]\}|\ge2$ (the single global threshold is acceptable in at least 2 of 3 seeds). If this majority check fails: halt.
- $c_I^\text{match},c_R^\text{match}$: pool all three seeds' scores $z_I=\|\mu\|/s_\text{disp}$ (resp. $z_R=\sqrt{T_R}/s_\text{disp}$) with equal seed weighting, using only finite scores from full-valid states; **each seed must contribute $\ge2048$ finite full-valid scores** — if any seed falls below this, matched-rate fitting for that geometry fails and Stage 3A halts with `HALT_MATCHED_RATE_FIT_FAILURE`. Among a discrete set of empirical candidate thresholds derived from the pooled scores, select the one minimizing $|\hat q_\text{active}(c)-q_\star|$, $q_\star=0.5$; tie-break larger threshold. (Avoids library-dependent continuous-quantile interpolation ambiguity and matches the strict-inequality gate actually used at runtime.) After selecting the discrete empirical threshold, compute the achieved equal-seed-weighted active rate. For each geometry $G\in\{I,R\}$, require

    $$
    \left|
    \widehat q_G(c_G^{\mathrm{match}})
    -
    q_\star
    \right|
    \le
    \epsilon_{\mathrm{match}},
    \qquad
    q_\star=0.50,
    \qquad
    \epsilon_{\mathrm{match}}=0.02.
    $$

    If either the isotropic or anisotropic matched-rate fit violates this tolerance, halt Stage 3A with `HALT_MATCHED_RATE_FIT_FAILURE`.
- $\bar\eta$ screen: for each $\bar\eta\in\{0.01,0.025,0.05\}$, per seed check $\max_{k\in\{3,5,6\}}q_\text{reject}^{(k)}(\bar\eta)\le0.10$; candidate survives if $\ge2$ of 3 seeds pass. **Only $\{0.01,0.025\}$ are eligible as Stage-3B primary candidates**; $0.05$ remains a feasibility/sensitivity diagnostic only.

*Stage 3B — joint $(\bar\eta,\text{LR})$ selection (actor copies, no environment interaction):* for each development seed, use the actor checkpoint at the common accepted Stage-1 horizon $H_{\mathrm{accept}}$.

**The manifest is sampled from the replay snapshot at the common accepted Stage-1 horizon $H_\text{accept}$.** The seed's Stage-3A calibration manifest contains 8192 transition IDs in one frozen deterministic order. Let $B$ be the official TD3 training batch size recorded in the frozen environment manifest (default 256, §10). Define

$$
\mathcal B_{\mathrm{update}}
=
\{1,\ldots,B\},
\qquad
\mathcal B_{\mathrm{eval}}
=
\{B+1,\ldots,8192\}.
$$

The first $B$ states form the one-step actor-smoke update minibatch. The remaining $8192-B$ states form the held-apart realization-evaluation batch. The update states must not be included in Stage-3B realization metrics.

**Candidate search order (lexicographic, primary $\bar\eta$ values only):**
$$(\bar\eta,\text{LR}) \in \{(0.025, 3\times10^{-4}),\ (0.025, 1\times10^{-4}),\ (0.01, 3\times10^{-4}),\ (0.01, 1\times10^{-4})\}$$
(Only $\bar\eta\in\{0.01,0.025\}$ are primary candidates — $0.05$ is diagnostic only and never appears in this list. Candidates screened out in Stage 3A are skipped. Try in the listed order; the first qualifying candidate is selected.)

For every candidate and every arm family:

- start from an independent copy of the same actor checkpoint ($H_{\mathrm{accept}}$),
- initialize a fresh Adam optimizer,
- take **exactly one** Adam optimizer step using the full unified actor loss (§7, piecewise-target, full $\mathcal{B}_{\mathrm{update}}$ minibatch) — this mirrors real training's per-update step count; more steps would let a candidate converge toward the target and pass artificially,
- evaluate only on $\mathcal B_{\mathrm{eval}}$,
- never chain updates across candidates or arm families.

Then, on the held-apart $8192-B$-state evaluation batch $\mathcal B_{\mathrm{eval}}$, restricted explicitly to \(s\in\mathcal S_{\mathrm{exec}}\), comparing \(d_{\mathrm{real}}\) with \(\delta_{\mathrm{exec}}\), evaluate the three arm families $k\in\{3,5,6\}$ (isotropic/no-gate, anisotropic/no-gate, canonical anisotropic/gate — the other arms, including 4, 7, 8, 9, are not part of Stage 3B; $q_\text{postbound}$ is computed only for $k\in\{3,5,6\}$ here):

$$\text{median}\,\cos(d_\text{real},\delta_{\mathrm{exec}}^{(k)}(s))\ge0.9, \qquad \text{median}\,\|d_\text{real}\|/\|\delta_{\mathrm{exec}}^{(k)}(s)\|\in[0.5,1.5], \qquad q_\text{postbound}\le0.01 \text{ (over } \mathcal{B}_\text{eval})$$
A development seed "passes" a candidate if all three arm families satisfy all three bounds. A candidate is accepted once it passes in $\ge2$ of 3 seeds. First qualifying candidate in preference order is selected; if none, halt.

**10-step hard safety veto (any-failure, not majority — consistent with "hard veto").** For every surviving candidate, seed, and arm family, start from a **fresh copy of the original actor checkpoint at $H_\text{accept}$** with a fresh Adam optimizer state (not a continuation from the primary 1-step update). Execute exactly **10 consecutive actor optimizer steps** on the same frozen $\mathcal{B}_\text{update}$, frozen targets, and frozen geometry snapshot. This is a **10-step run in total** — not the primary one-step update followed by 10 additional steps (which would total 11). Evaluate safety conditions after every step on $\mathcal{B}_\text{eval}$. Reject the candidate and advance to the next in the lexicographic order if **any single** seed–arm-family combination at any of the 10 steps exhibits: NaN/Inf loss or parameters, actor loss $>10\times$ its step-0 value, or $q_\text{postbound}>0.01$.

**Schedule:** actor update every 2 critic updates, 1 Adam step per update — matches the Stage 3B criterion by construction. Target actor Polyak-updated identically regardless of arm.

### 7.2 Diagnostic logging cadence (cost control)

Computing full realized-shift diagnostics over a large fixed batch on every actor update is prohibitively expensive. Three tiers (binding defaults per §0's manifest-freeze principle):

- **Every actor update:** cheap, current-training-minibatch-only — intended–realized norm/cosine, execution rate, bound-violation rate, actor loss.
- **Periodic (default: every 5k environment steps):** sample a **new** snapshot-specific batch of 1024 replay states using `rng_diagnostic_batch` — not reused at later checkpoints (an earlier draft's word "fixed" here conflicted with the pilot protocol's actual design, which resamples every snapshot; Stage 1/2's collapse/stability indicators need a representative snapshot of current ensemble behavior, not a fixed set of states tracked over time, so fresh sampling is correct and this wording is the one that needed fixing). Save the transition-ID manifest for each snapshot. Compute: \(\mu,R,\delta_{\mathrm{op}},\delta_{\mathrm{exec}}, d_{\mathrm{real}},\widetilde M\), together with active, execution, infeasibility, uncertified-leakage, and post-update bound-violation rates.
- **Major checkpoints (default: every 100k environment steps):** sample a new snapshot-specific batch of 8192 replay states using `rng_diagnostic_batch`, distinct from the fixed Stage-3 calibration manifest (which is sampled once per development seed and reused throughout Stage 3A/3B, §5–6). If evaluation and a scheduled major diagnostic occur at the same environment step, run the evaluation episodes normally and run exactly one scheduled 8192-state diagnostic computation — do not trigger a second diagnostic computation merely because evaluation also occurs at that step.

---

## 8. Numerical Edge Cases

Zero ensemble gradient: inactive. Identical-gradient collapse: caught at §4 step 2. $N_\text{valid}<2$: diagnostic guard, no division by zero. Rank-deficient $\hat\Sigma$: guarded by $N_\text{valid}\ge N_{\min}$ + shrinkage/floor. Extreme condition number: flagged via validity, never silently clipped. NaN/Inf per critic: excluded per §4 step 1. Cholesky failure: invalid. Action-bound violation: handled only by the execution filter, never by clipping $\delta$. $\|R^{-1}\mu\|=0$: inactive.

---

## 9. RNG Stream Discipline

Fixed-order derivation from a single top-level seed via `numpy.random.SeedSequence.spawn()` (or equivalent), in this order:
```
actor_init, base_init, geo_init, geo_mask, geo_subset, replay, td3_target_noise, 
env_exploration, env_reset, eval_env, diagnostic_batch, calibration_batch
```

| Stream | Governs |
|---|---|
| `rng_actor_init` | Actor network initialization |
| `rng_base_init` | Base critic initialization |
| `rng_geo_init` | Geometry critic initialization (per-critic, independent draws) |
| `rng_geo_mask` | Bootstrap bitmask draws |
| `rng_geo_subset` | Recursive-geo target subset — unused in shadow-geo |
| `rng_replay` | Minibatch sampling |
| `rng_td3_target_noise` | Target-policy smoothing noise |
| `rng_env` (`env_exploration`) | Environment exploration noise |
| `rng_env_reset` | Episode reset sequence — see semantics note below |
| `rng_eval_env` (optional) | Evaluation-episode randomness, if a distinct environment instance is used |
| `rng_diagnostic_batch` | Stage-1 periodic diagnostic-state sampling and Stage-4 periodic diagnostic batches |
| `rng_calibration_batch` | Stage-3A fixed 8192-state calibration/diagnostic manifests. The first $B$ states of this manifest also serve as the Stage-3B actor-smoke update minibatch, so no separate `rng_actor_smoke_batch` is needed |

Diagnostic, calibration, and actor-smoke sampling must never consume `rng_replay`. Turning diagnostics on or off must leave the training minibatch sequence unchanged.

A Stage-4 seed is a paired seed across arms: for example, seed 30 is used independently for each of Arms 1–9. Arm identity does not alter the top-level seed or the child-stream spawn order.

**`rng_env_reset` semantics (important — do not silently change official TD3 behavior):** this stream governs the environment's reset/episode-seeding sequence being kept separate from `rng_env`'s exploration-noise draws, so that geometry-critic code cannot affect episode boundaries even indirectly. It does **not** mean "reseed the environment every episode." The training environment is seeded once at construction; subsequent episode resets follow the environment's own internal RNG sequence, **unless the pinned official code explicitly reseeds every episode** — in which case mirror that exact behavior, not a new one.

Geometry-critic streams must never consume from base/actor/environment streams.

---

## 10. Numeric Defaults and Seeds

| Quantity | Value |
|---|---|
| $N_G$ | 10 |
| $N_{\min}$ | 8 |
| $p_\text{mask}$ | 0.8 primary; $\{0.5,1.0\}$ diagnostic |
| $\lambda$ | candidates $\{0.05,0.10,0.20,0.40,0.70\}$, $1.0$ reference-only; smallest passing (§7.1) |
| $\epsilon_\text{scale}$ | $\max\{10^{-12},\ 10^{-6}\cdot\text{median}\,s_\Sigma^2(s)\}$, fit on the fixed 450k–500k window, $N_\text{valid}\ge N_\min$ states only |
| $\epsilon_\text{scale}$ fit minimum | total $\ge8192$; every development seed $\ge2048$ — the per-seed minimum ensures that a single seed with unusually sparse valid states cannot silently under-weight its gradient-scale distribution in the pooled median; $3\times2048=6144$ guarantees seeds are at least three-quarters of the way to an equal-split $8192/3\approx2731$, with $8192-6144=2048$ reserved as a skew budget. Both the total and per-seed floors are required simultaneously; failure of either is treated as a substrate-level fit failure (not a single-seed vote), since $v_\text{raw}$ cannot be defined without $\epsilon_\text{scale}$ in hand. (design choice, not statistically derived) |
| $\epsilon_\text{floor}$ | $10^{-2}$ |
| $\epsilon_{\mathrm{match}}$ | $0.02$, maximum permitted absolute deviation between the achieved equal-seed-weighted active rate and $q_\star=0.50$ |
| $\kappa_{\max}$ | $10^3$ |
| $\epsilon_T,\epsilon_D,\epsilon_{\cos}$ | $10^{-8}$ each. $\epsilon_T$ guards $T_R$ in $\kappa_R$; $\epsilon_D$ guards the $D_\text{rel}$ denominator; $\epsilon_{\cos}$ is the separate norm floor for $\cos_{\text{iso,aniso}}$ — compute only if $\|\mu\|_2>\epsilon_{\cos}$ **and** $\|x\|_2>\epsilon_{\cos}$ where $x=R^{-1}\mu$ from the Cholesky solve (distinct from $\epsilon_T$ since $T_R$ and these norms are different quantities with different units) |
| $\epsilon_\text{bnd}$ | $10^{-6}$, relative half-width used in S1 Family (iii) **boundary-neighborhood regression test only**: $\rho_-=s_T(1-\epsilon_\text{bnd})$ (expect active), $\rho_0=s_T$ (expect inactive), $\rho_+=s_T(1+\epsilon_\text{bnd})$ (expect inactive). The exact boundary $\rho_0=s_T$ is the primary test; $\epsilon_\text{bnd}$ is not used in the fixture itself, only in the two flanking neighborhood checks |
| Training batch size $B$ | 256 (official TD3 default; Stage-3B update minibatch uses $\mathcal{B}_{\mathrm{update}}=\{1,\ldots,B\}$ from the Stage-3A calibration manifest, §7.1; if the pinned official code uses a different value, record it in the frozen environment manifest and that value supersedes this default) |
| $\epsilon_\text{post}$ | $10^{-6}\max\{1,\eta\}$, numerical tolerance for the realized trust-region bound in $q_\text{postbound}$ (§6); also serves as the "non-negligible movement" floor in $q_\text{uncertified}$ (§6) |
| $D_\text{rel}$ collapse threshold | $10^{-4}$ — operational, binding for this reference pilot; not a theoretical boundary |
| $\epsilon_{\log D}$ | $10^{-12}$, log-floor for $D_\text{rel}$ comparisons (guards $\log(0)$ when median $D_\text{rel}\to0$; `DRPO_pilot_protocol.md` §3.4) |
| $q_\text{reject}$ threshold | $0.10$, max over $k\in\{3,5,6\}$ |
| $\bar\eta$ | screen $\{0.01,0.025,0.05\}$; Stage-3B primary $\{0.01,0.025\}$ only |
| $c$ (norm-scale gate) | grid $\{0.5,1.0,2.0\}$ |
| $q_\star$ (matched-rate) | 0.50 |
| Tier-2 GPU parameter tolerance | $10^{-6}$, fixed before any Tier-2 run |
| Diagnostic cadence | every update (cheap) / 5k steps (1024-state) / 100k steps (8192-state) — binding defaults, see §0 |
| Periodic diagnostic sample | 1024 replay states every 5k environment steps |
| Major diagnostic sample | new snapshot-specific 8192-state replay sample every 100k environment steps |
| Sampling rule | without replacement within each snapshot where replay capacity permits |
| Training-RNG isolation | diagnostic sampling uses `rng_diagnostic_batch`, never `rng_replay` |

The only fixed 8192-state manifest is the per-seed Stage-3A/3B calibration manifest. Periodic and major training diagnostics are newly sampled at each scheduled checkpoint.

**Recommended seeds** (exact values, for full reproducibility — not just counts):

| Stage | Seeds |
|---|---|
| 0 | 0, 1 |
| 1 | 10, 11, 12 |
| 4A | 20, 21, 22 |
| 4B | 30, 31, 32, 33, 34 |
| 5A | 40, 41, 42 |
| 5 | 50, 51, 52, 53, 54 |

---

## 11. Synthetic Tests

### S1 — Algebraic correctness (quadratic oracle)

Let

\[
Q^*(a)
=
c+g^{*\top}a-\frac12a^\top Ha,
\qquad
H\succ0,
\qquad
a_0=0.
\]

The robust operator problem solved by the analytic implementation and the pinned convex solver is

\[
\max_{\delta}
\left[
\mu^\top\delta
-
\rho\sqrt{\delta^\top R\delta}
\right]
\quad
\text{subject to}
\quad
\delta^\top R\delta\le\eta^2.
\]

For each case:

- \(A,B\) have i.i.d. standard-normal entries;
- \(R=AA^\top+0.1I\), then normalize so that \(\operatorname{tr}(R)/d_a=1\);
- \(H=BB^\top+0.1I\);
- \(\mu\sim\mathcal N(0,I)\);
- \(T_R=\mu^\top R^{-1}\mu\);
- \(\eta=0.05\sqrt{d_a}\);
- \(\mathcal A=[-1,1]^{d_a}\);
- compute the Cholesky factor \(L_R\) such that \(R=L_RL_R^\top\);
- draw a unit vector \(u\), and define
  \[
  e=q\rho L_Ru.
  \]
  Then
  \[
  e^\top R^{-1}e=q^2\rho^2.
  \]
- define \(g^*=\mu+e\).

Set

\[
L_Q:=\lambda_{\max}(H).
\]

The exact finite improvement is

\[
\Delta Q^*(\delta)
=
Q^*(\delta)-Q^*(0)
=
g^{*\top}\delta
-
\frac12\delta^\top H\delta.
\]

All smoothness and certificate checks use \(L_Q\) and the exact \(\Delta Q^*(\delta)\) above.

```
test seeds: 1000–1099
action dimensions: {2, 4, 8}
cases per dimension: 100
dtype: float64
SPD construction: R = A A^T + 0.1 I
solver: one pinned convex solver and version [USER-SUPPLIED]
analytic-vs-solver max error: 1e-8
R-norm constraint residual: 1e-8
solver objective/feasibility tolerance: 1e-8  (applies to Family (iii) solver assertions; exact boundary uses the same stored scalar, requiring no construction tolerance)
```

**Fixture generator:** for seed $1000+i$, $i=0,\ldots,99$: family $= i \bmod 4$ (yields exactly 25 cases per family per action dimension, cycling (i)→(ii)→(iii)→(iv) repeatedly). Per case: $A,B\sim$ i.i.d. standard normal, $R=AA^\top+0.1I$ then trace-normalized to $\text{tr}(R)/d_a=1$; $H=BB^\top+0.1I$; $\mu\sim\mathcal{N}(0,I)$; compute $T_R=\mu^\top R^{-1}\mu$ via Cholesky solve; $\eta=0.05\sqrt{d_a}$; $\mathcal{A}=[-1,1]^{d_a}$; Cholesky factor $L_R$ with $R=L_RL_R^\top$; draw unit vector $u$ uniformly; define $e=q\rho L_Ru$, so $e^\top R^{-1}e=q^2\rho^2$ exactly. Set $g^*:=\mu+e$ (the oracle gradient), consistent with the theory note's $e_\nu=g_\nu^*-\mu_\nu$.

#### Family (i): calibration success, strict gate pass

\[
\rho=0.5\sqrt{T_R},
\qquad
q=0.5.
\]

Expected behavior: gate active and the analytic optimizer lies on the \(R\)-norm boundary.

#### Family (ii): calibration success, strict gate fail

\[
\rho=1.5\sqrt{T_R},
\qquad
q=0.5.
\]

Expected behavior: gate inactive and \(\delta_{\mathrm{analytic}}=0\).

#### Family (iii): exact equality boundary

\[
q=0.5.
\]

Compute one scalar

\[
s_T:=\sqrt{T_R}
\]

and assign

\[
\rho_0:=s_T
\]

using that same stored scalar value. The runtime gate comparison is

\[
s_T>\rho_0,
\]

which must evaluate to `False`. Expected analytic behavior is therefore

\[
\delta_{\mathrm{analytic}}=0.
\]

**Determinism note.** In Python/PyTorch with standard 64-bit IEEE 754 arithmetic, comparing a float64 variable to itself (`sT > sT`) always evaluates to `False` — this is not environment-dependent when both operands are provably the same stored value. The implementation must use a single stored scalar for both sides (e.g., `s_T = torch.sqrt(T_R); gate = s_T > s_T`), never recompute `sqrt(T_R)` independently for each side, to avoid any possible compiler-reordering or extended-precision ambiguity in non-Python contexts. This requirement is captured in the Tier-1 checklist item below.

In addition, perform a boundary-neighborhood regression check:

\[
\rho_-:=s_T(1-\epsilon_{\mathrm{bnd}})
\quad\Rightarrow\quad
\text{active},
\]

\[
\rho_0:=s_T
\quad\Rightarrow\quad
\text{inactive},
\]

\[
\rho_+:=s_T(1+\epsilon_{\mathrm{bnd}})
\quad\Rightarrow\quad
\text{inactive},
\]

with

\[
\epsilon_{\mathrm{bnd}}=10^{-6}.
\]

The \((1+\epsilon_{\mathrm{bnd}})\) case is a near-boundary gate-fail regression test; it is not itself the equality-boundary case.

#### Family (iv): calibration failure, strict gate pass

\[
\rho=0.5\sqrt{T_R},
\qquad
q=1.5.
\]

The operator optimization test still applies, but calibration-dependent certificate claims are not asserted.

#### Family-specific assertions

For Families (i) and (iv):

\[
\left\|
\delta_{\mathrm{analytic}}
-
\delta_{\mathrm{solver}}
\right\|_\infty
\le10^{-8},
\]

\[
\left|
\delta_{\mathrm{analytic}}^\top
R
\delta_{\mathrm{analytic}}
-
\eta^2
\right|
\le10^{-8}.
\]

For Family (ii):

\[
\delta_{\mathrm{analytic}}=0,
\qquad
\left\|
\delta_{\mathrm{solver}}
\right\|_\infty
\le10^{-8}.
\]

The \(R\)-norm equality assertion is not applied to inactive cases.

For Family (iii):

\[
\delta_{\mathrm{analytic}}=0.
\]

Because the robust optimizer need not be unique at exact equality, do not require vector equality between the analytic tie-break and the generic solver output. Instead require

\[
\delta_{\mathrm{solver}}^\top
R
\delta_{\mathrm{solver}}
\le
\eta^2+10^{-8},
\]

and

\[
\left|
\mu^\top\delta_{\mathrm{solver}}
-
\rho_0
\sqrt{
\delta_{\mathrm{solver}}^\top
R
\delta_{\mathrm{solver}}
}
\right|
\le10^{-8},
\]

and additionally verify that the solver's objective value does not exceed the analytic inactive value of $0$:

\[
\mu^\top\delta_{\mathrm{solver}}
-
\rho_0
\sqrt{
\delta_{\mathrm{solver}}^\top
R
\delta_{\mathrm{solver}}
}
\le
10^{-8}.
\]

(This upper bound confirms that the solver has not found a strictly better solution than the inactive tie-break $\delta=0$, which would indicate an error in the boundary convention.)

#### Calibration-certificate assertions

For calibration-success Families (i)–(iii), first verify the calibration event holds:
$$e^\top R^{-1}e \le \rho^2 + 10^{-8}.$$

For the analytic displacement, verify the robust first-order lower bound (Corollary 1):
$$g^{*\top}\delta_{\mathrm{analytic}} \ge \mu^\top\delta_{\mathrm{analytic}} - \rho\sqrt{\delta_{\mathrm{analytic}}^\top R\,\delta_{\mathrm{analytic}}} - 10^{-8}.$$

Using $L_Q = \lambda_{\max}(H)$ (the largest eigenvalue of the Hessian of $Q^*$, which equals $\|H\|_2$ since $H\succ0$), verify the finite-improvement lower bound (Theorem 2 / smooth lower bound):
$$\Delta Q^*(\delta_{\mathrm{analytic}}) \ge \mu^\top\delta_{\mathrm{analytic}} - \rho\sqrt{\delta_{\mathrm{analytic}}^\top R\,\delta_{\mathrm{analytic}}} - \frac{L_Q}{2}\|\delta_{\mathrm{analytic}}\|_2^2 - 10^{-8}.$$

For active Family (i) only, additionally verify the linear gain identity (Corollary 1, active case):
$$\left|\mu^\top\delta_{\mathrm{analytic}} - \rho\sqrt{\delta_{\mathrm{analytic}}^\top R\,\delta_{\mathrm{analytic}}} - \eta(\sqrt{T_R}-\rho)\right| \le 10^{-8}.$$

These calibration-dependent assertions are not applied to Family (iv), whose purpose is to violate the calibration premise — asserting them there would make the test circular.



### S2 — Common-bias invisibility and pooled-calibration stress test

S2 verifies two properties required by the theory: **(1) common-bias invisibility** — shared bias $b$ does not affect $\hat\Sigma$ (the ensemble covariance is blind to common-mode errors); **(2) pooled-calibration stress** — a pooled threshold inflates as theory predicts when affected-state mass varies.

S2 uses **no** DRPO operator, no policy mean $\mu$, no $T_R$, no $\rho$, and no matched-rate calibration.

```
test seeds:               2000–2019
action dimensions:        {2, 8}
N_G:                      10
sigma_eps:                0.10
b_mag formula:            3 * sigma_eps / sqrt(N_G)
alpha (miscoverage):      0.10  (threshold quantile = 1-alpha = 0.90)
states per repetition:    10,000 (split 5,000 cal / 5,000 test)
repetitions:              20
dtype:                    float64
covariance matrix max error: 1e-10
```

**Fixture construction (per repetition and action dimension — the same draws are reused across all conditions within a repetition; seed $2000+\text{rep}$):**

1. Draw a random orthogonal matrix $U$ (Gram–Schmidt of a random Gaussian matrix). Build the **fixed-spectrum** geometry matrix
$$R = U\,\text{diag}(0.25,\underbrace{1,\ldots,1}_{d_a-2},1.75)\,U^\top,$$
trace-normalized so $\text{tr}(R)/d_a=1$. Extract eigenvectors: $v_\min$ (eigenvalue 0.25) and $v_\max$ (eigenvalue 1.75).

2. Draw critic noise **anisotropic** with the same geometry as $R$. **These draws are generated once and reused across all direction conditions ($v_\min$, $v_\max$) and all affected-mass conditions ($p\in\{0.05,0.20\}$) within this repetition:**
$$\varepsilon_j(s) \sim \mathcal{N}(0,\,\sigma_\varepsilon^2 R), \quad j=1,\ldots,N_G,\; s=1,\ldots,10{,}000.$$
Set oracle gradient $g^*(s)=0$ for all states.

3. Bias magnitude $b_\text{mag} = 3\sigma_\varepsilon/\sqrt{N_G}$ (scales with ensemble-mean noise magnitude).

4. Generate **one** calibration permutation and **one** test permutation of the 5,000 states in each split. Define nested affected sets using the same permutations across both $p$ values:
$$S_{\text{aff},0.05} = \text{first } \lfloor 0.05\cdot n_\text{cal}\rfloor \text{ states of calibration permutation}, \quad S_{\text{aff},0.20} = \text{first } \lfloor 0.20\cdot n_\text{cal}\rfloor \text{ states}$$
(and correspondingly for the test split). This gives $S_{\text{aff},0.05} \subset S_{\text{aff},0.20}$ within each split, making the threshold ordering assertion ($\rho_{0.20,\min}>\rho_{0.05,\min}$) variance-reducing and logically tight.

For each direction condition $v\in\{v_\min,v_\max\}$ and each mass $p\in\{0.05,0.20\}$, compute $g_j(s)$ using the shared noise draws and the appropriate $S_\text{aff}$:
$$g_j(s) = b(s) + \varepsilon_j(s), \quad b(s) = \begin{cases} b_\text{mag}\cdot v & s\in S_\text{aff} \\ 0 & s\notin S_\text{aff} \end{cases}$$

**Oracle-center score.** Set $\bar g(s) = \frac1{N_G}\sum_j g_j(s)$. Oracle error:
$$e_\text{oracle}(s) = g^*(s)-\bar g(s) = -(b(s)+\bar\varepsilon(s)), \qquad \bar\varepsilon(s)=\tfrac1{N_G}\sum_j\varepsilon_j(s).$$
Calibration score: $z(s) = \sqrt{e_\text{oracle}(s)^\top R^{-1}\,e_\text{oracle}(s)}$ (computed via Cholesky solve).

**Calibration threshold** (on calibration split only):
$$k = \min\!\left\{n_\text{cal},\left\lceil(n_\text{cal}+1)(1-\alpha)\right\rceil\right\},\qquad \alpha=0.10,$$
$$\rho_p = z_{(k)}^\text{cal} \quad (k\text{-th order statistic of }\{z(s)\}_{s\in\mathcal{I}_\text{cal}}).$$
Baseline threshold $\rho_0$ uses the same formula with $b=0$ (unbiased ensemble on the same calibration split).

**Test-set coverage** (on test split only):
$$\widehat{\text{Cov}}_{\text{aff},p} = \frac{\sum_{s\in\mathcal{I}_\text{test}}\mathbf{1}\{s\in S_\text{aff},\;z(s)\le\rho_p\}}{|S_\text{aff}\cap\mathcal{I}_\text{test}|}.$$

**Per-repetition pass criteria** (all must hold simultaneously; $\ge18$ of 20 repetitions must pass):

1. **Common-bias covariance invisibility:**
$$\max_s\left|\hat\Sigma_\text{biased}(s)-\hat\Sigma_\text{unbiased}(s)\right|_\infty \le 10^{-10}$$
where $\hat\Sigma_\text{biased}$ uses the $b\neq0$ ensemble and $\hat\Sigma_\text{unbiased}$ uses $b=0$ on the same $\varepsilon_j$ draws. This verifies that $\hat\Sigma$ is algebraically blind to the common bias.

2. **Mahalanobis direction ordering:** define the amplification factor for each direction condition,
$$A_\min = \frac{b_\min^\top R^{-1}b_\min}{\|b_\min\|_2^2}, \qquad A_\max = \frac{b_\max^\top R^{-1}b_\max}{\|b_\max\|_2^2},$$
where $b_\min = b_\text{mag}\cdot v_\min$, $b_\max = b_\text{mag}\cdot v_\max$. Require $A_\min > A_\max$. (These are deterministic per fixture — they depend only on $R$ and $b_\text{mag}$, not on the stochastic $\varepsilon_j$, so this condition holds or fails identically across the 20 repetitions. Its role is to confirm that the fixture's $R$ actually produces the intended eigenvalue asymmetry.)

**Pooled-calibration assertions use the small-eigenvalue-aligned condition $v_{\min}$ only.** Write resulting thresholds as $\rho_{p,\min}$ for $p\in\{0,0.05,0.20\}$. The $v_{\max}$ condition is used solely for the paired Mahalanobis direction-ordering assertion (criterion 2).

3. **Global conservatism at $p=0.20$:** $\rho_{0.20,\min} > \rho_{0,\min}$ and $\rho_{0.20,\min} > \rho_{0.05,\min}$.

4. **Silent undercoverage at $p=0.05$, with marginal coverage check:** define pooled test-set coverage
$$\widehat{\text{Cov}}_{\text{all},p,\min} = \frac{1}{n_\text{test}}\sum_{s\in\mathcal{I}_\text{test}}\mathbf{1}\{z(s)\le\rho_{p,\min}\}.$$
For $p\in\{0.05,0.20\}$, require $0.88 \le \widehat{\text{Cov}}_{\text{all},p,\min} \le 0.92$ (confirms the pooled threshold is globally valid — i.e., total miscoverage is near $\alpha=0.10$, not a pathological threshold). For $p=0.05$ simultaneously require $\widehat{\text{Cov}}_{\text{aff},0.05,\min} < 0.90$ (the affected-subgroup is silently undercovered despite the pooled threshold appearing globally correct). Without this joint condition, a broken threshold that degrades all coverage could satisfy the subgroup bound without demonstrating silent undercoverage.

**Aggregation across action dimensions:** the 18-of-20 repetition requirement applies separately for each $d_a\in\{2,8\}$. Both action dimensions must pass.

No RL benchmark before S1, S2 pass.


## 12. Stage-0 Mechanical Pass Criteria

(Full procedural context in `DRPO_pilot_protocol.md` §2; the criteria themselves, being purely mechanical and code-facing, are specified here.) All of: run completes its target step count without exception; no NaN/Inf in actor or critic loss; no NaN/Inf in observations, actions, or rewards; no action-bound violations; replay buffer size and update count match expected values; evaluation episodes terminate normally; evaluation return is finite; a saved-and-restored checkpoint reproduces identical actions on a fixed test-state batch. **Return improvement is deliberately not a criterion** — Stage 0 is a toolchain/instrumentation sanity gate, not a performance check.

---

## 13. Acceptance Testing — Three Tiers

**Tier 1 (pre-Stage 0):**
- [ ] Execution-filter regression: an active state whose raw target violates the action bounds satisfies \(\delta_{\mathrm{op}}\neq0\), \(\delta_{\mathrm{exec}}=0\), receives \(a_{\mathrm{target}}=m_{\mathrm{old}}\), and is excluded from intended–realized cosine/norm-ratio metrics
- [ ] Exact gate boundary: use the same stored scalar $s_T=\sqrt{T_R}$ for both sides of the comparison, set $\rho=s_T$, and verify inactive tie-break $\delta=0$
- [ ] Boundary neighborhood: $\rho_-=s_T(1-\epsilon_{\mathrm{bnd}})$ is active; $\rho_0=s_T$ and $\rho_+=s_T(1+\epsilon_{\mathrm{bnd}})$ are inactive
- [ ] Random SPD $R$: analytic $\delta^*$ matches convex solver
- [ ] Strict gate ($\rho=0.5\sqrt{T_R}$: active, $\delta\neq0$), gate-fail ($\rho=1.5\sqrt{T_R}$: inactive, $\delta=0$), $R=I$-limit checks
- [ ] Scale invariance test
- [ ] Identical-gradient collapse caught at §4 step 2
- [ ] $N_\text{valid}<N_{\min}\Rightarrow v(s)=0$; correct $N_\text{valid}$-denominator
- [ ] $N_\text{valid}<2$: no division by zero
- [ ] $v_\text{raw}(s)$ independent of $\lambda$ (regression test: unchanged when $\lambda$ varies with $N_\text{valid},s_\Sigma^2$ fixed)
- [ ] $D_\text{rel}(s)$ independent of $\lambda$ (regression test: unchanged when $\lambda$ varies) — **distinct from** the $\cos_{\text{iso,aniso}}$ test below, which should change with $\lambda$
- [ ] Arm-specific $\widetilde M_I$ vs. $\widetilde M_R$ correct norm, regression test
- [ ] Gradient-shape/degeneracy test ($[N_G,B,d_a]$, not all identical)
- [ ] Bootstrap bitmask reproducibility across processes
- [ ] Safe-division guards return `undefined`, not 0 (including $\cos_{\text{iso,aniso}}$'s dedicated $\epsilon_{\cos}$ guard, distinct from $\epsilon_T$)
- [ ] Relative-flooring reconstruction test: on float64 CPU, $\|\Sigma_\text{floored}-\Sigma_\text{floored}^\top\|_\infty\le10^{-12}$ **before** the numerical resymmetrization step (a tolerance-based check, not exact equality — floating-point matrix products do not guarantee bit-exact symmetry even for a mathematically-correct construction; this tolerance is far below the residual the missing-$U^\top$ bug would produce, so it still discriminates the bug correctly)
- [ ] $q_\text{reject}^{(k)}$ per arm family, max-aggregation correct
- [ ] $\epsilon_\text{scale}$ fitting excludes $N_\text{valid}<N_{\min}$ states — regression test
- [ ] Matched-rate discrete-threshold search reproducible across library versions (no dependence on a continuous-quantile implementation)
- [ ] S1, S2 pass
- [ ] Numerical edge cases (§8) handled correctly
- [ ] Frozen-snapshot unit test; RNG-stream isolation unit test (including `rng_actor_init`/`rng_env_reset`); seed-derivation order test (matches §9's fixed spawn order)
- [ ] Recursive geometry-target Polyak coefficient, cadence, and update ordering match the frozen §3.4 contract

**Tier 2 (pre-Stage 1) — three-sub-tier RNG-isolation test, fresh runs (not a comparison against Stage 0):**

Tier 2A and Tier 2B are executed separately for both production geometry branches:

1. Run A versus Run B-shadow;
2. Run A versus Run B-recursive.

Each comparison starts from the same branch-appropriate frozen initial checkpoint and uses the same shared-stream inputs. The recursive comparison must exercise its geometry target networks, subset sampling, and target-update schedule defined in §3.4.

Both shadow and recursive comparisons must pass Tier 2A and Tier 2B before Stage 1 begins. Run B-shadow and Run B-recursive are not compared directly with each other.

*Tier 2A — deterministic online exact-equality hard gate.*

Run A contains the official base TD3 path only. Run B contains the official base TD3 path plus the **fully active geometry path**. In Run B, geometry critics must execute the full production sequence: forward pass, bootstrap-mask lookup, loss computation, backward pass, per-critic optimizer step or prescribed skip, target-network update (recursive branch only), and diagnostic logging at the required cadence. Geometry outputs remain disconnected from the base actor/critic computation graph and update path.

Run both configurations in CPU deterministic mode with identical top-level seeds and identical shared-stream derivations. Complete exactly $10{,}000$ base-critic optimizer updates after the official TD3 warmup condition is satisfied.

At every logged checkpoint, require exact equality between Run A and Run B for:
- base actor parameters, base critic parameters, base target-network parameters,
- base actor and critic optimizer states,
- replay transition IDs, TD3 target-noise tensors, environment actions,
- all RNG states in streams shared by the base path.

Geometry-exclusive RNG streams (`rng_geo_init`, `rng_geo_mask`, `rng_geo_subset`) are not compared because Run A does not consume them — their isolation from the shared streams is precisely what this test verifies. Any divergence in a shared quantity fails Tier 2A and blocks Stage 1.

*Tier 2B — pre-serialized fixed-data GPU tolerance gate.* This test runs entirely on GPU and compares Run A against Run B within GPU mode — **not** against Tier 2A's CPU outputs (CPU and GPU floating-point results differ legitimately). Procedure:

1. Serialize a single replay snapshot (fixed set of transition IDs) and pre-generate a sequence of exactly 100 minibatch draws and 100 target-noise tensors from `rng_replay` and `rng_td3_target_noise` respectively, saved to disk.
2. Load the same initial actor/base-critic/target-network/optimizer checkpoint in both Run A (base only) and Run B (base+geo, **geo fully active**).
3. **Run B must execute the full geometry-critic forward, backward, masking, optimizer-step, and logging path exactly as in production** — geometry outputs remain disconnected from the base actor/critic computation graph and update path, but the geometry path itself runs in full. This is what the test verifies: that running the geometry code path does not perturb the base-critic or actor computations.
4. Execute exactly 100 GPU base-critic optimizer updates using the pre-serialized minibatch sequence and target-noise tensors — no environment interaction, no new replay draws.
5. **Compare Run A against Run B within this GPU run.** Pass criterion:
   - Base/actor/target parameters and their Adam optimizer states: $\max_p|p_A-p_B|_\infty\le10^{-6}$. For Adam states, integer step counters must match exactly; floating-point first- and second-moment tensors must satisfy the same $10^{-6}$ tolerance.
   - Fixed-state actor outputs: $\max_s|\pi_A(s)-\pi_B(s)|_\infty\le10^{-6}$.
   - Minibatch IDs and target-noise tensors: identical (same pre-serialized data).
   - **RNG-state equality is required only for streams shared with the base path:** `rng_actor_init`, `rng_base_init`, `rng_replay`, `rng_td3_target_noise`, and any other official-TD3 stream consumed by both runs. Geometry-exclusive streams (`rng_geo_init`, `rng_geo_mask`, `rng_geo_subset`) are **not** compared between A and B — they legitimately differ because Run A does not consume them at all; their isolation from the shared streams is precisely what the test verifies.

*Practical GPU online (diagnostic, not a gate).* Arm 1 vs. Arm 2 return curves from Stage-4 are logged but never used as a pass/fail criterion. Renewed automatic-halt is triggered only by explicit leakage evidence (RNG cross-consumption in logs), not by return comparison.

Per-critic optimizer skip rule is also verified in Tier 2A.

**Tier 3 (pre-Stage 4):** Stage 3B output reviewed across all three arm families and all development seeds; $\lambda,\epsilon_\text{scale},c_I,c_R,c_I^\text{match},c_R^\text{match},\bar\eta,\text{actor LR}$, substrate all frozen.