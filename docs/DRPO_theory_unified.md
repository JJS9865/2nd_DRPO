# Directional Robust Policy Optimization (DRPO): Theory Note

## 1. Summary

Most pessimistic actor–critic methods address critic uncertainty primarily through value targets or scalar actor objectives. Although prior work has used action-gradient information for critic diversity (EDAC) or directed exploration (OAC), we are not aware of prior work that combines a calibrated anisotropic action-gradient error set with a robust actor-update certificate. DRPO fills this gap.

이 연구는 Q-ensemble의 action gradient covariance로 정의되는 **directional critic uncertainty** 아래에서 robust한 action-space policy improvement를 정식화한다. 이론의 결과는 세 단계로 연결된다.

**Statewise robust optimization:** Gate $\sqrt{T_R(s)} > \rho_\alpha(s)$가 열리면:
$$\delta_\text{DRPO}(s) = \frac{\eta}{\sqrt{T_R(s)}}\,R_\nu(s)^{-1}\mu_\nu(s)$$

**Statewise certification:** Gate가 열린 active state에서, calibration event 위에서:
$$\Delta F_{\nu,s} \geq \eta\!\left(\sqrt{T_R(s)}-\rho_\alpha(s)\right) - \tfrac{1}{2}L(s)\eta^2\kappa_R(s)$$

**Global performance lower bound** (fixed-noise location-family, U-Cal, state-dependent S-Smooth, and the required measurability and integrability conditions 아래 — §3.8 참조):
$$J(\pi_\text{new}) - J(\pi_\text{old}) \geq \frac{1}{1-\gamma}\,\mathbb{E}_{d^{\pi_\text{new}}}\!\left[B(s)\right]$$

This is a conditional lower bound, not an unconditional monotonic-improvement guarantee. Global strict improvement additionally requires either

$$
\mathbb E_{d^{\pi_{\mathrm{new}}}}[B]>0
$$

in Path A, or the positive old-occupancy margin and small-step condition stated in Proposition 1 for Path B.

Matched geometry determines the normalized update direction $R_\nu^{-1}\mu_\nu/\sqrt{T_R}$; strict gate passage causes the optimizer to saturate the preset $R_\nu$-norm budget $\eta$. Robust radius $\rho_\alpha$ determines gate passage and the robust worst-case linear-gain margin ($V^* = \eta(\sqrt{T_R}-\rho_\alpha)_+$). In the bounded-action specialization, final execution additionally requires action feasibility. The primary Path-A global bound connects these three steps without TV coupling. Path B instead replaces the new-policy occupancy by an old-policy quantity through TV coupling and consequently incurs an additional $O(\eta^2)$ penalty.

---

## 2. Background

### 2.1 Related Work

| 논문 | 핵심 아이디어 | 본 연구와의 관계 |
|------|--------------|----------------|
| CDQ / TD3 (Fujimoto et al., ICML 2018) | N=2 ensemble min으로 Q overestimation 억제 | Value target 보정 (zeroth-order) |
| TD3+BC (Fujimoto & Gu, NeurIPS 2021) | TD3에 BC regularization 추가 | Offline base 알고리즘 |
| SAC-N / EDAC (An et al., NeurIPS 2021) | N개 ensemble min을 actor objective로. EDAC는 critic들의 action-gradient diversity regularizer를 사용 | Existing use: critic diversity regularization. DRPO: actor-side anisotropic robust metric and certification gate |
| SSAR (Luo et al., ICML 2025) | State마다 다른 BC weight를 학습 | 신호가 policy-data 거리 (zeroth-order). DRPO는 first-order gradient uncertainty로 anisotropic direction 선택 |
| FamO2O (NeurIPS 2023) | State-adaptive improvement–constraint balance | Q-value 기반 신호 (zeroth-order). DRPO는 gradient uncertainty 기반 |
| OAC (Ciosek et al., NeurIPS 2019) | Value confidence-bound-based directed optimistic exploration | OAC constructs zeroth-order value uncertainty (bootstrapped $Q$ mean/std) and uses the action gradient of the optimistic bound to direct exploration. DRPO instead models uncertainty directly in the ensemble action-gradient vectors and uses their covariance as the update geometry |
| TRPO (Schulman et al., ICML 2015) | Policy 공간 KL trust region + PDL | Theorem 3도 PDL 사용하나, TV/KL surrogate penalty 없이 location-family bridge로 직접 유도. Uncertainty가 penalty가 아닌 개선 방향에만 관여 |
| SPIBB (Laroche et al., ICML 2019) | Count 기반으로 불충분하게 방문된 state-action에서 baseline policy로 복귀하는 safe improvement | Structural parallel: DRPO's improve-or-abstain is a first-order directional analogue of SPIBB's zeroth-order count-based abstention. SPIBB uses visit counts; DRPO uses gradient-disagreement geometry |
| PBRL (Bai et al., ICLR 2022) | Bootstrapped Q-value disagreement를 scalar penalty로 사용해 value function을 pessimistically 보정 | Same ensemble-uncertainty principle at different differential orders: PBRL은 $Q_j$ 값의 zeroth-order disagreement를 scalar penalty로, DRPO는 $\nabla_a Q_j$의 first-order covariance를 update geometry로 사용 |

### 2.2 Motivation

| 구분 | 측정 대상 | 기존 활용 | 본 연구 |
|------|-----------|-----------|---------|
| Zeroth-order uncertainty | $\text{Var}(Q_j(s,a))$ | Value target 보정 ($\min_j Q_j$, LCB). OAC: zeroth-order value std로 optimistic bound $Q_\text{UB}$를 구성한 뒤 그 action gradient로 exploration을 유도 (측정량은 zeroth-order, 적용은 first-order) | 동일하게 사용 |
| **First-order uncertainty** | $\text{Cov}(\nabla_a Q_j(s,a))$ | EDAC: critic diversity regularization. Neither EDAC nor OAC constructs a calibrated action-gradient error ellipsoid for robust actor updates. | **Actor-side anisotropic robust metric + certification gate** |

---

## 3. Theoretical Framework

### Roadmap

아래 diagram은 §3의 정의들이 어떤 결과로 이어지는지 보여준다.

```
Matched robust problem ──────────────────────────────► Theorem 1 (closed-form shift + gate)
        │                                                       │
        │  + P-Cal                                              │
        │                                                       ▼
        │                                              Corollary 1 (certified linear gain)
        │                                                       │
        │  + S-Smooth                                           │
        │                                                       ▼
        │                                              Theorem 2 (statewise nonlinear gain)
        │                                                  │         │
        │  + U-Cal                                         │         └──► Corollary 3 (+ R-Spec; auxiliary)
        │  + Location-family bridge                        ▼
        │                                              Theorem 3 (global performance bound)
        │                                                  │         │
        │                                                  ├──► Corollary 4 (optional uniform strengthening)
        │                                                  └──► Proposition 1 (+ G-Gauss, R-Spec)
        │                                                             │
        │                                                             └╌╌► M-Cal corollary
        │                                                                  (expectation-level, marginal calibration)
```

### Notation Layers

이 이론은 네 층의 객체를 구분한다.

| 층 | 표기 | 의미 |
|---|---|---|
| Oracle | $G^*, g_\nu^*$ | true $Q^{\pi_\text{old}}$ 기반; 계산 불가 |
| Oracle-relative error | $e_\nu := g_\nu^*-\mu_\nu$ | oracle translation gradient와 ensemble center 사이의 오차; 계산 불가 |
| Ideal theory | $g_{j,\nu}, \mu_\nu, \hat\Sigma_\nu, R_\nu, \rho_\alpha$ | ideal critic functionals, normalized risk geometry, and calibrated confidence radius |
| Practical | $\tilde g_j, \tilde\mu, \tilde\Sigma, \tilde R, \tilde\rho_{\mathrm{gate}}$ | deployed functional approximation, finite implementation quantities, and practical gate threshold; $\tilde\rho_{\mathrm{gate}}$ is denoted by $\tilde\rho_\alpha$ only when oracle-relative calibration has been established |


---

### 3.1 Definitions

#### 3.1.1 Oracle Translation Functional

이 이론 전체는 현재 policy $\pi_{\mathrm{old}}$에서의 one-step improvement를 다룬다.

For action-state pairs on the relevant translation domain, write

$$
G^*(s,a)
:=
\nabla_a Q^{\pi_{\mathrm{old}}}(s,a).
$$

The regularity assumptions below ensure that this derivative exists for the actions required by the oracle translation functional.

For each state $s$, fix a reference action distribution

$$
\nu_s\in\mathcal P(\mathcal A).
$$

**Admissible translation domain.**
Define

$$
\mathcal D_{\nu,s}^{Q}
:=
\left\{
\delta\in\mathbb R^{d_a}
:
Q^{\pi_{\mathrm{old}}}(s,a+\delta)
\text{ is defined for }\nu_s\text{-almost every }a,
\;
\mathbb E_{a\sim\nu_s}
\left[
\left|
Q^{\pi_{\mathrm{old}}}(s,a+\delta)
\right|
\right]
<\infty
\right\}.
$$

This domain may be defined using either the original action-value function on feasible translated actions or a specified extension of $Q^{\pi_{\mathrm{old}}}(s,\cdot)$ beyond $\mathcal A$.

Define

$$
F_{\nu,s}:
\mathcal D_{\nu,s}^{Q}
\to
\mathbb R
$$

by

$$
F_{\nu,s}(\delta)
:=
\mathbb E_{a\sim\nu_s}
\left[
Q^{\pi_{\mathrm{old}}}(s,a+\delta)
\right].
$$

**Local translation regularity.**
Assume that

$$
0\in
\operatorname{int}
\mathcal D_{\nu,s}^{Q},
$$

and that there exists an open neighborhood

$$
U_s
\subseteq
\mathcal D_{\nu,s}^{Q}
$$

of $0$ on which $\delta\mapsto Q^{\pi_{\mathrm{old}}}(s,a+\delta)$ is differentiable for $\nu_s$-almost every $a$.

We additionally assume conditions sufficient to interchange differentiation and expectation. In particular, the resulting action gradient is assumed to be $\nu_s$-integrable at $\delta=0$.

The oracle translation gradient is

$$
g_\nu^*(s)
:=
\nabla_\delta
F_{\nu,s}(\delta)
\big|_{\delta=0}
=
\mathbb E_{a\sim\nu_s}
\left[
G^*(s,a)
\right].
$$

The point $\delta=0$ corresponds to the unshifted reference actions. Therefore, $g_\nu^*(s)$ measures their local value sensitivity before the policy shift is applied.

$\nu_s$의 대표적인 두 가지 선택:

| Reference distribution | $g^*_\nu(s)$ |
|---|---|
| $\nu_s = \delta_{a_0(s)}$ (Dirac; $a_0 = \pi_\text{old}(s)$ or $m_\text{old}(s)$) | $G^*(s, a_0(s))$ (point evaluation) |
| $\nu_s = \pi_\text{old}(\cdot\mid s)$ | $\mathbb{E}_{a\sim\pi_\text{old}}[G^*(s,a)]$ |

*$g^*_\nu(s)$는 true $Q^{\pi_\text{old}}$의 gradient를 사용하므로 계산 불가능하다. Critic gradient $g_{j,\nu}$로의 근사와 그 영향은 §4.2에서 다룬다.*

---

#### 3.1.2 Critic Ensemble Estimate

$N$개의 critic ensemble $\{Q_j\}_{j=1}^N$ ($N \geq 2$)에 대해:

Assume that, for every critic $j$ and every state under consideration,

$$
\mathbb E_{a\sim\nu_s}
\left[
\left\|
\nabla_a Q_j(s,a)
\right\|_2
\right]
<\infty.
$$

Thus, each critic functional $g_{j,\nu}(s)$ exists as a finite vector.

$$g_{j,\nu}(s) := \mathbb{E}_{a\sim\nu_s}\!\left[\nabla_a Q_j(s,a)\right], \qquad \mu_\nu(s) := \frac{1}{N}\sum_{j=1}^N g_{j,\nu}(s)$$

$$\hat\Sigma_\nu(s) := \frac{1}{N-1}\sum_{j=1}^N \bigl(g_{j,\nu}(s)-\mu_\nu(s)\bigr)\bigl(g_{j,\nu}(s)-\mu_\nu(s)\bigr)^\top$$

$\hat\Sigma_\nu(s)$의 큰 eigenvalue 방향은 critic ensemble이 가장 크게 불일치하는 action 방향이다. $g^*_\nu$, $\mu_\nu$, $\hat\Sigma_\nu$는 모두 동일한 $\nu_s$를 사용해야 한다. Otherwise, differences among $g_{j,\nu}(s)$ would confound disagreement across critics with variation induced by evaluating the critics under different reference-action distributions.

**Shared-bias limitation.** Consider the decomposition

$$
g_{j,\nu}(s)
=
g_\nu^*(s)+b_\nu(s)+\varepsilon_{j,\nu}(s),
$$

where $b_\nu(s)$ is an error component shared by all critics and $\varepsilon_{j,\nu}(s)$ is critic-specific. Then

$$
\mu_\nu(s)
=
g_\nu^*(s)+b_\nu(s)+\bar\varepsilon_\nu(s),
\qquad
\mu_\nu(s)-g_\nu^*(s)
=
b_\nu(s)+\bar\varepsilon_\nu(s),
$$

where

$$
\bar\varepsilon_\nu(s)
=
\frac1N\sum_{j=1}^N\varepsilon_{j,\nu}(s).
$$

However,

$$
g_{j,\nu}(s)-\mu_\nu(s)
=
\varepsilon_{j,\nu}(s)-\bar\varepsilon_\nu(s),
$$

and therefore

$$
\hat\Sigma_\nu(s)
=
\frac1{N-1}
\sum_{j=1}^N
\bigl(\varepsilon_{j,\nu}(s)-\bar\varepsilon_\nu(s)\bigr)
\bigl(\varepsilon_{j,\nu}(s)-\bar\varepsilon_\nu(s)\bigr)^\top.
$$

Thus, both the oracle gradient $g_\nu^*(s)$ and the shared bias $b_\nu(s)$ cancel from the empirical covariance. Consequently, low ensemble disagreement does not imply that $\mu_\nu(s)$ is close to $g_\nu^*(s)$, and $\hat\Sigma_\nu(s)$ is only an empirical proxy for uncertainty about the oracle gradient.

**Remark — Shape mismatch and its failure modes.** Disagreement geometry need not match oracle-error geometry for the calibration event $\mathcal{E}_\alpha(s)$ to hold, because a larger radius $\rho_\alpha(s)$ can compensate for shape mismatch while preserving coverage. Shape mismatch therefore affects the usefulness of the certificate rather than its formal validity. To see where the pressure concentrates, write $R_\nu u_i = \lambda_i u_i$ and decompose the oracle-relative error as $e_\nu = \sum_i e_i u_i$; then

$$e_\nu^\top R_\nu^{-1} e_\nu = \sum_i \frac{e_i^2}{\lambda_i}.$$

The calibration score is algebraically dominated by error components along **small-eigenvalue directions of $R_\nu$**. Error along large-eigenvalue directions is down-weighted by $R_\nu^{-1}$ and contributes comparatively less.

When the construction $\mathcal C$ preserves the eigenspaces and spectral ordering of the empirical gradient covariance—as in the trace-normalized covariance and common isotropic-shrinkage constructions—the small-eigenvalue directions of $R_\nu$ correspond to directions of low ensemble disagreement. Under that additional structural relation, shared bias in directions where the ensemble appears most confident is especially damaging. For a general construction $\mathcal C$, however, the eigenstructure must be interpreted as that of the deployed risk geometry $R_\nu$, not automatically as that of $\hat\Sigma_\nu$.

1. *State-dependent direct calibration.* Persistent error along small-eigenvalue directions of the deployed risk geometry inflates $e_\nu^\top R_\nu^{-1}e_\nu$ at the affected states, requiring a locally larger radius. This can suppress activation at those states — whether the gate actually closes depends also on the signal energy $\sqrt{T_R(s)}$ — but does not propagate to unaffected states.

2. *Pooled/factorized calibration, non-negligible affected mass.* Under a globally shared multiplier (e.g., $\rho_\alpha(s)=c_\alpha\cdot s_\text{disp}(s)$), if the affected states carry enough probability mass to influence the $(1-\alpha)$ calibration quantile, $c_\alpha$ inflates globally and activation is suppressed across all states — global conservatism. The certificate can become vacuous not through incorrect updates but through systematic abstention.

3. *Pooled/factorized calibration, rare affected mass.* If the affected states are rare enough that their mass fits within the allowed failure tail $\alpha$, their standardized residuals exceed the fitted threshold yet fail to move the global quantile. These states are then silently undercovered — subgroup undercoverage — while the global radius remains small.

In settings where $b_\nu(s)$ is expected to be non-negligible — for instance, when all critics are trained on the same fixed dataset with the same Bellman targets — the distinction among these regimes has direct experimental implications: reporting normalized radius, per-eigenvalue residual energy, and active/execution rates alongside coverage provides diagnostic evidence about which failure mode, if any, is operative. Direct state-conditional or group-conditional calibration avoids the pooling tradeoff of regimes 2–3 at the cost of more calibration data.

---

#### 3.1.3 Valid Normalized Risk Geometry
**Candidate risk shape.**
For fixed calibration-side information $\mathcal I_{\mathrm{cal}}$, regard

$$
\mathcal C(\,\cdot\,;\mathcal I_{\mathrm{cal}}):
\mathbb S_+^{d_a}
\rightharpoonup
\mathbb S^{d_a}
$$

as a partial map.

Whenever it is defined, set

$$
R_\nu^{\mathrm{cand}}(s)
:=
\mathcal C\!\left(
\hat\Sigma_\nu(s);
\mathcal I_{\mathrm{cal}}
\right).
$$

Whenever the candidate construction is undefined, the validity indicator is set to zero without evaluating the remaining validity rule.

**Validity.** Define

$$
v(s)
:=
\begin{cases}
\mathcal V\!\left(
\{g_{j,\nu}(s)\}_{j=1}^N,\,
\hat\Sigma_\nu(s),\,
R_\nu^{\mathrm{cand}}(s)
\right),
&
R_\nu^{\mathrm{cand}}(s)
\text{ is defined},
\\[8pt]
0,
&
\text{otherwise}.
\end{cases}
$$

Then

$$
\mathcal S_{\mathrm{cert}}
:=
\{s:v(s)=1\}.
$$

The validity rule may include pre-construction diagnostics, such as the empirical scale, effective rank, leverage, or collapse ratio, and post-construction admissibility checks, such as finite entries, positive definiteness, Cholesky success, trace normalization, and numerical conditioning of $R_\nu^{\mathrm{cand}}(s)$.

Ensemble size $N$ relative to action dimension $d_a$ is a global design condition and is distinguished from these statewise validity checks.

**Risk shape matrix.** Only on valid states, define

$$
R_\nu(s)
:=
R_\nu^{\mathrm{cand}}(s),
\qquad
R_\nu(s)\succ0,
\qquad
\frac1{d_a}\operatorname{tr}R_\nu(s)=1.
$$

For $v(s)=0$, $R_\nu(s)$, $T_R(s)$, and $\rho_\alpha(s)$ are not required to be defined, and Definition 1 sets

$$
\delta_{\mathrm{DRPO}}(s)=0.
$$

The matrix $R_\nu(s)$ determines the relative directional geometry: large-eigenvalue directions are penalized more strongly in the displacement metric and have larger extent in the gradient-error ellipsoid.

Depending on the choice of $\mathcal C$, $R_\nu(s)$ may coincide with the trace-normalized empirical covariance,

$$
R_\nu(s)
=
\frac{\hat\Sigma_\nu(s)}
{\operatorname{tr}(\hat\Sigma_\nu(s))/d_a},
$$

when this matrix is admissible, or it may additionally incorporate shrinkage, spectral regularization, or calibration. No equality with the trace-normalized covariance is assumed in the general theory.

**Scale convention.** For any $c>0$, the uncertainty ellipsoid is unchanged under

$$
(R_\nu,\rho_\alpha)
\longmapsto
\left(
cR_\nu,\,
\frac{\rho_\alpha}{\sqrt c}
\right),
$$

because

$$
\mathcal U_{cR}
\left(
\frac{\rho_\alpha}{\sqrt c}
\right)
=
\mathcal U_R(\rho_\alpha).
$$

The matched displacement set is also unchanged if

$$
\eta
\longmapsto
\sqrt c\,\eta,
$$

since

$$
\mathcal D_{cR}(\sqrt c\,\eta)
=
\mathcal D_R(\eta).
$$

Thus, the transformation

$$
(R_\nu,\rho_\alpha,\eta)
\longmapsto
\left(
cR_\nu,\,
\frac{\rho_\alpha}{\sqrt c},\,
\sqrt c\,\eta
\right)
$$

leaves the matched robust problem unchanged. The trace normalization fixes this joint scale convention.

**Gradient error and calibrated confidence radius:**
On valid states $s \in \mathcal{S}_{\text{cert}}$, define
$$e_\nu(s) := g^*_\nu(s) - \mu_\nu(s), \quad \rho_\alpha(s) > 0$$

$\rho_\alpha(s)$는 state-dependent calibrated confidence radius. 이론에서는 calibrated된 값이 주어진 것으로 두며, 구체적 추정 방법은 algorithm specification and calibration protocol로 deferred한다.

---

#### 3.1.4 Matched Robust Action-Shift Problem

**Sets** (valid state $s \in \mathcal{S}_\text{cert}$에서 정의):

- **Gradient uncertainty set:** $\mu_\nu(s)$를 중심으로 하는 plausible oracle translation gradients의 candidate ellipsoid.
$$\mathcal{U}_R(s) := \bigl\{g : (g-\mu_\nu(s))^\top R_\nu(s)^{-1}(g-\mu_\nu(s)) \leq \rho_\alpha(s)^2\bigr\}$$
$g^*_\nu(s) \in \mathcal{U}_R(s)$이 높은 확률로 성립함은 P-Cal (§3.3)이 보장한다.

- **Action displacement set:** $R_\nu$-norm trust region.
$$\mathcal{D}_R(s) := \bigl\{\delta : \delta^\top R_\nu(s)\,\delta \leq \eta^2\bigr\} \qquad (\eta > 0)$$

두 집합 모두 같은 $R_\nu$를 사용하는 **matched geometry**가 핵심이다.

**Signal energy** (valid state에서):

$$T_R(s) := \mu_\nu(s)^\top R_\nu(s)^{-1}\mu_\nu(s) = \max_{\delta \neq 0} \frac{(\mu_\nu^\top \delta)^2}{\delta^\top R_\nu \delta}$$

**Positive reward-scale equivariance of the gate and policy shift.** $T_R$은 reward scale에 불변이 아니다. Positive reward rescaling ($r \mapsto kr$, $k > 0$) 아래에서, true value function은 $Q^{\pi_\text{old}} \mapsto kQ^{\pi_\text{old}}$로 스케일된다. 이 경우 learned critics도 $Q_j \mapsto kQ_j$로 스케일된다고 가정하거나, 더 일반적으로 critic estimation procedure가 reward-scale equivariant하다고 가정하면:

$$\mu_\nu \mapsto k\mu_\nu, \qquad \hat\Sigma_\nu \mapsto k^2\hat\Sigma_\nu, \qquad T_R \mapsto k^2 T_R$$

이 된다 (action-space budget $\eta$는 고정). 

Let $\mathcal I_{\mathrm{cal}}^{(k)}$ denote the output of the same calibration pipeline after rewards, values, critic gradients, and any reward-dependent residual or scale statistics have been rescaled consistently by $k$. If the calibration information is itself scale-free, then $\mathcal I_{\mathrm{cal}}^{(k)}=\mathcal I_{\mathrm{cal}}$.

Conditional on a state retaining the same validity status, the gate and active-branch shift are invariant provided that

$$
\mathcal C\!\left(
k^2\hat\Sigma;\,
\mathcal I_{\mathrm{cal}}^{(k)}
\right)
=
\mathcal C\!\left(
\hat\Sigma;\,
\mathcal I_{\mathrm{cal}}
\right),
\qquad
\rho_\alpha^{(k)}(s)
=
k\rho_\alpha(s).
$$

For the full piecewise DRPO operator, including invalid-state abstention, the validity rule must additionally satisfy

$$
v^{(k)}(s)=v(s).
$$

Under the critic-scaling premise, fixed action-space budget $\eta$, and these three design conditions, the dimensionless confidence ratio

$$
\Gamma_R(s)
=
\frac{\sqrt{T_R(s)}}{\rho_\alpha(s)},
$$

the validity decision, the gate, and the full piecewise shift $\delta_{\mathrm{DRPO}}(s)$ are invariant.

이들과 달리, the robust optimal value $V^* = \eta(\sqrt{T_R}-\rho_\alpha)_+$ and the gain bounds $B(s)$ scale equivariantly by $k$ (consistent with $L(s) \mapsto kL(s)$). Negative rescaling ($k < 0$)은 reward 순서를 뒤집으므로 제외한다. 이는 trace normalization의 자동적 결과가 아니라 $\mathcal{C}$와 calibration procedure에 대한 별도의 설계 조건이다 (see Deferred Item 3).

**Gate의 기하적 해석:**

$$0 \in \mathcal{U}_R(s) \iff \sqrt{T_R(s)} \leq \rho_\alpha(s)$$

따라서 gate $\sqrt{T_R(s)} > \rho_\alpha(s)$는 "$0 \notin \mathcal{U}_R(s)$", 즉 "plausible oracle-gradient set이 zero gradient를 포함하지 않을 때"와 동치다. If $0\in\mathcal U_R(s)$, then for every displacement $\delta$,

$$
\min_{g\in\mathcal U_R(s)}
g^\top\delta
\le
0,
$$

because $g=0$ is feasible. Therefore, no displacement can be certified to have strictly positive worst-case linear gain.

**Robust problem:**

$$V_R(s) := \max_{\delta \in \mathcal{D}_R(s)} \; \min_{g \in \mathcal{U}_R(s)} g^\top \delta$$

이 문제는 "가장 나쁜 plausible oracle gradient 아래에서도 이익이 되는 최적 이동"을 찾는다. 해는 Theorem 1에서 구하고, DRPO operator는 Definition 1에서 명명한다.

---

#### State Sets Summary

| 집합 | 조건 | 역할 |
|---|---|---|
| $\mathcal{S}_\text{cert}$ | $v(s)=1$ | directional geometry가 admissible |
| $\mathcal{S}_\text{act}$ | $s \in \mathcal{S}_\text{cert}$, gate pass | nonzero DRPO shift 후보 |
| $\mathcal{S}_\text{exec}$ (§3.9) | $s \in \mathcal{S}_\text{act}$, feasible action shift | 실제 shift 실행 |
| $\mathcal{S}_\text{rel}$ | calibration 대상 | uniform coverage가 요구되는 집합 |

$\mathcal{S}_\text{exec} \subseteq \mathcal{S}_\text{act} \subseteq \mathcal{S}_\text{cert}$. $\mathcal{S}_\text{rel}$은 별도 종류의 집합이며 이 chain에 속하지 않는다.

---

### 3.2 Theorem 1: Matched-Geometry Robust Action-Shift Operator

**Setting.** 고정된 valid state $s \in \mathcal{S}_\text{cert}$. Local shorthand:
$$R := R_\nu(s),\quad \mu := \mu_\nu(s),\quad \rho := \rho_\alpha(s),\quad T_R := \mu^\top R^{-1}\mu$$

$\mathcal{U}_R$, $\mathcal{D}_R$, $V_R$는 §3.1.4의 정의를 따른다.

**Assumptions.** $R \succ 0$, $\eta > 0$, $\rho > 0$. Calibration assumption 불필요 — pure robust-optimization result.

**Statement.** $V^* := V_R(s) = \max_{\delta \in \mathcal{D}_R} \min_{g \in \mathcal{U}_R} g^\top \delta$에 대해:

$$\boxed{V^* = \eta\left(\sqrt{T_R} - \rho\right)_+}$$

최적해 집합:

| 경우 | 조건 | $\operatorname{argmax}$ |
|---|---|---|
| Gate 미통과 | $\sqrt{T_R} < \rho$ | $\{0\}$ (유일) |
| Gate 경계 | $\sqrt{T_R} = \rho$ | $\bigl\{t \cdot R^{-1}\mu/\sqrt{T_R} : 0 \leq t \leq \eta\bigr\}$ (비유일) |
| Gate 통과 | $\sqrt{T_R} > \rho$ | $\bigl\{\eta \cdot R^{-1}\mu/\sqrt{T_R}\bigr\}$ (유일) |

**Interpretation.** Conditional on gate passage ($\sqrt{T_R} > \rho$, equivalently $0 \notin \mathcal{U}_R$), the update follows the unit $R$-norm direction $R^{-1}\mu/\sqrt{T_R}$ and saturates the $R$-norm displacement budget at magnitude $\eta$. The robust radius $\rho$ determines both gate passage and the robust worst-case linear-gain margin $V^* = \eta(\sqrt{T_R} - \rho) > 0$.



**Proof.**

*Step 1 — Inner min.* $g = \mu + v$, $\|v\|_{R^{-1}} \leq \rho$. Cauchy–Schwarz: $v^\top\delta \geq -\rho\|\delta\|_R$. $\delta \neq 0$이면 등호는 $v^* = -\rho R\delta/\sqrt{\delta^\top R\delta}$에서 달성; $\delta=0$이면 $v^\top\delta=0$. 따라서:
$$\min_{g \in \mathcal{U}_R} g^\top\delta = \mu^\top\delta - \rho\sqrt{\delta^\top R\,\delta}$$

*Step 2 — Whitening.* $x = R^{1/2}\delta$, $m = R^{-1/2}\mu$. $\|x\|_2 \leq \eta$, $\|m\|_2 = \sqrt{T_R}$이고:
$$\max_{\|x\|_2 \leq \eta}\left[m^\top x - \rho\|x\|_2\right]$$

*Step 3 — 1변수 최적화.* $u = \|x\|_2$ 고정 시 $m^\top x \leq \sqrt{T_R}\cdot u$, 등호는 $x = u\cdot m/\|m\|_2$에서 ($m = 0$이면 $V^*=0$). $f(u) = (\sqrt{T_R}-\rho)u$의 부호에 따라:
- $\sqrt{T_R} < \rho$: $u^* = 0$, $V^* = 0$.
- $\sqrt{T_R} = \rho$: 모든 $u \in [0,\eta]$ 최적, $V^* = 0$.
- $\sqrt{T_R} > \rho$: $u^* = \eta$, $V^* = \eta(\sqrt{T_R}-\rho) > 0$.

*Step 4 — 역변환.* $\delta = R^{-1/2}x$. In the strict gate-passing case, the unique optimizer saturates the budget: ${\delta^*}^\top R\delta^* = \eta^2$. $\square$

---

#### Definition 1 — DRPO Operator and Active Set

$$\mathcal{S}_\text{act} := \bigl\{s \in \mathcal{S}_\text{cert} : \sqrt{T_R(s)} > \rho_\alpha(s)\bigr\}$$

$$\delta_\text{DRPO}(s) := \begin{cases} \dfrac{\eta}{\sqrt{T_R(s)}}\,R_\nu(s)^{-1}\mu_\nu(s) & s \in \mathcal{S}_\text{act} \\[8pt] 0 & \text{otherwise (invalid or gate-fail)} \end{cases}$$

Tie-breaking: $\sqrt{T_R} = \rho_\alpha$ (boundary)에서 DRPO는 보수적 convention으로 $\delta_\text{DRPO} = 0$을 선택한다.

| 성분 | 역할 |
|---|---|
| $R_\nu^{-1}\mu_\nu / \sqrt{T_R}$ | Unit $R_\nu$-norm update direction |
| $\eta$ | $R_\nu$-norm step magnitude |
| $\eta / \sqrt{T_R}$ | Normalization coefficient multiplying $R_\nu^{-1}\mu_\nu$ |
| $\sqrt{T_R} > \rho_\alpha$ | Gate: $0 \notin \mathcal{U}_R$ iff this holds |

---

### 3.3 Corollary 1: Certified Linear Gain

Theorem 1은 $g^*_\nu \in \mathcal{U}_R$이면 $V^*$가 oracle gain의 하한임을 보인다. 아래 assumption은 이 포함 관계가 높은 확률로 성립함을 보장한다.

**Assumption P-Cal (Pointwise Directional Calibration).** 
For a fixed state $s$, define the calibration score

$$
Z_\alpha(s)\in\mathbb R\cup\{-\infty\}
$$

by

$$Z_\alpha(s) := \begin{cases} -\infty & v(s)=0 \\ e_\nu(s)^\top R_\nu(s)^{-1}e_\nu(s) - \rho_\alpha(s)^2 & v(s)=1 \end{cases}$$

$$\mathcal{E}_\alpha(s) := \{Z_\alpha(s) \leq 0\}, \qquad \Pr\!\left(\mathcal{E}_\alpha(s) \mid s, \nu_s, \pi_\text{old}\right) \geq 1-\alpha$$

The probability is taken over critic estimation, validity selection, and calibration randomness (e.g., initialization, bootstrap mask, replay sampling, minibatch order), conditional on $s$, $\nu_s$, and $\pi_\text{old}$.

$v(s)=0$이면 $Z_\alpha(s) = -\infty \leq 0$이므로 $\mathcal{E}_\alpha(s)$는 trivially satisfied된다. $v(s)=1$일 때만 ellipsoid condition이 실질적으로 요구된다. Invalid state에서 $R_\nu$, $\rho_\alpha$가 정의되지 않는다는 점과 충돌 없이 $\mathcal{E}_\alpha(s)$를 well-defined event로 쓸 수 있다.

이 정의는 coverage target을 validity selection에 대해 인식하는 방식으로 명시한다. 다만 selection 문제를 자동으로 해결하지는 않는다 — 실제 calibration procedure가 validity rule을 포함한 결합 event $\mathcal{E}_\alpha(s)$의 coverage를 보장해야 한다.

동치인 support-function 표현 (valid state에서): $|e_\nu(s)^\top\delta| \leq \rho_\alpha(s)\sqrt{\delta^\top R_\nu(s)\,\delta}$ $\forall\,\delta$.

P-Cal은 genuine calibration assumption으로, ensemble diversity의 귀결이 아니다 ($\hat\Sigma_\nu$는 shared bias $b_\nu$에 불변이므로).

**Active event.** 
$\mathsf{Act}(s) := \{s \in \mathcal{S}_\text{act}\}$. The event $\mathsf{Act}(s)$ implies both $v(s)=1$ and strict gate passage. 따라서 $T_R(s)$, $\rho_\alpha(s)$, $\delta_\text{DRPO}(s)$가 모두 정의된 domain 위에서만 결론을 주장한다.

**Piecewise linear bound** (확률 statement에서 undefined-expression을 피하기 위해 정의):

$$b_\text{lin}(s) := \begin{cases} \eta\!\left(\sqrt{T_R(s)} - \rho_\alpha(s)\right) & s \in \mathcal{S}_\text{act} \\ 0 & s \notin \mathcal{S}_\text{act} \end{cases}$$

**Statement.** On the event $\mathcal{E}_\alpha(s)$:

$$\mathsf{Act}(s) \;\implies\; g^{*\top}_\nu(s)\,\delta_\text{DRPO}(s) \geq \eta\!\left(\sqrt{T_R(s)} - \rho_\alpha(s)\right) > 0$$

Equivalently, with probability at least $1-\alpha$ (no undefined quantities appear since inactive/invalid states have $b_\text{lin}=0$ and $g^{*\top}_\nu\delta_\text{DRPO}=0$):

$$\Pr\!\left[g^{*\top}_\nu(s)\,\delta_\text{DRPO}(s) \geq b_\text{lin}(s)\right] \geq 1 - \alpha$$

**Technical caveat — post-selection.** Gate는 critic estimation의 같은 randomness로 결정된다. "Gate 통과에 조건부로 확률 $\geq 1-\alpha$"는 성립하지 않는다 — 이 결과는 high-probability implication이다.

**Proof.** On $\mathcal{E}_\alpha(s) \cap \mathsf{Act}(s)$: $\mathsf{Act}(s)$가 $v(s)=1$을 함의하므로, $\mathcal{E}_\alpha(s)$에 의해 $g^*_\nu(s) \in \mathcal{U}_R(s)$가 성립한다. Theorem 1 Step 1을 $\delta = \delta_\text{DRPO}$에 적용:
$$g^{*\top}_\nu\,\delta_\text{DRPO} \geq \mu_\nu^\top\delta_\text{DRPO} - \rho_\alpha\sqrt{\delta_\text{DRPO}^\top R_\nu\,\delta_\text{DRPO}} = \eta\sqrt{T_R} - \rho_\alpha\eta$$
If $s \notin \mathcal{S}_\text{act}$: $\delta_\text{DRPO}(s)=0$, so $g^{*\top}_\nu\,\delta_\text{DRPO}=0=b_\text{lin}(s)$. $\square$

**Remark — Nontriviality.** P-Cal은 abstention과 함께 coverage를 통제한다. $v(s)=0$ $\forall s$이면 $\Pr(\mathcal{E}_\alpha(s))=1$이 자동으로 성립하므로, coverage 단독으로는 DRPO의 유효성을 보장하지 않는다. Calibration protocol은 coverage와 별도로 다음을 보고해야 한다: validity rate $\Pr(v(s)=1)$, active rate $\Pr(s \in \mathcal{S}_\text{act})$, execution rate $\Pr(s \in \mathcal{S}_\text{exec})$, 그리고 가능하면 valid-state selective coverage $\Pr(e_\nu^\top R_\nu^{-1} e_\nu \leq \rho_\alpha^2 \mid v(s)=1)$.

- All validity, activation, execution, and selective-coverage rates must be reported under a specified state distribution, such as the held-out calibration distribution, replay-buffer distribution, or $d^{\pi_{\text{old}}}$.

---

### 3.4 Theorem 2: Statewise Nonlinear Shift-Value Lower Bound

**Assumption S-Smooth (Segmentwise $L(s)$-smoothness).**
For every active state $s$, assume first that the full translation path is admissible:

$$
t\,\delta_{\mathrm{DRPO}}(s)
\in
\mathcal D_{\nu,s}^{Q}
\qquad
\forall t\in[0,1].
$$

Equivalently, $F_{\nu,s}$ is finite and well-defined along the entire path from $0$ to $\delta_{\mathrm{DRPO}}(s)$.

For every active state $s\in\mathcal S_{\mathrm{act}}$ and every $a_0\in\operatorname{supp}(\nu_s),$ assume that

$$
\left\|
\nabla_a Q^{\pi_{\mathrm{old}}}(s,a')
-
\nabla_a Q^{\pi_{\mathrm{old}}}(s,a)
\right\|_2
\le
L(s)\|a'-a\|_2
$$

for all $a,a'$ on the segment

$$
\left\{
a_0+t\,\delta_{\mathrm{DRPO}}(s)
:
t\in[0,1]
\right\},
\qquad
L(s)>0.
$$

The preceding admissibility condition may be ensured either because the translated actions remain in $\mathcal A$, or because a specified smooth extension of $Q^{\pi_{\mathrm{old}}}(s,\cdot)$ is available on the relevant segments.

When $\nu_s$ is a non-degenerate Gaussian with full support on $\mathbb R^{d_a}$, requiring this condition for every $a_0\in\operatorname{supp}(\nu_s)$ can effectively amount to a global action-space smoothness assumption, unless a restricted-support approximation or a globally smooth extension is introduced.

**Auxiliary definition.** Valid state $s$에서 $T_R(s) > 0$이면:
$$\kappa_R(s) := \frac{\mu_\nu^\top R_\nu^{-2}\mu_\nu}{\mu_\nu^\top R_\nu^{-1}\mu_\nu}, \qquad \|\delta_\text{DRPO}(s)\|_2^2 = \eta^2\,\kappa_R(s)$$

$\kappa_R$는 Q-function curvature와 무관한 geometry conversion factor다.

**Setting.** $\Delta F_{\nu,s} := F_{\nu,s}(\delta_\text{DRPO}(s)) - F_{\nu,s}(0)$.

**Assumptions.** P-Cal (§3.3), S-Smooth.
Because $\delta_{\mathrm{DRPO}}(s)$ and $\mathcal S_{\mathrm{act}}$ depend on the critic and calibration randomness, S-Smooth is assumed to hold almost surely with respect to that randomness. Equivalently, for almost every realized DRPO operator, the stated admissibility and smoothness conditions hold on all realized active states.


**Piecewise local bound** (Corollary 1의 $b_\text{lin}$과 같은 구조):

$$B_\text{loc}(s) := \begin{cases} \eta\!\left(\sqrt{T_R(s)}-\rho_\alpha(s)\right) - \dfrac{L(s)\eta^2}{2}\,\kappa_R(s) & s \in \mathcal{S}_\text{act} \\ 0 & s \notin \mathcal{S}_\text{act} \end{cases}$$

**Statement.** $\mathsf{Act}(s) := \{s \in \mathcal{S}_\text{act}\}$. On the event $\mathcal{E}_\alpha(s)$:

$$\mathsf{Act}(s) \implies \Delta F_{\nu,s} \geq \eta\!\left(\sqrt{T_R(s)}-\rho_\alpha(s)\right) - \frac{L(s)\eta^2}{2}\,\kappa_R(s)$$

Equivalently, with probability at least $1-\alpha$:

$$\Pr\!\left[\Delta F_{\nu,s} \geq B_\text{loc}(s)\right] \geq 1-\alpha$$

(Inactive/invalid state에서는 $\Delta F_{\nu,s} = 0 = B_\text{loc}(s)$이므로 undefined-expression 없이 성립한다.)

**Interpretation.** $\eta(\sqrt{T_R}-\rho_\alpha)$는 certified first-order margin; $\frac{1}{2}L(s)\eta^2\kappa_R$는 nonlinear displacement cost.

**Practical implication.** Theorem 1 (gate)은 이동 여부를 결정하고, Corollary 2는 strict improvement를 위한 sufficient step-size range를 제공한다.

**Proof.**

*Step 1.* S-Smooth Taylor 하한 + $\nu_s$ 기대값: $F_{\nu,s}(\delta)-F_{\nu,s}(0) \geq g^*_\nu(s)^\top\delta - \frac{L(s)}{2}\|\delta\|_2^2$.

*Step 2.* $\mathsf{Act}(s)$에서 $s \in \mathcal{S}_\text{act}$이므로 $\delta_\text{DRPO} = \eta R_\nu^{-1}\mu_\nu/\sqrt{T_R}$ 대입.

*Step 3.* $\mathcal{E}_\alpha(s) \cap \mathsf{Act}(s)$에서 Corollary 1: $g^{*\top}_\nu\delta_\text{DRPO} \geq \eta(\sqrt{T_R}-\rho_\alpha)$.

*Step 4.* $\|\delta_\text{DRPO}\|_2^2 = \eta^2\kappa_R$. 결합하면 $\mathsf{Act}(s)$에서 $\Delta F_{\nu,s} \geq B_\text{loc}(s)$ 성립. $s \notin \mathcal{S}_\text{act}$에서는 $\delta_\text{DRPO}=0$이므로 $\Delta F_{\nu,s}=0=B_\text{loc}(s)$. $\square$

---

### 3.5 Corollary 2: Sufficient Condition for Strict Shift-Value Improvement

**Margin set:**

$$\mathcal{S}_\text{margin} := \left\{s \in \mathcal{S}_\text{cert} : T_R(s) > 0,\; \sqrt{T_R(s)}-\rho_\alpha(s)>\frac{L(s)\eta}{2}\,\kappa_R(s)\right\}$$

The explicit condition $T_R(s) > 0$ ensures that $\kappa_R(s) = (\mu_\nu^\top R_\nu^{-2}\mu_\nu)/(\mu_\nu^\top R_\nu^{-1}\mu_\nu)$ is well-defined (the denominator $T_R$ would otherwise be zero). $T_R$, $\rho_\alpha$, $\kappa_R$ are all well-defined on this set.

**Margin event** (fixed $s$에 대해): $\mathcal{M}(s) := \{s \in \mathcal{S}_\text{margin}\}$.

$\mathcal{S}_\text{margin} \subseteq \mathcal{S}_\text{act}$이므로 $\mathcal{M}(s) \subseteq \mathsf{Act}(s)$ (event inclusion).

**Statement.** On $\mathcal{E}_\alpha(s)$: $\mathcal{M}(s) \implies \Delta F_{\nu,s} > 0$. Equivalently, with probability at least $1-\alpha$:
$$\Pr\!\left[\mathcal{M}(s)^c \;\text{ or }\; \Delta F_{\nu,s} > 0\right] \geq 1-\alpha$$
Step-size 범위: $0 < \eta < 2(\sqrt{T_R}-\rho_\alpha)/(L(s)\kappa_R)$.

**Interpretation.** Gate $\sqrt{T_R}>\rho_\alpha$는 first-order sign certificate. Strict nonlinear improvement는 uncertainty margin이 displacement cost보다 커야 성립한다.

---

### 3.6 Corollary 3: Spectral Simplification (auxiliary)

**Assumption R-Spec (Spectral lower bound).** Active state 전체에서: $R_\nu(s) \succeq \bar\lambda_R\,I$, $\bar\lambda_R > 0$.

R-Spec는 Theorem 1·2에 불필요하며, 이 corollary와 Proposition 1에서 사용한다. R-Spec 아래에서 $\kappa_R(s) \leq 1/\bar\lambda_R$이 성립한다. 
$x:=R_\nu(s)^{-1/2}\mu_\nu(s)$로 두면:

$$
\kappa_R(s)
=
\frac{x^\top R_\nu(s)^{-1}x}{x^\top x}
\leq
\lambda_{\max}\!\left(R_\nu(s)^{-1}\right)
=
\frac{1}{\lambda_{\min}(R_\nu(s))}
\leq
\frac{1}{\bar\lambda_R}.
$$

따라서 Theorem 2의 curvature term은

$$
\frac{L(s)\eta^2}{2}\kappa_R(s)
\leq
\frac{L(s)\eta^2}{2\bar\lambda_R}
$$

로 상계된다.

---

**Piecewise bound** (Theorem 2의 $B_\text{loc}$에 R-Spec을 적용한 형태):

$$B_\text{loc}^\text{spec}(s) := \begin{cases} \eta(\sqrt{T_R(s)}-\rho_\alpha(s)) - \dfrac{L(s)\eta^2}{2\bar\lambda_R} & s \in \mathcal{S}_\text{act} \\ 0 & s \notin \mathcal{S}_\text{act} \end{cases}$$

**Statement.** Under the assumptions of Theorem 2 and R-Spec, on the event $\mathcal E_\alpha(s)$,

$$
\Delta F_{\nu,s}
\geq
B_\text{loc}^\text{spec}(s).
$$

Equivalently,

$$
\Pr\!\left[
\Delta F_{\nu,s}
\geq
B_\text{loc}^\text{spec}(s)
\right]
\geq
1-\alpha.
$$

Strict improvement step-size 범위: For $s \in \mathcal{S}_{\text{act}}$, a sufficient condition for strict improvement is

$$0 < \eta < \frac{2\bar\lambda_R(\sqrt{T_R (s)}-\rho_\alpha (s))}{L(s)}.$$

---

### 3.7 From Action Translation to Policy Advantage

#### Lemma — Exact Location-Family Bridge

**Scope note.** The bridge assumes the translated policy $\pi_\text{new}(\cdot|s) = p_\varepsilon(\cdot - m_\text{new}(s))$ remains a valid distribution on $\mathcal{A}$: $\mathrm{supp}(p_\varepsilon(\cdot - m_\text{new}(s))) \subseteq \mathcal{A}$. In particular, the unsquashed Gaussian example presupposes $\mathcal{A} = \mathbb{R}^{d_a}$ or another translation-compatible unbounded domain. For bounded $\mathcal{A}$ with a non-degenerate Gaussian $p_\varepsilon$, this condition fails; see §3.9 for the deterministic bounded-action specialization.

**Setting.** 다음을 가정한다:
$$\pi_\text{old}(\cdot|s) = p_\varepsilon(\cdot - m_\text{old}(s)), \qquad m_\text{new}(s) = m_\text{old}(s) + \delta(s), \qquad \pi_\text{new}(\cdot|s) = p_\varepsilon(\cdot - m_\text{new}(s))$$

Assume additionally that the realized translation satisfies

$$
\delta(s)
\in
\mathcal D_{\pi_{\mathrm{old}},s}^{Q},
$$

so that both $F_{\pi_{\mathrm{old}},s}(\delta(s))$ and $F_{\pi_{\mathrm{old}},s}(0)$ are finite and well-defined.

Theorem 3에서 $\nu_s = \pi_\text{old}(\cdot|s)$를 고정하므로, 이 lemma의 $F_{\nu,s}$는 다음을 가리킨다:
$$F_{\pi_\text{old},s}(\delta) := \mathbb{E}_{a\sim\pi_\text{old}(\cdot|s)}\!\left[Q^{\pi_\text{old}}(s,a+\delta)\right]$$

**Statement.** $a_\text{new} \overset{d}{=} a_\text{old} + \delta(s)$이므로:
$$\mathbb{E}_{a\sim\pi_\text{new}}\!\left[A^{\pi_\text{old}}(s,a)\right] = F_{\pi_\text{old},s}(\delta(s)) - F_{\pi_\text{old},s}(0) =: \Delta F_{\pi_\text{old},s}$$

이 등식은 $p_\varepsilon$의 분산에 의존하는 correction 항이 없는 **정확한 등식**이다.

*예시:* $\pi_\text{old} = \mathcal{N}(m, \sigma_\pi^2 I)$, $\pi_\text{new} = \mathcal{N}(m+\delta, \sigma_\pi^2 I)$에서 exact bridge가 성립한다. Deterministic policy ($p_\varepsilon = \delta_0$)는 특수 경우이다.

---

### 3.8 Global Performance Lower Bound (Theorem 3)

**Setting.**

고정된 $d_0$에 대해:
$$J(\pi) := \mathbb{E}_{s_0\sim d_0,\,\pi,\,P}\!\left[\sum_{t=0}^\infty \gamma^t r_t\right]$$

$$d^\pi_{d_0}(D) := (1-\gamma)\sum_{t=0}^\infty \gamma^t \Pr^\pi\!\left(s_t\in D\mid s_0\sim d_0\right)$$

$d^\pi_{d_0}$는 normalized discounted state occupancy measure. 밀도가 존재할 때만 $d^\pi(s)$로 표기. 이하 $J(\pi)$, $d^\pi$로 간략히 쓴다.

Theorem 3 전체에서 $\nu_s = \pi_\text{old}(\cdot|s)$로 고정한다. Policy 구조는 §3.7 lemma의 location-family를 따른다. Deterministic policy ($p_\varepsilon = \delta_0$)는 특수 경우로 포함된다.

**Statewise certified improvement lower bound.**
Using the state-dependent smoothness modulus from S-Smooth, define

$$
B(s)
:=
\begin{cases}
\displaystyle
\eta\bigl(\sqrt{T_R(s)}-\rho_\alpha(s)\bigr)
-
\frac{\eta^2}{2}L(s)\kappa_R(s),
&
s\in\mathcal S_{\mathrm{act}},
\\[8pt]
0,
&
s\notin\mathcal S_{\mathrm{act}}.
\end{cases}
$$

#### Assumption U-Cal (Uniform Directional Calibration)

고정된 set $\mathcal{S}_\text{rel}$에서 모든 state에 대해 동시에 $\mathcal{E}_\alpha(s)$ (P-Cal, §3.3에서 정의)가 성립할 확률이 $\geq 1-\alpha$:
$$\mathcal{E}^u_{\alpha,\text{rel}} := \bigcap_{s\in\mathcal{S}_\text{rel}}\mathcal{E}_\alpha(s), \qquad \Pr\!\left(\mathcal{E}^u_{\alpha,\text{rel}}\right)\geq 1-\alpha$$

$\mathcal{E}_\alpha(s)$의 $v(s)=0$ 분기는 trivially satisfied이므로 $\mathcal{S}_\text{rel}$을 fixed set으로 둘 수 있다.

*Measurability note:* If $\mathcal{S}_\text{rel}$ is a fixed finite certification set the intersection is measurable by construction. For uncountable $\mathcal{S}_\text{rel}$, measurability of the intersection requires additional regularity (e.g., separability and sample-continuity of $Z_\alpha$) and must be verified for the specific calibration protocol.

*Finite vs. continuous-state note:* In continuous-state problems, calibration on a finite sampled set does not by itself establish Theorem 3 unless the active occupancy support is contained in that finite set; otherwise it is an empirical approximation to U-Cal, not an exact uniform certificate.

U-Cal은 P-Cal보다 엄밀히 강하며, pointwise calibration만으로는 자동으로 도출되지 않는 별도의 가정이다.

*Remark — Strength of calibration:*

| 수준 | 의미 | 현실성 |
|---|---|---|
| Marginal | 방문 state distribution 평균에서 $1-\alpha$ | Practical calibration에서 일반적으로 달성 가능 |
| Pointwise (P-Cal) | 각 고정 state에서 $1-\alpha$ | 강한 조건 |
| Uniform (U-Cal) | 관련 state 전체에서 동시에 $1-\alpha$ | 매우 강한 조건 |

**Assumptions.**
- Location-family policy + DRPO update (§3.7 lemma, Definition 1)
- **U-Cal** on fixed $\mathcal{S}_\text{rel}$
- **S-Smooth** (state-dependent smoothness modulus $L(s)$, as defined in §3.4)
- $B$ is measurable and integrable under $d^{\pi_{\mathrm{new}}}$
- **Active-set support containment:** $\mathrm{supp}(d^{\pi_\text{new}})\cap\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$
- Standard discounted MDP regularity

*Unless explicitly included in the probability statement, all non-calibration assumptions — including location-family validity, smoothness along the realized shift, and support containment — are understood to hold almost surely with respect to the critic and calibration randomness.*

**Statement.** On $\mathcal{E}^u_{\alpha,\text{rel}}$:

$$\boxed{J(\pi_\text{new}) - J(\pi_\text{old}) \geq \frac{1}{1-\gamma}\,\mathbb{E}_{s\sim d^{\pi_\text{new}}}\!\left[B(s)\right]}$$

확률 statement: $\Pr\!\left[J(\pi_\text{new})-J(\pi_\text{old})\geq\frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{new}}}[B]\right]\geq 1-\alpha$.

**Interpretation.** $d^{\pi_\text{new}}$ occupancy가 결과 안에 그대로 유지된다. TV coupling은 이 new-policy expectation을 old-policy로 바꿀 때 필요하며, exact location-family bridge는 state별 policy-distribution 근사를 도입하지 않음으로써 이 penalty를 피한다. Occupancy 자체는 제거되지 않는다.

**Technical caveat.** $\mathcal{S}_\text{rel}$은 critic randomness와 독립적으로 사전 지정되거나, calibration procedure가 data-dependent set에 대해 simultaneous coverage를 보장해야 한다.

**Proof.**

*Step 1 — PDL* (Kakade & Langford 2002): $J(\pi_\text{new})-J(\pi_\text{old}) = \frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{new}},\pi_\text{new}}[A^{\pi_\text{old}}(s,a)]$.

*Step 2 — Exact bridge (§3.7 lemma):* $m_\text{new}(s)=m_\text{old}(s)+\delta_\text{DRPO}(s)$이므로: $\mathbb{E}_{a\sim\pi_\text{new}}[A^{\pi_\text{old}}(s,a)] = \Delta F_{\pi_\text{old},s}$.

*Step 3 — U-Cal로 statewise lower bound (case split):*
- $s \in \mathcal{S}_\text{act}$: support containment에 의해 $s \in \mathcal{S}_\text{rel}$, 따라서 $\mathcal{E}^u_{\alpha,\text{rel}}$에서 $\mathcal{E}_\alpha(s)$ 성립. 한편 $s \in \mathcal{S}_\text{act}$ 자체에서 $\mathsf{Act}(s)$ 성립. 두 사실을 결합해 Theorem 2 적용: $\Delta F_{\pi_\text{old},s} \geq B(s)$.
- $s \notin \mathcal{S}_\text{act}$: Definition 1에 의해 $\delta_\text{DRPO}(s)=0$, 따라서 $\Delta F_{\pi_\text{old},s}=0=B(s)$.

따라서 $\Delta F_{\pi_\text{old},s} \geq B(s)$ for all $s \in \mathrm{supp}(d^{\pi_\text{new}})$.

*Step 4 — 결합.* $\square$

---

### 3.9 Execution-Filtered Specialization for Deterministic Policies on a Bounded Convex Action Domain

Action domain $\mathcal A$가 bounded and convex인 deterministic policy에서, infeasible action shift를 실행하지 않는 execution-filtered DRPO operator를 정의한다.

**Scope.**
The old and new policies are deterministic Dirac policies. This specialization does not cover non-degenerate stochastic location-family policies, because feasibility of the mean does not ensure feasibility of all policy samples.

**Reference distribution and local regularity.**
Throughout this specialization,

$$
\nu_s
=
\pi_{\mathrm{old}}(\cdot\mid s)
=
\delta_{m_{\mathrm{old}}(s)}.
$$

Consequently,

$$
F_{\pi_{\mathrm{old}},s}(\delta)
=
Q^{\pi_{\mathrm{old}}}
\left(
s,
m_{\mathrm{old}}(s)+\delta
\right).
$$

The local translation regularity of §3.1.1 remains in force. Convexity of $\mathcal A$ guarantees feasibility of the finite executed segment, but it does not by itself guarantee the existence of an ordinary two-sided action gradient at $m_{\mathrm{old}}(s)$.

In particular, if $m_{\mathrm{old}}(s)$ lies on the boundary of $\mathcal A$, the present formulation understands the oracle gradient through a specified differentiable extension of $Q^{\pi_{\mathrm{old}}}(s,\cdot)$ to an open neighborhood of that action. The same extension must define $G^*$, the translation functional, and the associated calibration target. Whenever such an extension is used, every action gradient appearing in S-Smooth-Exec is also understood as the gradient of that same extension on the relevant executed segment. A one-sided derivative formulation would require a separate reformulation and is not considered here.

**Action-domain assumption.**
Assume that

$$
\mathcal A\subset\mathbb R^{d_a}
$$

is nonempty, bounded, and convex, and that the old deterministic policy is feasible:

$$
m_{\mathrm{old}}(s)\in\mathcal A
\qquad
\forall s\in\mathcal S.
$$

**Execution set.**
Define

$$
\mathcal S_{\mathrm{exec}}
:=
\left\{
s\in\mathcal S_{\mathrm{act}}
:
m_{\mathrm{old}}(s)
+
\delta_{\mathrm{DRPO}}(s)
\in\mathcal A
\right\}.
$$

Since $\mathcal A$ is convex and $m_{\mathrm{old}}(s)\in\mathcal A$, endpoint feasibility implies

$$
m_{\mathrm{old}}(s)
+
t\,\delta_{\mathrm{DRPO}}(s)
\in\mathcal A
\qquad
\forall t\in[0,1]
$$

for every $s\in\mathcal S_{\mathrm{exec}}$.

**Executed shift.**
Define

$$
\delta_{\mathrm{exec}}(s)
:=
\begin{cases}
\delta_{\mathrm{DRPO}}(s),
&
s\in\mathcal S_{\mathrm{exec}},
\\[4pt]
0,
&
s\notin\mathcal S_{\mathrm{exec}}.
\end{cases}
$$

Define the execution-filtered shift-value change by

$$
\Delta F_{\pi_{\mathrm{old}},s}^{\mathrm{exec}}
:=
F_{\pi_{\mathrm{old}},s}
\left(
\delta_{\mathrm{exec}}(s)
\right)
-
F_{\pi_{\mathrm{old}},s}(0).
$$

Under the deterministic point-reference convention above,

$$
\Delta F_{\pi_{\mathrm{old}},s}^{\mathrm{exec}}
=
Q^{\pi_{\mathrm{old}}}
\left(
s,
m_{\mathrm{old}}(s)+\delta_{\mathrm{exec}}(s)
\right)
-
Q^{\pi_{\mathrm{old}}}
\left(
s,
m_{\mathrm{old}}(s)
\right).
$$

**Assumption S-Smooth-Exec.**
There exists $L_{\mathrm{exec}}>0$ such that, for every $s\in\mathcal S_{\mathrm{exec}}$,

$$
\left\|
\nabla_a Q^{\pi_{\mathrm{old}}}(s,a')
-
\nabla_a Q^{\pi_{\mathrm{old}}}(s,a)
\right\|_2
\le
L_{\mathrm{exec}}\|a'-a\|_2
$$

for all $a,a'$ on the executed segment

$$
\left\{
m_{\mathrm{old}}(s)
+
t\,\delta_{\mathrm{exec}}(s)
:
t\in[0,1]
\right\}.
$$

No finite-shift Lipschitz-gradient condition beyond the local regularity of §3.1.1 is required outside $\mathcal S_{\mathrm{exec}}$, because the executed shift is zero there.

**Execution-filtered lower bound.**
Define

$$
B_{\mathrm{exec}}(s)
:=
\begin{cases}
\displaystyle
\eta\bigl(\sqrt{T_R(s)}-\rho_\alpha(s)\bigr)
-
\frac{L_{\mathrm{exec}}\eta^2}{2}\kappa_R(s),
&
s\in\mathcal S_{\mathrm{exec}},
\\[8pt]
0,
&
s\notin\mathcal S_{\mathrm{exec}}.
\end{cases}
$$

Define the updated deterministic policy by

$$
m_{\mathrm{new}}^{\mathrm{exec}}(s)
:=
m_{\mathrm{old}}(s)
+
\delta_{\mathrm{exec}}(s),
$$

$$
\pi_{\mathrm{new}}^{\mathrm{exec}}(\cdot\mid s)
:=
\delta_{m_{\mathrm{new}}^{\mathrm{exec}}(s)}.
$$

**Assumptions.**
The action-domain condition, local translation regularity, S-Smooth-Exec, and support containment are assumed to hold almost surely with respect to the critic and calibration randomness.

Retain U-Cal on a fixed $\mathcal S_{\mathrm{rel}}$, standard discounted-MDP regularity, and replace Theorem 3's support-containment condition by

$$
\operatorname{supp}
\left(
d^{\pi_{\mathrm{new}}^{\mathrm{exec}}}
\right)
\cap
\mathcal S_{\mathrm{exec}}
\subseteq
\mathcal S_{\mathrm{rel}}.
$$

Then, on $\mathcal E^u_{\alpha,\mathrm{rel}}$,

$$
J(\pi_{\mathrm{new}}^{\mathrm{exec}})
-
J(\pi_{\mathrm{old}})
\ge
\frac{1}{1-\gamma}
\mathbb E_{
s\sim d^{\pi_{\mathrm{new}}^{\mathrm{exec}}}
}
\left[
B_{\mathrm{exec}}(s)
\right].
$$

**Justification.**
For $s\in\mathcal S_{\mathrm{exec}}$, $\delta_{\mathrm{exec}}(s)=\delta_{\mathrm{DRPO}}(s)$, so the calibrated linear-gain bound and the execution-restricted smoothness condition give

$$
\Delta F_{\pi_{\mathrm{old}},s}^{\mathrm{exec}}
\ge
B_{\mathrm{exec}}(s).
$$

For $s\notin\mathcal S_{\mathrm{exec}}$, the executed shift is zero, and therefore

$$
\Delta F_{\pi_{\mathrm{old}},s}^{\mathrm{exec}}
=
B_{\mathrm{exec}}(s)
=
0.
$$

The deterministic location-family bridge and the performance-difference lemma then give the stated global bound.

The proof invokes calibration and smoothness only on execution states that lie in the new-policy occupancy support. The stated fixed-set U-Cal assumption may cover a larger set $\mathcal S_{\mathrm{rel}}$. This is how the projection-inactive abstention rule in §4.3 connects to the global certificate.

---

### 3.10 Corollary 4: Uniform Monotonic Policy Improvement (optional uniform strengthening)

*Status note.* This result is an optional theoretical strengthening of Theorem 3, not an operational path on par with the global bounds: its trigger condition $B(s)\geq 0$ on all active states involves the oracle smoothness modulus $L(s)$ and cannot be verified from computable quantities.

**Assumptions.** Theorem 3의 모든 가정 + $\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$ + uniform nonnegativity event $\mathcal{N} := \{B(s)\geq 0\;\forall s\in\mathcal{S}_\text{act}\}$.

**Statement.** $\mathcal{E}^u_{\alpha,\text{rel}}\cap\mathcal{N} \implies V^{\pi_\text{new}}(s)\geq V^{\pi_\text{old}}(s)$ $\forall s\in\mathcal{S}$. Equivalently:
$$\Pr\!\left[\mathcal{N}^c \;\text{ or }\; V^{\pi_\text{new}}\geq V^{\pi_\text{old}} \text{ pointwise}\right] \geq 1-\alpha$$

Strict improvement: measurable $E$에서 $d^{\pi_\text{new}}_{d_0}(E)>0$이고 $B(s)>0$ $\forall s\in E$이면 $J_{d_0}(\pi_\text{new})>J_{d_0}(\pi_\text{old})$.

**Interpretation.** Corollary 4는 $\mathcal{S}_\text{act}$ 전체에서 pointwise $B\geq 0$을 요구하므로, Theorem 3보다 강한 조건에서 더 강한 결론(pointwise value dominance)을 낸다.

**Remark — Non-strict $B(s)\geq 0$ versus strict margin.**
Corollary 2의 margin condition과 Corollary 4의 nonnegativity condition은 서로 다른 수준의 조건이다. Corollary 2와 $B(s)$가 동일한 state-dependent smoothness modulus $L(s)$를 사용하면, active state에서

$$
\mathcal M(s)
\iff
B(s)>0.
$$

반면,

$$
B(s)\geq 0
$$

은 equality case를 허용하는 non-strict condition이다. 또한 piecewise definition에 의해 inactive 또는 invalid state에서는 $B(s)=0$이 자동으로 성립한다. 따라서

$$
\mathcal M(s)
\implies
B(s)>0
\implies
B(s)\geq0,
$$

이지만 $B(s)\geq0$만으로는 $\mathcal M(s)$가 성립하지 않는다. Corollary 4는 모든 state에서 nonnegative policy improvement를 확보하기 위해 $B(s)\geq0$을 요구하고, Corollary 2는 한 state에서 strict shift-value improvement를 보장하기 위해 strict margin을 요구한다.


**Proof sketch.** $B\geq 0$ $\Rightarrow$ $\mathbb{E}_{\pi_\text{new}}[A^{\pi_\text{old}}]\geq 0$ 모든 $s$에서 $\Rightarrow$ $T^{\pi_\text{new}}V^{\pi_\text{old}}\geq V^{\pi_\text{old}}$ $\Rightarrow$ Bellman contraction으로 $V^{\pi_\text{new}}\geq V^{\pi_\text{old}}$. $\square$

---

### 3.11 Old-Occupancy-Based Lower Bound (Proposition 1, 경로 B)

경로 B는 $d^{\pi_\text{new}}$ 대신 $d^{\pi_\text{old}}$ 아래에서 평가 가능한 bound를 제공한다. TV coupling lemma들이 필요하다.

#### Lemma 3.1 (TV coupling, Schulman et al. 2015)

$|f(s)|\leq C$, $\bar\alpha_\text{TV}:=\sup_s D_\text{TV}(\tilde\pi(\cdot|s)\|\pi(\cdot|s))$:
$$\left|\mathbb{E}_{d^{\tilde\pi}}\!\left[f\right] - \mathbb{E}_{d^{\pi}}\!\left[f\right]\right| \leq \frac{2\gamma C}{1-\gamma}\,\bar\alpha_\text{TV}$$

#### Lemma 3.2 (Gaussian KL and TV)

**Assumption G-Gauss (Gaussian policy).** $\pi_\theta(\cdot|s) = \mathcal{N}\!\left(m_\theta(s),\,\sigma_\pi^2 I\right)$, $\sigma_\pi>0$ 고정. G-Gauss는 Proposition 1에서 필요하며 Theorem 3은 요구하지 않는다.

G-Gauss에서 DRPO mean shift $\delta(s)$에 대해:
$$D_\text{KL}\!\left(\pi_\text{old}\|\pi_\text{new}\right)(s) = \frac{\|\delta(s)\|_2^2}{2\sigma_\pi^2}, \qquad D_\text{TV}\!\left(\pi_\text{new}\|\pi_\text{old}\right)(s)\leq\frac{\|\delta(s)\|_2}{2\sigma_\pi}$$

#### Lemma 3.3 (TV bound on expected advantage)

$\epsilon_A:=\sup_{s,a}|A^{\pi_\text{old}}(s,a)|$:
$$\left|\mathbb{E}_{a\sim\pi_\text{new}}\!\left[A^{\pi_\text{old}}(s,a)\right]\right| \leq 2\,\epsilon_A\,D_\text{TV}\!\left(\pi_\text{new}\|\pi_\text{old}\right)(s)$$

Bounded reward $|r| \leq r_\text{max}$ 아래에서 $\epsilon_A \leq 2r_\text{max}/(1-\gamma)$.

#### Proposition 1

**Assumptions (standalone — does not inherit Theorem 3).** Location-family policy + DRPO update (§3.7 lemma, Definition 1); G-Gauss ($\sigma_\pi>0$); R-Spec ($R_\nu\succeq\bar\lambda_R I$, $\bar\lambda_R>0$); S-Smooth (state-dependent $L(s)$); bounded $\epsilon_A:=\sup_{s,a}|A^{\pi_\text{old}}(s,a)|<\infty$; U-Cal on fixed $\mathcal{S}_\text{rel}$; **old-occupancy support containment** $\mathrm{supp}(d^{\pi_\text{old}})\cap\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$; $\bar m$ and $\bar c_L$ finite; standard discounted MDP regularity.

*Support containment note.* Only $\mathrm{supp}(d^{\pi_\text{old}})\cap\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$ is required because calibration is applied only under $d^{\pi_\text{old}}$; the occupancy shift from $d^{\pi_\text{new}}$ to $d^{\pi_\text{old}}$ is handled by TV coupling (Lemma 3.1). This is strictly weaker than the dual containment $(\mathrm{supp}(d^{\pi_\text{old}})\cup\mathrm{supp}(d^{\pi_\text{new}}))\cap\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$ stated in earlier versions.

**Auxiliary notation.**
Define

$$
\bar m
:=
\int_{\mathcal S_{\mathrm{act}}}
\bigl(
\sqrt{T_R(s)}-\rho_\alpha(s)
\bigr)
\,d^{\pi_{\mathrm{old}}}(ds), 
\quad
\bar c_L
:=
\int_{\mathcal S_{\mathrm{act}}}
L(s)\kappa_R(s)
\,d^{\pi_{\mathrm{old}}}(ds).
$$

Assume that both quantities are finite. Then

$$
\mathbb E_{d^{\pi_{\mathrm{old}}}}[B(s)]
=
\eta\bar m
-
\frac{\eta^2}{2}\bar c_L.
$$

**Statement.** On $\mathcal{E}^u_{\alpha,\text{rel}}$:
$$\boxed{J(\pi_\text{new})-J(\pi_\text{old})\geq\frac{1}{1-\gamma}\,\mathbb{E}_{d^{\pi_\text{old}}}\!\left[B(s)\right] - \frac{\gamma\epsilon_A\eta^2}{(1-\gamma)^2\sigma_\pi^2\bar\lambda_R}}$$

Small-step strict improvement: $\bar m > 0$이고
$$0<\eta<\eta_\text{max} := \frac{\bar m}{\dfrac{\bar{c}_L}{2}+\dfrac{\gamma\epsilon_A}{(1-\gamma)\sigma_\pi^2\bar\lambda_R}}$$
이면, $\mathcal{E}^u_{\alpha,\text{rel}} \cap \{\bar m > 0\} \cap \{0 < \eta < \eta_\text{max}\}$ 위에서 $J(\pi_\text{new}) > J(\pi_\text{old})$.

확률 statement: $\Pr[J(\pi_\text{new})-J(\pi_\text{old})\geq\frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{old}}}[B] - \text{penalty}] \geq 1-\alpha$.

**Interpretation.**
- 개선 항 $\frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{old}}}[B]$: $d^{\pi_\text{old}}$ rollout으로 원칙적 추정 가능.
- Penalty $\frac{\gamma\epsilon_A\eta^2}{(1-\gamma)^2\sigma_\pi^2\bar\lambda_R}$: $d^{\pi_\text{old}}$에 무관, $\eta^2$에 비례.
- R-Spec의 역할: $\|\delta\|_2^2\leq\eta^2/\bar\lambda_R$을 보장해 TV penalty를 $\eta^2$으로 통제.

**Technical caveat.** $\sigma_\pi\to 0$이면 penalty $\to\infty$. 이는 TV coupling 자체의 구조적 한계다. Theorem 3 (경로 A)은 $\sigma_\pi$와 무관하게 성립한다.

**Proof.**

*Step 1.* $J_\text{new}-J_\text{old} = \frac{1}{1-\gamma}[\mathbb{E}_{d^{\pi_\text{old}}}[\Delta F] + (\mathbb{E}_{d^{\pi_\text{new}}}-\mathbb{E}_{d^{\pi_\text{old}}})[\Delta F]]$.

*Step 2.* Lemma 3.3과 3.1: $|(\mathbb{E}_{d^{\pi_\text{new}}}-\mathbb{E}_{d^{\pi_\text{old}}})[\Delta F]|\leq\frac{4\gamma\epsilon_A\bar\alpha_\text{TV}^2}{1-\gamma}$.

*Step 3.* R-Spec: $\|\delta(s)\|_2^2\leq\eta^2/\bar\lambda_R$. Lemma 3.2: $\bar\alpha_\text{TV}\leq\eta/(2\sigma_\pi\sqrt{\bar\lambda_R})$.

*Step 4.* 결합: penalty $=\frac{\gamma\epsilon_A\eta^2}{(1-\gamma)^2\sigma_\pi^2\bar\lambda_R}$. $\mathbb{E}_{d^{\pi_\text{old}}}[\Delta F]\geq\mathbb{E}_{d^{\pi_\text{old}}}[B]$를 적용. $\square$

---

#### Corollary — Expected Old-Occupancy Bound under Marginal Calibration

Proposition 1은 U-Cal(uniform)을 소비한다. 아래 결과는 이것을 $d^{\pi_\text{old}}$-marginal calibration으로 약화하며, U-Cal, $\mathcal{S}_\text{rel}$, old-occupancy support containment를 모두 필요로 하지 않는다.

**Conditioning convention.** $\mathcal{H}$를 pre-update history라 하자. $\pi_\text{old}$와 $d^{\pi_\text{old}}$는 $\mathcal{H}$-measurable하고, 현재 update의 critic/calibration randomness $\omega$와 ($\mathcal{H}$ 조건부로) 독립이다. 아래의 모든 확률과 기대값은 $\mathcal{H}$에 조건부다.

**Assumption M-Cal($q$) (Marginal Calibration under distribution $q$).**
$$\Pr_{\omega,\,s\sim q}\!\left(\mathcal{E}_\alpha(s)^c \cap \mathsf{Act}(s)\;\middle|\;\mathcal{H}\right) \leq \alpha$$
where $\omega$ denotes the current critic/calibration randomness, $\mathsf{Act}(s):=\{s\in\mathcal{S}_\text{act}(\omega)\}$, the probability is joint over $\omega$ and $s\sim q$, and $q$ is fixed conditional on $\mathcal{H}$ and independent of $\omega$. The event is restricted to active states because on inactive states the ideal operator sets $\delta=0$, so $\Delta F=B^\text{cap}=0$ and a calibration failure incurs no penalty. Restricting the event makes the assumption weaker than unrestricted marginal coverage.

이 corollary에서는 $q = d^{\pi_\text{old}}$를 사용한다. M-Cal($d^{\pi_\text{old}}$)은 P-Cal이나 U-Cal보다 약하다 — 실패 확률을 pointwise나 simultaneous로 통제하는 것이 아니라, $d^{\pi_\text{old}}$-평균에서, 그것도 active state에서만 통제한다.

*Scope.* This result applies to the same G-Gauss stochastic branch as Proposition 1. It does not directly apply to the deterministic branch, for which TV coupling is not available. In iterated training, the M-Cal assumption must be re-established at each update conditional on the then-current history.

**Standalone assumptions.** Conditional on $\mathcal{H}$: location-family policy + DRPO update (§3.7 lemma, Definition 1); G-Gauss ($\sigma_\pi>0$); R-Spec ($R_\nu\succeq\bar\lambda_R I$); S-Smooth (state-dependent $L(s)$, almost surely on realized shifts); bounded $\epsilon_A<\infty$; M-Cal($d^{\pi_\text{old}}$); $B^\text{cap}$ integrable under $d^{\pi_\text{old}}$; standard discounted MDP regularity.

**Auxiliary definition.** Under G-Gauss and R-Spec, define the scale-matched failure bound:
$$C_\eta := \epsilon_A \min\!\left\{1,\; \frac{\eta}{\sigma_\pi\sqrt{\bar\lambda_R}}\right\}$$

and the capped certificate:
$$B^\text{cap}(s) := \min\{B(s),\; C_\eta\}$$

*Self-consistency.* On the calibration success event $\mathcal{E}_\alpha(s)$ with S-Smooth, $\Delta F(s)\leq|\Delta F(s)|\leq C_\eta$ (from Lemma 3.3 and R-Spec). Hence $\mathcal{E}_\alpha(s)\cap\{B(s)>C_\eta\}$ cannot occur, so the cap does not weaken any success-event certificate.

**Statement.**

$$\mathbb{E}_\omega\!\left[J(\pi_\text{new})-J(\pi_\text{old})\;\middle|\;\mathcal{H}\right] \geq \frac{1}{1-\gamma}\!\left(\mathbb{E}_{\omega,\,d^{\pi_\text{old}}}\!\left[B^\text{cap}(s)\;\middle|\;\mathcal{H}\right] - 2\alpha C_\eta\right) - \frac{\gamma\epsilon_A\eta^2}{(1-\gamma)^2\sigma_\pi^2\bar\lambda_R}$$

The failure penalty $2\alpha C_\eta$ is $O(\alpha\eta)$ for small $\eta$, matching the scale of the gain term $\mathbb{E}[B^\text{cap}]=O(\eta)$. A simple $C_\text{fail}=\epsilon_A$ bound would yield an $O(\alpha)$ penalty independent of $\eta$, which dominates the gain as $\eta\to 0$.

**Proof sketch.** Pointwise: on $\mathcal{E}_\alpha(s)$, $\Delta F(s)\geq B(s)\geq B^\text{cap}(s)$. On $\mathcal{E}_\alpha(s)^c\cap\mathsf{Act}(s)$: $|\Delta F(s)|\leq C_\eta$, so $\Delta F(s)\geq -C_\eta\geq B^\text{cap}(s)-2C_\eta$. On $\mathcal{E}_\alpha(s)^c\cap\mathsf{Act}(s)^c$: $\Delta F(s)=0=B^\text{cap}(s)$. In all cases:
$$\Delta F(s)\;\geq\;B^\text{cap}(s)-2C_\eta\,\mathbf{1}\!\left\{\mathcal{E}_\alpha(s)^c\cap\mathsf{Act}(s)\right\}$$
Taking $\mathbb{E}_{\omega,\,d^{\pi_\text{old}}}[\,\cdot\mid\mathcal{H}]$: since $d^{\pi_\text{old}}$ is fixed conditional on $\mathcal{H}$ and independent of $\omega$, Fubini applies, and M-Cal bounds the failure term by $2\alpha C_\eta$. Combining with the TV occupancy penalty from Proposition 1 (whose Steps 1–3 do not use calibration) yields the result. $\square$

**Transfer Corollary — Replay-to-old-occupancy concentrability (pure offline).**

Conditional on the pre-update history $\mathcal H$, let the replay distribution $\beta$ be fixed and independent of the current critic/calibration randomness $\omega$. Assume that

$$
d^{\pi_{\mathrm{old}}}\ll\beta,
$$

so that the Radon–Nikodym derivative

$$
\frac{dd^{\pi_{\mathrm{old}}}}{d\beta}
$$

exists. Suppose M-Cal($\beta$) holds:

$$
\Pr_{\omega,,s\sim\beta}
\left(
\mathcal E_\alpha(s)^c
\cap
\mathsf{Act}(s)
\mid\mathcal H
\right)
\le \alpha,
$$

and assume the following active-restricted joint essential-sup bound:

$$\mathbf{1}\!\left\{s\in\mathcal{S}_\text{act}(\omega)\right\}\frac{d\,d^{\pi_\text{old}}}{d\beta}(s)\;\leq\;C_\text{occ}^\text{act}\quad\text{a.s. w.r.t. the conditional product measure over }(\omega,s)$$

Note that $\mathcal{S}_\text{act}(\omega)$ is a random set, so the bound must hold jointly over $(\omega,s)$, not merely as a fixed-set supremum. The following change-of-measure argument is conditional on $\mathcal H$; both $d^{\pi_{\mathrm{old}}}$ and $\beta$ are therefore treated as fixed state distributions while the active set remains random through $\omega$. Then:

$$\Pr_{\omega,\,s\sim d^{\pi_\text{old}}}\!\left(\mathcal{E}_\alpha^c\cap\mathsf{Act}\;\middle|\;\mathcal{H}\right)\;\leq\;\min\!\left\{1,\;C_\text{occ}^\text{act}\,\alpha\right\}$$

and the main statement holds with $\alpha$ replaced by $\min\{1, C_\text{occ}^\text{act}\alpha\}$. The explicit cap matters: when $C_\text{occ}^\text{act}\alpha\geq 1$ the transferred bound is vacuous, which occurs under severe offline distribution shift. The concentrability constant is restricted to active states; abstention on poorly covered states reduces the effective constant only if the validity rule is explicitly linked to data support (e.g., a density or support-score condition in $\mathcal{V}$), which the current gradient-statistics-based validity rule does not by itself guarantee.

---

### Assumption Dependency Table

*The table lists named assumptions only; policy-family (location-family), support-containment, and boundedness conditions are stated separately within each result.*

| Result | P-Cal | S-Smooth | S-Smooth-Exec | U-Cal | M-Cal | R-Spec | G-Gauss |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Theorem 1 | | | | | | | |
| Corollary 1 | ✓ | | | | | | |
| Theorem 2 | ✓ | ✓ | | | | | |
| Corollary 2 | ✓ | ✓ | | | | | |
| Corollary 3 | ✓ | ✓ | | | | ✓ | |
| Theorem 3 | | ✓ | | ✓ | | | |
| Execution-filtered bound (§3.9) | | | ✓ | ✓ | | | |
| Corollary 4 | | ✓ | | ✓ | | | |
| Proposition 1 | | ✓ | | ✓ | | ✓ | ✓ |
| Expected old-occupancy bound (M-Cal corollary) | | ✓ | | | ✓ | ✓ | ✓ |

### Comparison of Global Guarantee Variants

*Theorem 3 (경로 A)와 Proposition 1 (경로 B)이 두 operational global bound이며, Corollary 4는 optional strengthening으로 지위가 다르다. M-Cal corollary는 경로 B의 expectation-level 확장으로 Proposition 1 뒤에 별도 서술.*

| | Theorem 3 (경로 A) | Proposition 1 (경로 B) | Corollary 4 (optional strengthening) |
|---|---|---|---|
| Lower bound | $\frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{new}}}[B]$ | $\frac{1}{1-\gamma}\mathbb{E}_{d^{\pi_\text{old}}}[B]-\text{penalty}$ | $V^{\pi_\text{new}}\geq V^{\pi_\text{old}}$ (pointwise) |
| 추가 가정 | support containment ($d^{\pi_\text{new}}$ side) | G-Gauss, R-Spec, $\epsilon_A<\infty$, old-occupancy support containment ($d^{\pi_\text{old}}$ side only) | $B(s)\geq 0$ $\forall s$, $\mathcal{S}_\text{act}\subseteq\mathcal{S}_\text{rel}$ |
| 계산 가능성 | $d^{\pi_\text{new}}$ 모름 | Fresh $d^{\pi_\text{old}}$ rollouts으로 추정 가능 (단, state-dependent $L(s)$ 또는 그 weighted quantity $\bar{c}_L$, $\epsilon_A$, $\bar\lambda_R$ 필요). Static replay는 occupancy correction 없이는 empirical approximation에 불과. | Trigger에 unknown $L(s)$ 필요 — 검증 불가 |
| TV coupling | 불필요 | Lemma 3.1–3.3 필요 | 불필요 |
| Penalty | 없음 | $O(\eta^2)$ | 없음 |

**Remark — Logical relation between Paths A and B.**
Proposition 1 is not obtained by simply replacing $d^{\pi_\text{new}}$ with $d^{\pi_\text{old}}$ in Theorem 3. The two paths share the performance-difference identity and the exact location-family bridge, but diverge afterward:

- Path A directly applies the statewise certificate under $d^{\pi_\text{new}}$ and retains the new-policy occupancy in the
  final bound.
- Path B first applies TV coupling to $\Delta F_{\pi_\text{old},s}$, then lower-bounds its $d^{\pi_\text{old}}$-expectation, producing the additional $O(\eta^2)$ penalty.

Therefore, neither displayed bound directly implies the other as stated. Path B is an additional old-occupancy-based certificate under stronger assumptions, not a substitution-based corollary of Path A.

---

## 4. Algorithm

**§4.1**은 ideal functional operator. **§4.2**는 neural 구현의 네 가지 gap. **§4.3**은 practical update rule.

### 4.1 Ideal Functional DRPO Operator

§3.1의 정의들을 사용해, ideal functional update는:
$$m_\text{new}(s) = m_\text{old}(s) + \delta_\text{DRPO}(s)$$

이 update가 정확히 실현될 때, Theorems 1–3은 각 결과에 명시된 가정들(calibration, smoothness, location-family 등) 아래에서 적용된다.

| Policy 종류 | $\nu_s$ | $g_{j,\nu}(s)$ | Gap 1 |
|---|---|---|---|
| Deterministic | $\delta_{\pi_\text{old}(s)}$ | $\nabla_a Q_j(s,\pi_\text{old}(s))$ | 없음 (exact) |
| Stochastic location-family | $\pi_\text{old}(\cdot\mid s)$ | $\mathbb{E}_{a\sim\pi_\text{old}}[\nabla_a Q_j(s,a)]$ | Absent if the expectation is evaluated exactly; otherwise numerical approximation error arises, typically from Monte Carlo sampling or deterministic quadrature. |

---

### 4.2 Theory–Implementation Gap

**Gap 1 — Reference distribution 근사.** For a general stochastic policy and nonlinear critic,

$$
g_{j,\nu}(s)
=
\mathbb E_{a\sim\pi_{\mathrm{old}}(\cdot\mid s)}
\left[
\nabla_aQ_j(s,a)
\right]
$$

is typically unavailable in closed form and must be approximated, for example by Monte Carlo sampling or deterministic quadrature. Analytic evaluation may be possible for special policy–critic combinations. 두 가지 practical 선택이 있다.

- **Point evaluation (primary deterministic branch; mean-point approximation for stochastic policies):** For deterministic point-reference DRPO, this evaluation is exact:
  $$\tilde g_j(s)
=
\nabla_aQ_j
\left(
s,m_{\mathrm{old}}(s)
\right).$$ 
  Isotropic Gaussian ($\pi_\text{old} = \mathcal{N}(m, \sigma_\pi^2 I)$)에서 critic이 $L_j$-smooth하면: $\|g_{j,\nu}-\tilde{g}_j\|\leq L_j\sigma_\pi\sqrt{d_a}$. General covariance $\Sigma_\pi$이면: $\|g_{j,\nu}-\tilde{g}_j\|\leq L_j\sqrt{\operatorname{tr}\Sigma_\pi}$. 이 bound는 $m_\text{old}(s)$와 policy support의 action들을 잇는 segments에서 $L_j$-smoothness를 요구하며, Gaussian support처럼 unbounded인 경우 학습된 critic의 global action-smoothness를 사실상 요구한다. **This approximation bound requires smoothness of each learned critic $Q_j(s,\cdot)$; it does not follow from S-Smooth, which is an assumption on the oracle $Q^{\pi_\text{old}}$.**
- **MC approximation:** $\tilde{g}_{j,\nu}(s) = \frac{1}{K}\sum_{k=1}^K \nabla_a Q_j(s, a_k)$, $a_k \sim \pi_\text{old}(\cdot|s)$. Reference-functional approximation bias 대신 finite-$K$ sampling error가 생기며, 이론에 구조적으로 더 가깝다. 이 경우 Step 1이 $K$-sample estimator로 대체되고, $\tilde\Sigma$, $\tilde{R}$, $\tilde\rho_\alpha$ 모두 deployment에서 사용하는 동일한 $K$, sampling scheme, common-randomness convention으로 calibration되어야 한다.
  - When estimating critic disagreement, the same action samples $\{a_k\}_{k=1}^K$ should be shared across all critics. Independent action samples across critics would inject Monte Carlo sampling variation into $\tilde{\Sigma}$, confounding critic disagreement with reference-sampling noise.

**Gap 2 — Action space projection.** $m_\text{old}+\delta_\text{DRPO}\notin\mathcal{A}$이면 projection 필요. Euclidean projection은 $R_\nu$-norm budget, linear gain bound, shift-value lower bound를 자동으로 보존하지 않는다. If $\mathcal A$ is convex, directly imposing

$$
\delta\in\mathcal A-m_{\mathrm{old}}(s)
$$

yields a constrained convex optimization problem, although the matched algebraic closed form is generally lost. If $\mathcal A$ is nonconvex, the resulting optimization problem need not be convex. This extension is therefore separated from the primary closed-form DRPO operator.

**Gap 3 — Squashing-map mismatch.** Stochastic tanh-squashed Gaussian에서 pre-squash mean shift는 location-family bridge를 깬다. Deterministic tanh actor + post-squash distillation은 이 gap이 없다 (Gap 4는 남음).

**Gap 4 — Neural realization error.** $m_{\theta^+}(s)-m_\theta(s) = \delta_\text{DRPO}(s)+r_\theta(s)$에서 realization error $r_\theta(s)$는 현재 이론 밖이다.

> *Gaps 1–4 are not automatically covered by the original ideal-operator results. Statewise results may nevertheless be instantiated directly for a deployed pipeline when their corresponding assumptions hold (see the remark below), while neural realization additionally requires the realized-shift conditions of §4.5.*

**Remark — Pipeline-agnostic instantiation.** The proofs in §3 use only the stated properties of the quantities $(\mu, R, \rho, v)$ and the policy shift, not how they are computed. Each result therefore applies to an arbitrary measurable deployed pipeline producing $(\tilde\mu, \tilde R, \tilde\rho_{\text{gate}}, \tilde v)$, **provided that all assumptions of that particular result hold for the quantities and policy shift produced by the pipeline**. The conditions differ by result:

- **Theorem 1 / Definition 1:** requires only $\tilde R\succ 0$ on valid states and $\tilde\rho,\eta>0$; no calibration is involved — the robust-optimality statement is exact for whatever uncertainty set the pipeline constructs.
- **Corollary 1:** additionally requires the calibration event to hold for the pipeline's quantities relative to the oracle target $g_\nu^*$ (i.e., coverage of the *deployed* error $g_\nu^*-\tilde\mu$ by the *deployed* set).
- **Theorem 2:** additionally requires S-Smooth and admissibility along the realized shift path for the pipeline's shift.
- **Global results (Theorem 3, Proposition 1, M-Cal corollary):** additionally require that the policy shift be exactly realized by the stated location-family policy — the deterministic execution-filtered specialization of §3.9 satisfies this on $\mathcal{S}_\text{exec}$ by construction — together with the corresponding occupancy and calibration assumptions.

In particular, a deployed pipeline that calibrates $\tilde\rho_{\text{gate}}$ directly against the practical oracle error $\tilde e(s) = g_\nu^*(s)-\tilde\mu(s)$ does not require a separate ideal-to-practical perturbation analysis for the statewise results. For a neural actor with realization error $r_\theta(s)\neq 0$, the global certificate does not directly apply, but the realized-shift quantities in §4.5 provide a post-hoc first-order assessment.

---

### 4.3 Practical Update Rule

**Calibration-pipeline matching.** The practical gate threshold $\tilde\rho_{\mathrm{gate}}$ and the construction $\mathcal C$ must be fitted or selected using the same gradient-functional approximation used at deployment. When the procedure additionally establishes oracle-relative coverage for the deployed pipeline, $\tilde\rho_{\mathrm{gate}}$ may be interpreted as a calibrated radius $\tilde\rho_\alpha$.

The steps below specify the primary point-evaluation branch. This branch is exact for deterministic point-reference DRPO and becomes a mean-point approximation when the chosen stochastic reference functional is $\nu_s=\pi_{\mathrm{old}}(\cdot\mid s)$. For the optional MC branch, replace Step 1 with the $K$-sample estimator described in §4.2; all downstream quantities ($\tilde\Sigma$, $\tilde{R}$, $\tilde\rho_{\text{gate}}$) must then be calibrated using the same $K$, sampling scheme, and common-randomness convention.

| Branch | Practical oracle error $\tilde{e}(s)$ |
|---|---|
| Deterministic TD3 | $G^*(s,\pi_\text{old}(s))-\tilde\mu(s)$: critic estimation error (finite-data, optimization, function-approximation, shared-bias 포함). Reference-functional approximation error 없음. |
| Stochastic mean-point | $\tilde e(s):=\mathbb E_{a\sim\pi_{\mathrm{old}}(\cdot\mid s)}\left[G^*(s,a)\right]-\tilde\mu(s).$ This includes both reference-functional approximation and critic-estimation error. |

For the stochastic mean-point branch, the practical oracle error can be decomposed as

$$
\begin{aligned}
\tilde e(s)
&=
\underbrace{
\mathbb E_{a\sim\pi_{\mathrm{old}}(\cdot\mid s)}
\left[
G^*(s,a)
\right]
-
G^*\!\left(s,m_{\mathrm{old}}(s)\right)
}_{\text{reference-functional approximation}}
\\
&\quad+
\underbrace{
G^*\!\left(s,m_{\mathrm{old}}(s)\right)
-
\tilde\mu(s)
}_{\text{critic-estimation error at the mean action}}.
\end{aligned}
$$

The practical calibration pipeline must target the sum of these two components when mean-point evaluation is used.

**Frozen snapshot 원칙:** Actor update block 동안 $m_{\mathrm{old}}, \tilde g_j, \tilde\mu, \tilde\Sigma,
\tilde R^{\mathrm{cand}}, \tilde v, \tilde R,
\tilde\rho_{\text{gate}}, \tilde{\mathcal S}_{\mathrm{exec}},
a_{\mathrm{target}}$을 고정한다.

**Step 1.** $\tilde{g}_j(s) = \nabla_a Q_j(s,a)|_{a=m_\text{old}(s)}$, $j=1,\ldots,N$.

**Step 2.** $\tilde\mu(s) = \frac{1}{N}\sum_j \tilde{g}_j(s)$, $\quad \tilde\Sigma(s) = \frac{1}{N-1}\sum_j (\tilde{g}_j-\tilde\mu)(\tilde{g}_j-\tilde\mu)^\top$.

**Step 3a — Candidate shape construction.**

$$
\tilde R^{\mathrm{cand}}(s)
:=
\mathcal C\!\left(
\tilde\Sigma(s);
\mathcal I_{\mathrm{cal}}
\right).
$$

The practical operator $\mathcal C$ is treated as the same partial map as in §3.1.3. If the candidate construction fails or produces non-finite output, treat

$$
\tilde R^{\mathrm{cand}}(s)
$$

as undefined. The validity indicator is assigned in Step 3b.

**Step 3b — Validity check.**
Define

$$
\tilde v(s)
:=
\begin{cases}
\mathcal V\!\left(
\{\tilde g_j(s)\}_{j=1}^N,\,
\tilde\Sigma(s),\,
\tilde R^{\mathrm{cand}}(s)
\right),
&
\tilde R^{\mathrm{cand}}(s)
\text{ is defined},
\\[8pt]
0,
&
\text{otherwise}.
\end{cases}
$$

Then define

$$
\tilde{\mathcal S}_{\mathrm{cert}}
:=
\{s:\tilde v(s)=1\}.
$$

The validity rule may include empirical-scale, effective-rank, leverage, and collapse diagnostics, together with positive-definiteness, Cholesky, trace-normalization, and condition-number checks on $\tilde R^{\mathrm{cand}}(s)$.

**Step 4 — Valid geometry and gate threshold.**

For $s\in\tilde{\mathcal S}_{\mathrm{cert}}$, define

$$
\tilde R(s)
:=
\tilde R^{\mathrm{cand}}(s),
$$

$$
\tilde T_R(s)
=
\tilde\mu(s)^\top
\tilde R(s)^{-1}
\tilde\mu(s),
\qquad
\tilde\rho_{\text{gate}}(s)>0,
$$

*Terminology note.* In the ideal theory (§3), $\rho_\alpha(s)$ is a **calibrated confidence radius** — a quantity satisfying P-Cal or U-Cal relative to the oracle target $g_\nu^*(s)$. In the practical pipeline, $\tilde\rho_{\mathrm{gate}}(s)$ is a **gate threshold**: a positive quantity computed from ensemble statistics and/or a held-out calibration procedure that determines whether the DRPO shift is applied. The gate threshold coincides with a calibrated confidence radius when the calibration event $\mathcal{E}_\alpha(s)$ holds for the deployed pipeline. The ideal-theory certificate language (e.g., "$\rho_\alpha(s)$ bounds oracle-gradient error with probability $1-\alpha$") applies to the practical threshold only to the extent that the calibration procedure achieves the stated coverage for the deployed pipeline. Any practical $\tilde\rho_{\mathrm{gate}}(s)$ derived solely from within-ensemble leave-one-out residuals is a **self-normalized ensemble threshold**, not a calibrated confidence radius, because leave-one-out residuals are a constant rescaling of ensemble deviations and carry no additional oracle-relative information. Such a threshold may be used as a gate heuristic, but should not be given the certificate interpretation.

$$
\tilde{\mathcal S}_{\mathrm{act}}
:=
\left\{
s\in\tilde{\mathcal S}_{\mathrm{cert}}
:
\sqrt{\tilde T_R(s)}
>
\tilde\rho_{\mathrm{gate}}(s)
\right\}.
$$

If $\tilde v(s)=0$, the final shape, signal energy, and gate threshold need not be evaluated, and $\tilde\delta(s)=0$.

**Step 5.**
$$\tilde\delta(s)=\begin{cases}\dfrac{\eta}{\sqrt{\tilde{T}_R(s)}}\,\tilde{R}(s)^{-1}\tilde\mu(s) & s\in\tilde{\mathcal{S}}_\text{act}\\[8pt] 0 & s\notin\tilde{\mathcal{S}}_\text{act}\end{cases}$$

**Step 6 (primary: projection-inactive abstention):**
The primary practical branch uses the same bounded convex action-domain assumption as §3.9. We assume

$$
m_{\mathrm{old}}(s)\in\mathcal A.
$$

Therefore, endpoint feasibility of $m_{\mathrm{old}}(s)+\tilde\delta(s)$ implies feasibility of the full interpolation segment between the old and target actions.

$$\tilde{\mathcal{S}}_\text{exec}:=\{s\in\tilde{\mathcal{S}}_\text{act}:m_\text{old}(s)+\tilde\delta(s)\in\mathcal{A}\}$$
$$a_\text{target}(s)=\begin{cases}m_\text{old}(s)+\tilde\delta(s) & s\in\tilde{\mathcal{S}}_\text{exec}\\ m_\text{old}(s) & s\notin\tilde{\mathcal{S}}_\text{exec}\end{cases}$$

**Implementation-only ablation — Euclidean projection
(outside the certificate).**

For $s\in\tilde{\mathcal S}_{\mathrm{act}}$, define

$$
a_{\mathrm{target}}^{\mathrm{proj}}(s)
:=
\Pi_{\mathcal A}
\left(
m_{\mathrm{old}}(s)+\tilde\delta(s)
\right),
$$

and

$$
d_{\mathrm{proj}}^{\mathrm{abl}}(s)
:=
a_{\mathrm{target}}^{\mathrm{proj}}(s)
-
m_{\mathrm{old}}(s).
$$

The corresponding directional ablation is

$$
\mathcal L_{\mathrm{dir}}^{\mathrm{proj}}
:=
-
\mathbb E_{s\sim\beta}
\left[
\mathbf 1
\{s\in\tilde{\mathcal S}_{\mathrm{act}}\}
\,
m_\theta(s)^\top
d_{\mathrm{proj}}^{\mathrm{abl}}(s)
\right].
$$

This variant is outside the present certificate because Euclidean projection need not preserve the $R_\nu$-norm budget or the certified directional-gain bound.

**Step 7 (primary: distillation):**
$$\mathcal{L}_\text{distill}=\mathbb{E}_{s\sim\beta}\!\left[\mathbf{1}\{s\in\tilde{\mathcal{S}}_\text{exec}\}\,\|m_\theta(s)-\mathrm{sg}[a_\text{target}(s)]\|_2^2\right]$$

Ablation (directional): $\mathcal{L}_\text{dir}=-\mathbb{E}_{s\sim\beta}[\mathbf{1}\{s\in\tilde{\mathcal{S}}_\text{exec}\}\,m_\theta(s)^\top(a_\text{target}(s)-m_\text{old}(s))]$.

Optional keepalive: $\mathcal{L}_\text{keep}=\lambda_\text{keep}\mathbb{E}_{s\sim\beta}[\mathbf{1}\{s\notin\tilde{\mathcal{S}}_\text{exec}\}\,\|m_\theta(s)-\mathrm{sg}[m_\text{old}(s)]\|_2^2]$.

Here, $m_{\mathrm{old}}(s)$ is the frozen pre-update actor snapshot and is treated with stop-gradient. The non-execution mask includes invalid states, gate-failing states, and active states whose proposed target violates the action-domain condition.

This loss is an implementation device intended to approximate the ideal zero-shift contract outside $\tilde{\mathcal S}_{\mathrm{exec}}$; finite neural optimization does not make that contract exact.

---

### 4.4 Base Algorithm Choice

**Candidate deterministic instantiation (TD3+N + Geometry, no BC):** *Base algorithm and setting (offline/online) are undecided pending the clean-reimplementation pilot; this subsection describes the current reference instantiation, not a confirmed primary.* Masked loss는 $s\notin\tilde{\mathcal{S}}_\text{exec}$인 state에 직접적인 geometry-loss term을 제공하지 않는다. 이는 ideal functional operator의 **improve-or-abstain** 구조를 근사하는 것이지만, shared neural parameterization 아래에서는 execution-state gradient가 non-execution state의 출력을 변화시킬 수 있다 (Gap 4의 일부).

Geometry alone does not guarantee offline conservatism. Because ensemble disagreement is blind to shared critic bias, OOD directional updates are controlled only to the extent that the calibration assumption is valid (§3.1.2).

| Actor 구현 | Gap 1 | Gap 2 on $\tilde{\mathcal{S}}_\text{exec}$ | Gap 3 | Gap 4 | 권장 용도 |
|---|:---:|:---:|:---:|:---:|---|
| Identity deterministic + projection-inactive | 없음 | 없음 | 없음 | 있음 | 이론 검증 primary |
| Deterministic tanh + post-squash distillation | 없음 | 없음 | 없음 | 있음 (saturation) | Practical benchmark |
| Deterministic pre-squash latent shift | 없음 | 없음 | **있음** | 있음 | Gap 3 ablation |

**Implementation-only action-bound and realization safeguards.**
These checks are not part of the theoretical certificate.

| Usage scenario | Required handling |
|---|---|
| Functional or synthetic certificate validation | Apply the action-space target directly; no neural realization step is involved. |
| Neural identity-output actor | After each actor update, measure action-bound violations and realization error on a frozen certification batch. If a preregistered tolerance is exceeded, roll back or abstain, and record the update as a realization failure. |
| Deterministic tanh actor with post-squash distillation | Verify numerical action feasibility and monitor saturation and realization error. |

The exact tolerance, rollback rule, and failure-recording convention belong in the algorithm and experiment specifications.

**Fallback (TD3+BC-N + Geometry):**
$$\mathcal{L}_\text{actor}=\omega_\text{geom}\,\mathcal{L}_\text{distill}+\lambda'_\text{BC}\,\mathbb{E}_{s\sim\beta}\!\left[\mathbf{1}\{s\notin\tilde{\mathcal{S}}_\text{exec}\}\,\|m_\theta(s)-a_\mathcal{D}(s)\|_2^2\right]$$

Statewise, the masked fallback has the structure

$$
s\in\tilde{\mathcal S}_{\mathrm{exec}}
\Rightarrow
\text{geometry only},
\qquad
s\notin\tilde{\mathcal S}_{\mathrm{exec}}
\Rightarrow
\text{BC only}.
$$

An unmasked BC term would generally introduce a competing gradient on execution states and is not the intended fallback.

> *The masked BC fallback is not covered by the current global certificate because it changes the policy on non-execution states; shared neural parameters may additionally perturb outputs on execution states.*

---

### 4.5 Realized-Shift Diagnostic (Gap 4)

After each actor update, the realized policy shift $d_\text{real}(s):=m_{\theta^+}(s)-m_\text{old}(s)$ can be measured on a frozen certification batch. Two distinct objects must be separated.

**Oracle-relative quantity (theory).** Using the ideal-theory calibrated radius $\rho_\alpha$:

$$M_\text{real}(s) := \mu_\nu(s)^\top d_\text{real}(s) - \rho_\alpha(s)\|d_\text{real}(s)\|_{R_\nu(s)}$$

On the calibration event $\mathcal{E}_\alpha(s)$ for a valid state, $g^{*\top}_\nu d_\text{real}(s)\geq M_\text{real}(s)$ — a first-order lower bound on the oracle linear gain of the realized shift. Under S-Smooth, the full nonlinear realized bound is:

$$B_\text{real}^\text{tight}(s) := M_\text{real}(s) - \frac{L(s)}{2}\|d_\text{real}(s)\|_2^2$$

Substituting $d_\text{real}=\delta_\text{DRPO}+r_\theta$ recovers a bound no weaker than applying triangle inequality to $\delta_\text{DRPO}$ and $r_\theta$ separately, so this direct form is preferred.

**Practical diagnostic (implementation).** Using deployed quantities and the gate threshold:

$$\widetilde M_\text{real}(s) := \tilde\mu(s)^\top d_\text{real}(s) - \tilde\rho_\text{gate}(s)\|d_\text{real}(s)\|_{\tilde R(s)}$$

$\widetilde M_\text{real}$ is always computable on valid states. Its interpretation depends on the threshold: if the deployed calibration procedure establishes oracle-relative coverage for $\tilde\rho_\text{gate}$, then $\widetilde M_\text{real}$ inherits the certificate interpretation of $M_\text{real}$; if $\tilde\rho_\text{gate}$ is a heuristic (e.g., self-normalized ensemble) threshold, then $\widetilde M_\text{real}<0$ indicates only that the update failed the *chosen robust surrogate criterion*, not an oracle-relative failure.

**Rollback diagnostic.** The first-order rollback rule — flag or roll back when the batch aggregate of $\widetilde M_\text{real}$ over moved states is negative — is operational today. The nonlinear bound $B_\text{real}^\text{tight}$ additionally requires $L(s)$, which is not available from learned critics; it cannot serve as a rollback criterion without a prevalidated upper bound $\bar L(s)\geq L(s)$.

**Uncertified leakage.** Neural parameter sharing can produce $d_\text{real}(s)\neq 0$ on states with $\tilde v(s)=0$, where $\tilde R$ and the threshold are undefined and $\widetilde M_\text{real}$ cannot be evaluated. Such movement is *uncertified leakage* and should be recorded as a separate diagnostic (leakage rate, leakage magnitude).

**Global realized extension (conditions).** A global performance version of $B_\text{real}^\text{tight}$ follows the same PDL + bridge structure as Theorem 3, applied to $d_\text{real}$ in place of $\delta_\text{DRPO}$. Its conditions are strictly broader than the leakage condition alone. All of the following are required on every state where $d_\text{real}(s)\neq 0$: (i) validity ($v=1$, so that $R,\rho$ are defined) — the leakage condition $d_\text{real}\neq 0\Rightarrow v=1$ is necessary but not sufficient; (ii) the calibration event; (iii) S-Smooth along the full realized segment $t\,d_\text{real}(s)$, $t\in[0,1]$, with segment admissibility; (iv) realized action feasibility $m_\text{old}(s)+d_\text{real}(s)\in\mathcal{A}$; and (v) the occupancy-support condition of the corresponding global result. Finite-batch verification of these conditions does not establish them on $\mathrm{supp}(d^{\pi_\text{new}})$; the global extension is therefore a theoretical statement, and the batch-level $\widetilde M_\text{real}$ aggregate remains a diagnostic.

The exact rollback tolerance and failure-recording convention belong in the experiment specification, not the theoretical certificate.

---

## 5. Comparison with Prior Work

| 비교 대상 | 기존 방법 | DRPO |
|-----------|-----------|------|
| EDAC | Critic training에 action-gradient diversity regularizer | Critic objective 그대로. Actor-side robust metric — 신호의 쓰임새가 다름 |
| TD3+BC | Actor loss에 global BC penalty | 기본형은 improve-or-abstain. BC masked variant: improve (execution) / imitate (non-execution). BC unmasked 결합은 execution state에서 gradient 충돌 |
| SAC-N | Min-N target으로 value pessimism | Value target 동일, actor update direction에 추가로 uncertainty geometry 사용 |
| TRPO | Policy 공간 KL trust region + PDL | Action 공간 $R_\nu$-trust region + PDL. 경로 A는 TV/KL penalty 없이 location-family bridge로 직접 유도. Uncertainty가 penalty가 아닌 개선 방향에만 관여 |
| SPIBB | Count 기반으로 불충분 방문 state-action에서 baseline policy로 복귀 (zeroth-order) | Structural parallel: DRPO의 improve-or-abstain은 SPIBB의 count-based abstention의 first-order directional analogue. SPIBB는 방문 횟수로, DRPO는 gradient-disagreement geometry로 abstention을 결정 |
| PBRL (ICLR 2022) | Bootstrapped Q-disagreement를 scalar penalty로 사용해 pessimistic value estimation | Same ensemble-uncertainty principle at different differential orders — PBRL: $Q_j$ 값의 zeroth-order disagreement (scalar penalty). DRPO: $\nabla_a Q_j$의 first-order covariance (update geometry). 신호의 미분 차수와 쓰임새가 모두 다름 |

**관계 — Preconditioned action-space updates.** $R_\nu^{-1}\mu_\nu$ 방향은 기하학적으로 Mahalanobis-preconditioned action-space gradient step의 형태를 갖는다. 이는 natural policy gradient(parameter-space Fisher metric 사용)나 mirror descent와 구조적으로 유사하지만, $R_\nu$는 policy Fisher information matrix가 아니라 **ensemble gradient uncertainty metric**이다. 따라서 DRPO를 "natural gradient"라고 부르는 것은 부정확하며, 정확한 표현은 "uncertainty-induced Mahalanobis-preconditioned action-space update"다. 이 선택의 의도는 불확실한 방향의 이동을 직접 억제하는 보수성이며 (§3.1.4 matched geometry 논의 참조), 고차원 action space에서 isotropic update 대비 방향 선택이 다를 때 실질적 차이가 나타난다.

---

## 6. Contribution Summary

| 순위 | 기여 |
|------|------|
| 1 | First-order critic uncertainty 아래서의 robust action-space policy improvement 정식화 |
| 2 | Closed-form normalized update direction, budget-saturating optimizer, and robust gate (Theorem 1, Definition 1) |
| 3 | Conditional global performance lower bound (Theorem 3): location-family exact bridge + PDL로 TV coupling 없이 직접 유도 |
| 4 | Calibration 한계 (shared-bias non-identifiability, validity selection, marginal vs. uniform coverage 간극) 명시 |

---

## 7. Expected Criticisms and Responses

| 예상 공격 | 방어 |
|-----------|------|
| "Theory는 장식, practical algorithm이 다르다" | §4에서 ideal operator와 neural gap 4개를 명시적으로 분리. Deterministic point-reference + execution filtering에서 Gap 1/2/3 없음; Gap 4는 남음 |
| "Theorem 1 기여가 과장됨 — direction/magnitude는 $R_\nu$ 선택의 결과" | 인정됨. Definition 1에 명시. Matched geometry determines the normalized update direction $R_\nu^{-1}\mu_\nu/\sqrt{T_R}$; the preset budget $\eta$ is chosen independently, and strict gate passage causes the optimizer to saturate it. The robust formulation contributes the abstention gate and the associated worst-case gain certificate. |
| "Deterministic 세팅에서 TV bound는 공허하지 않은가" | Theorem 3은 $\sigma_\pi$와 무관. Proposition 1은 $\sigma_\pi>0$ 필요 — §3.11에서 명시 |
| "Ensemble collapse 시 어떻게 되나" | Validity check (§3.1.3)가 degeneracy를 감지하나, shared bias는 식별 불가. §3.1.2 참조 |
| "EDAC가 이미 같은 신호를 쓴다" | EDAC는 critic diversity regularization에 사용. DRPO는 actor-side robust metric과 certification gate에 사용 — 쓰임새가 다름 |
| "U-Cal은 너무 강한 가정" | §3.8 Strength of calibration remark에서 marginal/pointwise/uniform 구분 명시. M-Cal($d^{\pi_\text{old}}$) 아래의 expectation bound (§3.11 corollary)가 더 약한 calibration 조건 하의 보조 결과를 제공 |
| "SPIBB가 이미 improve-or-abstain 구조를 가진다" | SPIBB는 state-action visit count (zeroth-order)를 기반으로 abstention을 결정. DRPO는 action-gradient disagreement geometry (first-order)를 기반으로 하며, abstention 경계가 방향 의존적이다 — count가 충분해도 특정 방향으로의 이동이 게이트 실패할 수 있다 |
| "$R_\nu^{-1}\mu_\nu$는 natural gradient에 불과하다" | $R_\nu$는 Fisher information이 아니라 ensemble gradient uncertainty metric. 이 선택은 Fisher preconditioned update가 아닌, uncertainty가 큰 action 방향의 이동을 직접 억제하는 matched robust optimization에서 나온다 — §3.1.4와 Supplementary 참조 |

---

## Supplementary: Decoupled C–H Geometry

Matched case ($H = C = R$) 외에 $C, H \succ 0$이 다를 때:

$$V_\text{gen}^* := \max_{\delta^\top H\,\delta \leq \eta^2}\;\min_{(g-\mu)^\top C^{-1}(g-\mu) \leq \rho^2} g^\top\delta = \eta\,\|g_\text{wc}\|_{H^{-1}}$$

$g_\text{wc} := \operatorname{argmin}_{g \in \mathcal{U}_C} \frac{1}{2}g^\top H^{-1}g$ (유일). $0 \notin \mathcal{U}_C$이면 $\delta^* = \eta H^{-1}g_\text{wc}/\|g_\text{wc}\|_{H^{-1}}$이나 algebraic closed form이 일반적으로 없다. $0 \in \mathcal{U}_C$이면 $V^*=0$이며 $\delta^*=0$이 optimizer이지만 boundary에서 유일하지 않을 수 있다.

Matched case ($H=C=R$, $\sqrt{T_R}>\rho$)에서 $g_\text{wc} = (1-\rho/\sqrt{T_R})\mu$가 되어 DRPO closed form이 나온다.

**Numerical solution.** When $0\notin\mathcal U_C$, the ellipsoidal constraint is active at $g_\mathrm{wc}$. The KKT conditions give

$$
\left(H^{-1}+\lambda C^{-1}\right)g_\mathrm{wc}
=
\lambda C^{-1}\mu,
\qquad
\lambda>0,
$$

and hence

$$
g_\mathrm{wc}(\lambda)
=
\left(H^{-1}+\lambda C^{-1}\right)^{-1}
\lambda C^{-1}\mu.
$$

The scalar multiplier $\lambda$ is chosen so that

$$
\bigl(g_\mathrm{wc}(\lambda)-\mu\bigr)^\top
C^{-1}
\bigl(g_\mathrm{wc}(\lambda)-\mu\bigr)
=
\rho^2.
$$

Thus, although the decoupled problem generally lacks the matched case's algebraic closed form, it can typically be solved through a one-dimensional root-finding problem for the dual multiplier $\lambda$, together with linear-system solves.

---

## Document Status and Remaining Work

### A. Status of the Mathematical Theory

The conditional mathematical framework in this note is complete for the stated scope. In particular, the note establishes:

* the matched-geometry robust action-shift solution and gate;
* pointwise calibrated linear and nonlinear statewise bounds;
* the exact location-family bridge and conditional global performance bound;
* the deterministic execution-filtered specialization;
* old-occupancy and marginal-calibration variants under their stated additional assumptions; and
* the distinction between the ideal functional operator, deployed pipeline quantities, and neural realization error.

These results are conditional on their explicitly stated assumptions. The unresolved items below concern the choice, estimation, implementation, or empirical validation of the theoretical inputs; they are not missing steps in the proofs above.

### B. Open Algorithm-Design Decisions

1. **Risk-geometry construction $\mathcal C$.**
   Select among trace-normalized covariance, shrinkage toward $I$, spectral flooring, Ledoit–Wolf-type estimation, or another admissible construction. The selected construction must specify its normalization, eigenvalue regularization, numerical-validity rule, and reward-scale behavior.

2. **Practical gate threshold $\tilde\rho_{\mathrm{gate}}$.**
   Specify whether the threshold is:

   * an oracle-relative calibrated radius;
   * a proxy-calibrated threshold;
   * a factorized threshold $c_\alpha s_{\mathrm{disp}}(s)$; or
   * a heuristic self-normalized ensemble threshold.

   Certificate terminology must be used only when the corresponding oracle-relative coverage is established.

3. **Validity rule $\mathcal V$.**
   Specify the thresholds for empirical scale, effective rank, leverage, ensemble collapse, Cholesky success, spectral floor, and condition number. If active-state concentrability is to be controlled in an offline setting, the validity rule must additionally include an explicit data-support condition.

4. **Non-execution behavior and fallback update.**
   Decide whether invalid, gate-failing, or infeasible states receive:

   * zero-shift keepalive;
   * no direct actor loss;
   * masked behavior cloning; or
   * another fallback.

   Any fallback that changes the policy outside the execution set lies outside the current ideal global certificate unless separately analyzed.

5. **Neural realization and safeguards.**
   Specify the number and size of actor optimization steps, realization-error tolerance, action-bound checks, uncertified-leakage handling, rollback aggregation rule, and rollback threshold.

6. **Policy and action parameterization.**
   Decide between identity-output deterministic actors, deterministic tanh actors with post-squash distillation, stochastic policies, and other candidate parameterizations. Each choice must be matched to the relevant bridge, feasibility, and realization assumptions.

### C. Open Experimental Decisions

1. Offline, online, or another interaction setting.
2. TD3, SAC, or another backbone.
3. Ensemble size and diversity mechanism.
4. Environment and action-dimensionality range.
5. Geometry and gate ablations.
6. Threshold tuning and matched-activation-rate controls.
7. Calibration, validity, activation, execution, realization, and leakage diagnostics.

These choices must be determined from a clean implementation and prospective pilot. Previous experimental results are not used as evidence for selecting them.

### D. Optional Future Theoretical Extensions

The following extensions are not required for the current theory note:

1. A finite-sample construction proving P-Cal, U-Cal, or M-Cal for a specific critic-training and calibration protocol.
2. A theory connecting the validity rule or support score to active-state concentrability.
3. An operational nonlinear realized-shift certificate based on a validated upper bound for $L(s)$.
4. Iterated multi-update guarantees with conditional calibration budgets across update rounds.
5. Global guarantees for squashed stochastic policies or other non-translation policy families.
6. A formal comparison between matched and decoupled uncertainty/displacement geometries beyond the supplementary optimization characterization.

### E. Paper-Preparation Work

The following work concerns presentation rather than completion of the mathematical theory:

1. Compress the regularity assumptions for a paper-facing main text.
2. Move auxiliary global variants and technical measure-theoretic details to an appendix where appropriate.
3. Select the central empirical narrative after the pilot determines whether geometry, abstention, or their combination drives the result.
4. Separate reviewer-risk notes from the final paper manuscript.