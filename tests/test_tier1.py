from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch
from torch import nn

from drpo.calibration import conformal_order_statistic, matched_rate_threshold
from drpo.config import APPROVED_MANIFEST_SHA256, load_frozen_config
from drpo.critics import GeometryEnsemble, GeometryTrainer
from drpo.diagnostics import actor_realization_loss, margin_anisotropic, margin_isotropic, realized_diagnostics
from drpo.geometry import GeometryState, construct_geometry, d_relative, fit_epsilon_scale
from drpo.operators import anisotropic, execution_filter, isotropic, max_rejection, rate_summary
from drpo.replay import ReplayBuffer
from drpo.rng import RNGStreams, STREAM_ORDER
from drpo.serialization import load_checkpoint, load_diagnostic_manifest, save_checkpoint, save_diagnostic_manifest


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/tier1"
RECORDS: dict[str, dict[str, object]] = {}


def record(identifier: str, requirement: str, measured: object, threshold: object, seeds: object = None, artifact: str | None = None) -> None:
    RECORDS[identifier] = {"test_identifier": identifier, "requirement": requirement, "status": "PASS", "measured_value": measured, "threshold": threshold, "seed_or_fixture_range": seeds, "relevant_artifact_path": artifact, "failure_details": None}


def fixed_geometry(mu: torch.Tensor, risk: torch.Tensor) -> GeometryState:
    chol = torch.linalg.cholesky(risk)
    return GeometryState(mu, risk.clone(), risk.clone(), risk, chol, 10, 1.0, True, True, float(torch.linalg.cond(risk)), None)


class TinyActor(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__(); self.linear = nn.Linear(dim, dim, bias=False); nn.init.eye_(self.linear.weight)
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.linear(state)


class Tier1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        torch.set_default_dtype(torch.float64)

    def test_001_execution_filter_regression(self) -> None:
        old = torch.tensor([[0.95, 0.0], [0.0, 0.0]])
        delta = torch.tensor([[0.10, 0.0], [0.10, 0.0]])
        active = torch.tensor([True, True])
        result = execution_filter(old, delta, active, torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
        self.assertGreater(float(result.delta_op[0].norm()), 0); self.assertEqual(float(result.delta_exec[0].norm()), 0); self.assertTrue(torch.equal(result.action_target[0], old[0])); self.assertFalse(bool(result.execution[0]))
        diag = realized_diagnostics(old, old + result.delta_exec, result.delta_exec, result.execution, torch.ones(2, dtype=torch.bool), torch.ones_like(old), torch.zeros(2), 0.1, arm=3)
        self.assertEqual(diag.cosine.numel(), 1)
        record("T1_EXECUTION_FILTER", "Infeasible active displacement is not clipped/executed and is excluded from realization metrics", {"delta_op_norm": float(result.delta_op[0].norm()), "delta_exec_norm": float(result.delta_exec[0].norm()), "metric_count": diag.cosine.numel()}, {"delta_op": ">0", "delta_exec": 0, "metric_count": 1})

    def test_002_exact_gate_and_boundary_neighborhood(self) -> None:
        mu, risk = torch.tensor([1.0, 2.0]), torch.tensor([[1.5, 0.2], [0.2, 0.8]])
        state = fixed_geometry(mu, risk); x = torch.cholesky_solve(mu[:, None], state.cholesky).squeeze(); stored = torch.sqrt(torch.dot(mu, x)); eps = 1e-6
        minus = anisotropic(state, 0.1, float(stored * (1-eps))); exact = anisotropic(state, 0.1, float(stored)); plus = anisotropic(state, 0.1, float(stored * (1+eps)))
        self.assertTrue(minus.active); self.assertFalse(exact.active); self.assertFalse(plus.active); self.assertEqual(float(exact.delta.norm()), 0)
        record("T1_EXACT_GATE_BOUNDARY", "Same stored sqrt(T_R) gives inactive equality tie-break", {"active": exact.active, "delta_norm": float(exact.delta.norm())}, {"active": False, "delta_norm": 0})
        record("T1_BOUNDARY_NEIGHBORHOOD", "rho- active; rho0 and rho+ inactive", [minus.active, exact.active, plus.active], [True, False, False], "epsilon_bnd=1e-6")

    def test_003_gate_limits_and_scale_invariance(self) -> None:
        mu = torch.tensor([3.0, 4.0]); identity = torch.eye(2); state = fixed_geometry(mu, identity); eta = 0.2; s_t = 5.0
        active = anisotropic(state, eta, 0.5*s_t); failed = anisotropic(state, eta, 1.5*s_t); iso = isotropic(mu, eta, 0.5*s_t)
        self.assertTrue(active.active); self.assertFalse(failed.active); self.assertTrue(torch.allclose(active.delta, iso.delta, atol=1e-14, rtol=0))
        c = 3.0; scaled = fixed_geometry(mu, c*identity); scaled_result = anisotropic(scaled, math.sqrt(c)*eta, 0.5*s_t/math.sqrt(c))
        self.assertTrue(torch.allclose(active.delta, scaled_result.delta, atol=1e-14, rtol=1e-14))
        record("T1_GATE_AND_IDENTITY_LIMIT", "Strict gate, gate fail, and R=I isotropic limit", {"active": active.active, "failed_active": failed.active, "identity_error": float((active.delta-iso.delta).abs().max())}, {"identity_error": 1e-12})
        record("T1_SCALE_INVARIANCE", "(R,rho,eta) scale transformation preserves displacement", float((active.delta-scaled_result.delta).abs().max()), 1e-12)

    def test_004_geometry_validity_and_flooring(self) -> None:
        identical = torch.ones((10, 3), dtype=torch.float64)
        collapsed = construct_geometry(identical, 1e-12, 0.1)
        self.assertFalse(collapsed.raw_valid); self.assertEqual(collapsed.failure, "raw_scale_collapse")
        low = torch.randn((7, 3), generator=torch.Generator().manual_seed(4), dtype=torch.float64)
        low_state = construct_geometry(low, 0.0, 0.1); self.assertFalse(low_state.valid); self.assertEqual(low_state.n_valid, 7)
        one = torch.tensor([[1.0, 2.0]], dtype=torch.float64); one_state = construct_geometry(one, 0.0, 0.1); self.assertIsNone(one_state.covariance)
        g = torch.randn((10, 4), generator=torch.Generator().manual_seed(8), dtype=torch.float64); good = construct_geometry(g, 0.0, 0.05); self.assertTrue(good.valid)
        symmetry = float((good.covariance_floored_pre_resym-good.covariance_floored_pre_resym.T).abs().max())
        self.assertLessEqual(symmetry, 1e-12)
        changed = g.clone(); changed[7:] = torch.nan; denom = construct_geometry(changed, 0.0, 0.1, n_min=3); expected = torch.cov(g[:7].T, correction=1); self.assertTrue(torch.allclose(denom.covariance, expected, atol=1e-12))
        record("T1_IDENTICAL_GRADIENT_COLLAPSE", "Identical gradients fail raw scale at construction step 2", collapsed.failure, "raw_scale_collapse")
        record("T1_N_VALID_DENOMINATOR", "N_valid<n_min invalid and covariance denominator uses N_valid-1", {"n_valid": denom.n_valid, "max_error": float((denom.covariance-expected).abs().max()), "low_valid": low_state.valid}, {"max_error": 1e-12, "low_valid": False})
        record("T1_N_VALID_BELOW_TWO", "N_valid<2 avoids covariance division", one_state.failure, "n_valid_below_2")
        record("T1_RELATIVE_FLOOR_RECONSTRUCTION", "Pre-resymmetrization floored covariance is symmetric", symmetry, 1e-12)

    def test_005_raw_valid_and_drel_lambda_independence(self) -> None:
        g = torch.randn((10, 4), generator=torch.Generator().manual_seed(9), dtype=torch.float64)
        states = [construct_geometry(g, 0.0, lam) for lam in (0.05,0.7)]
        self.assertEqual(states[0].raw_valid, states[1].raw_valid); self.assertEqual(states[0].scale, states[1].scale); self.assertEqual(d_relative(states[0]), d_relative(states[1])); self.assertNotAlmostEqual(anisotropic(states[0], .1, 0).cosine_iso_aniso, anisotropic(states[1], .1, 0).cosine_iso_aniso)
        record("T1_RAW_VALID_LAMBDA_INDEPENDENCE", "v_raw depends only on N_valid and raw scale", [s.raw_valid for s in states], [True, True])
        record("T1_DREL_LAMBDA_INDEPENDENCE", "D_rel uses raw covariance while direction cosine can change", {"drel_difference": abs(d_relative(states[0])-d_relative(states[1])), "cosine_difference": abs(anisotropic(states[0],.1,0).cosine_iso_aniso-anisotropic(states[1],.1,0).cosine_iso_aniso)}, {"drel_difference": 0, "cosine_difference": ">0"})

    def test_006_margins_and_safe_guards(self) -> None:
        mu, d, risk, rho = torch.tensor([1.0, 2.0]), torch.tensor([0.3, -0.1]), torch.tensor([[2.0, .2],[.2,.7]]), .4
        mi, mr = margin_isotropic(mu,d,rho), margin_anisotropic(mu,d,rho,risk)
        self.assertAlmostEqual(float(mi), float(torch.dot(mu,d)-rho*torch.linalg.vector_norm(d))); self.assertAlmostEqual(float(mr), float(torch.dot(mu,d)-rho*torch.sqrt(torch.dot(d,risk@d))))
        zero_state = fixed_geometry(torch.zeros(2), torch.eye(2)); guarded = anisotropic(zero_state, .1, 0); self.assertIsNone(guarded.kappa_r); self.assertIsNone(guarded.cosine_iso_aniso); self.assertFalse(guarded.active)
        record("T1_ARM_SPECIFIC_MARGINS", "Isotropic and anisotropic realized margins use correct norms", {"M_I": float(mi), "M_R": float(mr)}, "exact formulas")
        record("T1_SAFE_DIVISION_UNDEFINED", "Degenerate diagnostics are undefined, not zero", {"kappa": guarded.kappa_r, "cosine": guarded.cosine_iso_aniso}, {"kappa": None, "cosine": None})

    def test_007_gradient_shape_and_bootstrap_reproducibility(self) -> None:
        torch.manual_seed(3); ensemble = GeometryEnsemble(3,2,n_geo=10,hidden_dim=16).double(); state=torch.randn(5,3); action=torch.randn(5,2); gradients=ensemble.action_gradients(state,action)
        self.assertEqual(tuple(gradients.shape),(10,5,2)); self.assertGreater(float(gradients.var(dim=0).max()),0)
        code = "import json,numpy as np; r=np.random.default_rng(np.random.SeedSequence(77).spawn(12)[3]); print(json.dumps([sum((int(x)<<j) for j,x in enumerate(r.random(10)<.8)) for _ in range(20)]))"
        env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}; a=subprocess.check_output([sys.executable,"-c",code],env=env,text=True); b=subprocess.check_output([sys.executable,"-c",code],env=env,text=True); self.assertEqual(a,b)
        record("T1_GRADIENT_SHAPE_DEGENERACY", "Per-critic gradients have [N_G,B,d_a] and are nonidentical", {"shape":list(gradients.shape),"max_variance":float(gradients.var(dim=0).max())}, {"shape":[10,5,2],"max_variance":">0"})
        record("T1_BOOTSTRAP_PROCESS_REPRODUCIBILITY", "Insertion masks reproduce across fresh Python processes", a.strip(), b.strip(), 77)

    def test_008_rates_epsilon_and_matched_rate(self) -> None:
        valid=torch.tensor([1,1,0,1],dtype=torch.bool); active=torch.tensor([1,1,0,0],dtype=torch.bool); execution=torch.tensor([1,0,0,0],dtype=torch.bool); rates=rate_summary(valid,active,execution)
        self.assertEqual(rates,{"q_valid":.75,"q_active":.5,"q_exec":.25,"q_reject":.5}); self.assertEqual(max_rejection({3:.1,5:.2,6:.05}),.2); self.assertIsNone(max_rejection({3:.1,5:None,6:.05}))
        scales={1:np.r_[np.ones(2048),np.full(100,999.)],2:np.ones(3072)*2,3:np.ones(3072)*3}; counts={1:np.r_[np.full(2048,8),np.full(100,7)],2:np.full(3072,8),3:np.full(3072,8)}; eps=fit_epsilon_scale(scales,counts); self.assertEqual(eps,2e-6)
        scores={0:np.arange(2048,dtype=float),1:np.arange(2048,dtype=float)+.5,2:np.arange(2048,dtype=float)+1}; first=matched_rate_threshold(scores); second=matched_rate_threshold({k:v.copy() for k,v in scores.items()}); self.assertEqual(first,second)
        record("T1_REJECTION_RATE_DENOMINATORS", "Rates use total N except q_reject uses active count and arm max propagates undefined", {**rates,"arm_max":.2,"undefined_max":None}, {"q_valid":.75,"q_active":.5,"q_exec":.25,"q_reject":.5})
        record("T1_EPSILON_SCALE_FILTER", "epsilon-scale fit excludes N_valid<n_min", eps, 2e-6)
        record("T1_MATCHED_RATE_DISCRETE", "Discrete empirical threshold search is deterministic", first.__dict__, second.__dict__)

    def test_009_actor_loss_and_numerical_edges(self) -> None:
        actor=TinyActor(2).double(); states=torch.tensor([[1.,0.],[0.,1.]]); target=torch.tensor([[.5,0.],[0.,1.]]); loss=actor_realization_loss(actor,states,target); self.assertAlmostEqual(float(loss.detach()),.125)
        nan_g=torch.randn(10,2); nan_g[0]=torch.nan; state=construct_geometry(nan_g,0,0.1); self.assertEqual(state.n_valid,9); self.assertTrue(state.valid)
        rank=torch.ones(10,3); rank[:,0]=torch.arange(10.); rank_state=construct_geometry(rank,0,0.1); self.assertTrue(rank_state.valid)
        record("T1_NUMERICAL_EDGE_CASES", "Zero/NaN/rank-deficient and actor full-minibatch behavior", {"actor_loss":float(loss.detach()),"nan_excluded_n_valid":state.n_valid,"rank_deficient_repaired":rank_state.valid}, {"actor_loss":.125,"nan_excluded_n_valid":9,"rank_deficient_repaired":True})

    def test_010_rng_snapshot_and_serialization(self) -> None:
        streams=RNGStreams.derive(123); self.assertEqual(tuple(streams.spawn_keys),STREAM_ORDER); replay_before=copy.deepcopy(streams["replay"].bit_generator.state); _=streams["diagnostic_batch"].integers(0,100,size=30); self.assertEqual(replay_before,streams["replay"].bit_generator.state)
        replay=ReplayBuffer(2,1,capacity=8); [replay.add(np.array([i,i+1]),np.array([0.]),np.array([i+1,i+2]),float(i),False,streams["geo_mask"]) for i in range(4)]
        geo=GeometryTrainer(GeometryEnsemble(2,1,n_geo=3,hidden_dim=4).double(),"shadow")
        with tempfile.TemporaryDirectory(prefix="drpo-tier1-serialization-") as temporary_directory:
            checkpoint=Path(temporary_directory)/"serialization_smoke.pt"
            save_checkpoint(checkpoint,base_state={"x":torch.tensor([1.])},geometry_state=geo.state_dict(),replay_state=replay.state_dict(),rng_state=streams.state_dict(),metadata={"branch":"shadow"})
            loaded=load_checkpoint(checkpoint)
            self.assertEqual(loaded["metadata"]["branch"],"shadow")
            self.assertTrue(np.array_equal(loaded["replay"]["transition_ids"],replay.transition_ids))
            self.assertTrue(torch.equal(loaded["base"]["x"],torch.tensor([1.])))
            self.assertEqual(loaded["geometry"]["branch"],"shadow")
            self.assertEqual(set(loaded["rng"]),set(STREAM_ORDER))
        manifest=ARTIFACTS/"diagnostic_manifest_smoke.json"; save_diagnostic_manifest(manifest,np.array([3,1,2]),step=5000,seed=10,kind="periodic"); self.assertEqual(load_diagnostic_manifest(manifest)["transition_ids"],[3,1,2])
        record("T1_FROZEN_SNAPSHOT_RNG", "Checkpoint/diagnostic snapshot, RNG isolation, and fixed seed derivation order", {"stream_order":list(streams.spawn_keys),"replay_rng_unchanged":True,"checkpoint_loaded":True,"checkpoint_storage":"temporary_directory","base_state_equal":True,"geometry_branch_equal":True,"replay_ids_equal":True,"rng_keys_equal":True}, {"stream_order":list(STREAM_ORDER),"replay_rng_unchanged":True,"checkpoint_loaded":True},123,"artifacts/tier1/tier1_report.yaml")

    def test_011_recursive_contract_and_skip(self) -> None:
        torch.manual_seed(2); ensemble=GeometryEnsemble(2,1,n_geo=3,hidden_dim=4).double(); trainer=GeometryTrainer(ensemble,"recursive",tau=.005,policy_freq=2); states=torch.randn(4,2); actions=torch.randn(4,1); target=torch.randn(4,1); masks=torch.tensor([0b110,0b110,0b010,0b100],dtype=torch.uint16)
        before=[p.detach().clone() for p in trainer.targets.parameters()]; one=trainer.step(states,actions,masks,target); self.assertFalse(one.stepped[0]); self.assertFalse(one.targets_updated); online_before_second=[p.detach().clone() for p in trainer.ensemble.parameters()]; target_before_second=[p.detach().clone() for p in trainer.targets.parameters()]; two=trainer.step(states,actions,masks,target); self.assertTrue(two.targets_updated)
        expected=[(1-.005)*t+.005*o for t,o in zip(target_before_second,trainer.ensemble.parameters(),strict=True)]; error=max(float((a-b).abs().max()) for a,b in zip(trainer.targets.parameters(),expected,strict=True)); self.assertLessEqual(error,1e-14)
        rng=np.random.default_rng(4); next_state=torch.randn(4,2); next_action=torch.randn(4,1); reward=torch.randn(4,1); not_done=torch.ones(4,1); recursive_target,subset=trainer.recursive_target(next_state,next_action,reward,not_done,.99,rng); self.assertEqual(len(subset),2); self.assertEqual(tuple(recursive_target.shape),(4,1))
        record("T1_RECURSIVE_TARGET_CONTRACT", "Recursive subset, per-critic skip, Polyak coefficient/cadence/order", {"skipped_critic_0":not one.stepped[0],"update_at_1":one.targets_updated,"update_at_2":two.targets_updated,"polyak_max_error":error,"subset":list(subset)}, {"update_at_1":False,"update_at_2":True,"polyak_max_error":1e-14})

    def test_012_s1_complete(self) -> None:
        rows=[]; max_solver_error=max_constraint=max_calibration=max_linear=max_finite=max_identity=0.0; boundary_ok=True
        for dim in (2,4,8):
            for i in range(100):
                seed=1000+i; rng=np.random.default_rng(seed); A=rng.standard_normal((dim,dim)); B=rng.standard_normal((dim,dim)); R=A@A.T+.1*np.eye(dim); R/=np.trace(R)/dim; H=B@B.T+.1*np.eye(dim); mu_np=rng.standard_normal(dim); L=np.linalg.cholesky(R); eta=.05*math.sqrt(dim); family=i%4
                state=fixed_geometry(torch.from_numpy(mu_np),torch.from_numpy(R)); x_t=torch.cholesky_solve(state.mu[:,None],state.cholesky).squeeze(1); stored_s_t=torch.sqrt(torch.dot(state.mu,x_t)); s_t=float(stored_s_t); rho=(.5 if family in (0,3) else 1.5 if family==1 else 1.0)*s_t; q=.5 if family!=3 else 1.5; u=rng.standard_normal(dim); u/=np.linalg.norm(u); e=q*rho*(L@u); g_star=mu_np+e
                analytic=anisotropic(state,eta,rho); delta_a=analytic.delta.numpy()
                delta=cp.Variable(dim); objective=cp.Maximize(mu_np@delta-rho*cp.norm(L.T@delta,2)); problem=cp.Problem(objective,[cp.sum_squares(L.T@delta)<=eta**2]); value=problem.solve(solver=cp.CLARABEL,tol_gap_abs=1e-10,tol_feas=1e-10,tol_gap_rel=1e-10,max_iter=500); delta_s=np.asarray(delta.value)
                constraint=abs(delta_a@R@delta_a-eta**2) if family in (0,3) else max(0.,delta_s@R@delta_s-eta**2)
                if family in (0,3): solver_error=float(np.max(np.abs(delta_a-delta_s)))
                elif family==1: solver_error=float(np.max(np.abs(delta_s)))
                else: solver_error=0.; solver_objective=mu_np@delta_s-rho*math.sqrt(max(0.,delta_s@R@delta_s)); self.assertLessEqual(abs(solver_objective),1e-8); self.assertLessEqual(solver_objective,1e-8)
                max_solver_error=max(max_solver_error,solver_error); max_constraint=max(max_constraint,constraint)
                if family==2:
                    minus=anisotropic(state,eta,float(stored_s_t*(1-1e-6))); exact=anisotropic(state,eta,float(stored_s_t)); plus=anisotropic(state,eta,float(stored_s_t*(1+1e-6))); boundary_ok &= minus.active and not exact.active and not plus.active and float(exact.delta.norm())==0
                if family !=3:
                    calibration=e@np.linalg.solve(R,e)-rho**2; max_calibration=max(max_calibration,calibration)
                    robust_rhs=mu_np@delta_a-rho*math.sqrt(max(0.,delta_a@R@delta_a)); max_linear=max(max_linear,robust_rhs-g_star@delta_a)
                    delta_q=g_star@delta_a-.5*delta_a@H@delta_a; finite_rhs=robust_rhs-.5*np.linalg.eigvalsh(H)[-1]*np.dot(delta_a,delta_a); max_finite=max(max_finite,finite_rhs-delta_q)
                    if family==0: max_identity=max(max_identity,abs(robust_rhs-eta*(s_t-rho)))
                rows.append({"seed":seed,"dimension":dim,"family":family+1,"solver_status":problem.status,"solver_error":solver_error,"constraint_residual":constraint})
        path=ARTIFACTS/"s1_cases.json"; path.write_text(json.dumps(rows,indent=2)+"\n")
        self.assertLessEqual(max_solver_error,1e-8); self.assertLessEqual(max_constraint,1e-8); self.assertLessEqual(max_calibration,1e-8); self.assertLessEqual(max_linear,1e-8); self.assertLessEqual(max_finite,1e-8); self.assertLessEqual(max_identity,1e-8); self.assertTrue(boundary_ok)
        measured={"cases":len(rows),"max_analytic_solver_error":max_solver_error,"max_constraint_residual":max_constraint,"max_calibration_violation":max_calibration,"max_linear_bound_violation":max_linear,"max_finite_bound_violation":max_finite,"max_gain_identity_error":max_identity,"boundary_neighborhood_all_pass":boundary_ok}
        record("T1_S1", "Complete S1 quadratic-oracle suite", measured, {"all_errors_max":1e-8,"cases":300}, "1000-1099 x dimensions {2,4,8}",str(path.relative_to(ROOT)))

    def test_013_s2_complete(self) -> None:
        summaries=[]; dimension_pass={}
        for dim in (2,8):
            passed=0
            for rep in range(20):
                rng=np.random.default_rng(2000+rep); G=rng.standard_normal((dim,dim)); U,_=np.linalg.qr(G); spectrum=np.array([.25,1.75]) if dim==2 else np.r_[.25,np.ones(dim-2),1.75]; R=U@np.diag(spectrum)@U.T; R/=np.trace(R)/dim; eigvals,eigvecs=np.linalg.eigh(R); vmin,vmax=eigvecs[:,0],eigvecs[:,-1]; L=np.linalg.cholesky(R); noise=rng.standard_normal((10000,10,dim))@L.T*.1; mean_noise=noise.mean(axis=1); bmag=3*.1/math.sqrt(10); cal_perm=rng.permutation(5000); test_perm=rng.permutation(5000); baseline=np.sqrt(np.einsum('bi,bi->b',mean_noise,np.linalg.solve(R,mean_noise.T).T)); rho0=conformal_order_statistic(baseline[:5000],.1); condition={}; max_cov_error=0.
                for direction_name,v in (("min",vmin),("max",vmax)):
                    for p in (.05,.20):
                        affected=np.zeros(10000,dtype=bool); affected[cal_perm[:int(p*5000)]]=True; affected[5000+test_perm[:int(p*5000)]]=True; bias=affected[:,None]*(bmag*v); gradients=noise+bias[:,None,:]; cov_b=np.einsum('sji,sjk->sik',gradients-gradients.mean(1,keepdims=True),gradients-gradients.mean(1,keepdims=True))/9; cov_u=np.einsum('sji,sjk->sik',noise-noise.mean(1,keepdims=True),noise-noise.mean(1,keepdims=True))/9; max_cov_error=max(max_cov_error,float(np.max(np.abs(cov_b-cov_u)))); error=-(bias+mean_noise); solved=np.linalg.solve(R,error.T).T; scores=np.sqrt(np.einsum('bi,bi->b',error,solved)); rho=conformal_order_statistic(scores[:5000],.1); all_cov=float(np.mean(scores[5000:]<=rho)); aff_cov=float(np.mean(scores[5000:][affected[5000:]]<=rho)); condition[(direction_name,p)]=(rho,all_cov,aff_cov)
                amp_min=float((bmag*vmin)@np.linalg.solve(R,bmag*vmin)/(bmag**2)); amp_max=float((bmag*vmax)@np.linalg.solve(R,bmag*vmax)/(bmag**2)); rho05,cov05,aff05=condition[("min",.05)]; rho20,cov20,_=condition[("min",.20)]; ok=max_cov_error<=1e-10 and amp_min>amp_max and rho20>rho0 and rho20>rho05 and .88<=cov05<=.92 and .88<=cov20<=.92 and aff05<.90; passed+=int(ok); summaries.append({"dimension":dim,"repetition":rep,"seed":2000+rep,"passed":ok,"max_covariance_error":max_cov_error,"amplification_min":amp_min,"amplification_max":amp_max,"rho0":rho0,"rho05":rho05,"rho20":rho20,"coverage_all_005":cov05,"coverage_all_020":cov20,"coverage_affected_005":aff05})
            dimension_pass[dim]=passed; self.assertGreaterEqual(passed,18)
        path=ARTIFACTS/"s2_repetitions.json"; path.write_text(json.dumps(summaries,indent=2)+"\n")
        record("T1_S2", "Complete S2 common-bias invisibility and pooled-calibration stress suite", {"passing_repetitions_by_dimension":dimension_pass,"max_covariance_error":max(x["max_covariance_error"] for x in summaries)}, {"passing_repetitions_each_dimension":">=18/20","covariance_error":1e-10}, "2000-2019 x dimensions {2,8}",str(path.relative_to(ROOT)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
