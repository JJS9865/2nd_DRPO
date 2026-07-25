from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from drpo.errors import Stage0Failure
from drpo.stage0_report import Stage0AggregateReport, read_report, write_report
from drpo.stage0_runner import Stage0RunConfig, Stage0Runner


ROOT = Path(__file__).resolve().parents[1]


class Stage0RunnerTests(unittest.TestCase):
    def test_01_construct_and_reset_walker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, Stage0Runner(ROOT, 0, Path(tmp), Stage0RunConfig(environment_steps=1, start_timesteps=1, batch_size=4, evaluation_frequency=1, evaluation_episodes=1, replay_capacity=16), test_mode=True) as runner:
            observation, _ = runner.env.reset(seed=0)
            self.assertEqual(observation.shape, (17,)); self.assertTrue(np.isfinite(observation).all()); self.assertEqual(runner.device.type, "cpu")

    def test_02_short_run_counts_evaluation_checkpoint_and_base_only(self) -> None:
        config = Stage0RunConfig(environment_steps=4, start_timesteps=2, batch_size=4, policy_frequency=2, evaluation_frequency=4, evaluation_episodes=1, replay_capacity=32)
        with tempfile.TemporaryDirectory() as tmp, Stage0Runner(ROOT, 3, Path(tmp), config, test_mode=True) as runner:
            self.assertFalse(runner.geometry_components_present)
            report = runner.run()
            self.assertEqual(report.status, "PASS")
            self.assertEqual(report.observed["critic_optimizer_steps"], 2)
            self.assertEqual(report.observed["actor_optimizer_steps"], 1)
            self.assertEqual(report.observed["critic_target_updates"], 1)
            self.assertEqual(report.observed["actor_target_updates"], 1)
            self.assertEqual(report.evaluation_steps, [0, 4])
            self.assertEqual(report.counters.evaluation_episodes, 2)
            self.assertTrue(report.checkpoint_roundtrip_exact_equal)
            self.assertEqual(report.checkpoint_roundtrip_max_action_error, 0.0)
            self.assertTrue(report.geometry_rng_streams_unchanged)

    def test_03_nonfinite_detection_is_structured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, Stage0Runner(ROOT, 0, Path(tmp), Stage0RunConfig(environment_steps=1, start_timesteps=1, batch_size=4, evaluation_frequency=1, evaluation_episodes=1, replay_capacity=16), test_mode=True) as runner:
            with self.assertRaises(Stage0Failure) as caught:
                runner._finite("critic_loss", np.asarray(np.nan), 17)
            self.assertEqual(caught.exception.step, 17); self.assertEqual(caught.exception.quantity, "critic_loss")

    def test_04_action_bound_detection_is_structured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, Stage0Runner(ROOT, 0, Path(tmp), Stage0RunConfig(environment_steps=1, start_timesteps=1, batch_size=4, evaluation_frequency=1, evaluation_episodes=1, replay_capacity=16), test_mode=True) as runner:
            with self.assertRaises(Stage0Failure) as caught:
                runner._bounded_action(np.full(6, 1.01), 23, "training_actions")
            self.assertEqual(caught.exception.step, 23); self.assertEqual(caught.exception.quantity, "training_actions"); self.assertGreater(runner.health.action_upper_violation_max, 0)

    def test_05_report_serialization_all_fields(self) -> None:
        config = Stage0RunConfig(environment_steps=2, start_timesteps=1, batch_size=2, policy_frequency=2, evaluation_frequency=2, evaluation_episodes=1, replay_capacity=8)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path=Path(tmp)
            with Stage0Runner(ROOT, 5, tmp_path/"seed_5", config, test_mode=True) as runner:
                seed_report=runner.run()
            aggregate=Stage0AggregateReport(1,"Stage 0","PASS","test-commit","source:original_td3","manifest",{"implementation_spec":"a","pilot_protocol":"b","theory":"c"},"test command","cpu",config.__dict__,[seed_report],seed_report.elapsed_seconds)
            report_path=tmp_path/"stage0_report.yaml"; write_report(report_path,aggregate); loaded=read_report(report_path)
            self.assertEqual(loaded["status"],"PASS"); self.assertEqual(loaded["seed_reports"][0]["expected"],seed_report.expected); self.assertIn("checkpoint_roundtrip_exact_equal",loaded["seed_reports"][0]); self.assertFalse(loaded["stage0_results_reusable_as_later_training_data"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
