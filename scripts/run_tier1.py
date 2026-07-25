from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import test_tier1


def main() -> int:
    output = ROOT / "artifacts/tier1"
    output.mkdir(parents=True, exist_ok=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_tier1)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    expected = {
        "T1_EXECUTION_FILTER", "T1_EXACT_GATE_BOUNDARY", "T1_BOUNDARY_NEIGHBORHOOD",
        "T1_GATE_AND_IDENTITY_LIMIT", "T1_SCALE_INVARIANCE", "T1_IDENTICAL_GRADIENT_COLLAPSE",
        "T1_N_VALID_DENOMINATOR", "T1_N_VALID_BELOW_TWO", "T1_RAW_VALID_LAMBDA_INDEPENDENCE",
        "T1_DREL_LAMBDA_INDEPENDENCE", "T1_ARM_SPECIFIC_MARGINS", "T1_GRADIENT_SHAPE_DEGENERACY",
        "T1_BOOTSTRAP_PROCESS_REPRODUCIBILITY", "T1_SAFE_DIVISION_UNDEFINED",
        "T1_RELATIVE_FLOOR_RECONSTRUCTION", "T1_REJECTION_RATE_DENOMINATORS",
        "T1_EPSILON_SCALE_FILTER", "T1_MATCHED_RATE_DISCRETE", "T1_S1", "T1_S2",
        "T1_NUMERICAL_EDGE_CASES", "T1_FROZEN_SNAPSHOT_RNG", "T1_RECURSIVE_TARGET_CONTRACT",
    }
    missing = sorted(expected - set(test_tier1.RECORDS))
    for identifier in missing:
        test_tier1.RECORDS[identifier] = {"test_identifier": identifier, "requirement": "binding Tier-1 item", "status": "FAIL", "measured_value": None, "threshold": None, "seed_or_fixture_range": None, "relevant_artifact_path": None, "failure_details": "test did not complete or emit a result"}
    overall = result.wasSuccessful() and not missing and all(row["status"] == "PASS" for row in test_tier1.RECORDS.values())
    report = {"format_version": 1, "tier": "Tier 1", "overall_status": "PASS" if overall else "FAIL", "aggregate_pass_rate_used": False, "all_items_must_pass": True, "approved_manifest_sha256": "be7c88666e022b7ff593857b14e4d7921f7be5555842b0620a1190c508bc1064", "test_command": "PYTHONDONTWRITEBYTECODE=1 conda run -n jiseok python scripts/run_tier1.py", "unittest_summary": {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped)}, "results": [test_tier1.RECORDS[key] for key in sorted(test_tier1.RECORDS)]}
    # JSON is valid YAML 1.2 and avoids adding a runtime dependency solely for report emission.
    (output / "tier1_report.yaml").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
