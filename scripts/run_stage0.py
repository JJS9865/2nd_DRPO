from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drpo.config import sha256_file
from drpo.errors import Stage0Failure
from drpo.stage0_report import Stage0AggregateReport, write_report
from drpo.stage0_runner import Stage0RunConfig, Stage0Runner, implementation_commit


def main() -> int:
    parser=argparse.ArgumentParser(description="Run binding base-TD3 Stage 0 only")
    parser.add_argument("--output",default="artifacts/stage0")
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1])
    args=parser.parse_args()
    if args.seeds != [0,1]: raise SystemExit("binding Stage 0 seeds must be exactly: 0 1")
    root=ROOT; output=(root/args.output).resolve(); started=time.monotonic(); reports=[]
    for seed in args.seeds:
        seed_started=time.monotonic()
        with Stage0Runner(root,seed,output/f"seed_{seed}",Stage0RunConfig()) as runner:
            try: reports.append(runner.run())
            except Stage0Failure as failure: reports.append(runner.failure_report(failure,time.monotonic()-seed_started))
    config=reports[0].expected
    aggregate=Stage0AggregateReport(1,"Stage 0","PASS" if all(r.status=="PASS" for r in reports) else "FAIL",implementation_commit(root),"7475b00c86e40dbc52c230b8bc8c8a9bb9a33255:original_td3",sha256_file(root/"configs/environment_manifest.yaml"),{"implementation_spec":sha256_file(root/"docs/DRPO_implementation_spec.md"),"pilot_protocol":sha256_file(root/"docs/DRPO_pilot_protocol.md"),"theory":sha256_file(root/"docs/DRPO_theory_unified.md")},"PYTHONDONTWRITEBYTECODE=1 conda run -n jiseok python scripts/run_stage0.py --seeds 0 1 --output artifacts/stage0","cpu",Stage0RunConfig().__dict__,reports,time.monotonic()-started)
    write_report(output/"stage0_report.yaml",aggregate); return 0 if aggregate.status=="PASS" else 1


if __name__=="__main__": raise SystemExit(main())
