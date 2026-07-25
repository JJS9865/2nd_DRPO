from __future__ import annotations

from enum import StrEnum


class HaltCode(StrEnum):
    ABORT_UNRESOLVED_STATIC_FIELD = "ABORT_UNRESOLVED_STATIC_FIELD"
    HALT_EPS_SCALE_FIT_FAILURE = "HALT_EPS_SCALE_FIT_FAILURE"
    HALT_SUBSTRATE_NONSTATIONARY = "HALT_SUBSTRATE_NONSTATIONARY"
    HALT_MATCHED_RATE_FIT_FAILURE = "HALT_MATCHED_RATE_FIT_FAILURE"
    HALT_ANT_SUBSTRATE_TRANSFER_FAILURE = "HALT_ANT_SUBSTRATE_TRANSFER_FAILURE"
    HALT_OPERATOR_USEFULNESS_FAILURE = "HALT_OPERATOR_USEFULNESS_FAILURE"
    HALT_STAGE3A_GATE_FAILURE = "HALT_STAGE3A_GATE_FAILURE"
    HALT_STAGE3B_REALIZATION_FAILURE = "HALT_STAGE3B_REALIZATION_FAILURE"
    HALT_TIER1_FAILURE = "HALT_TIER1_FAILURE"
    HALT_GPU_PREFLIGHT_REQUIRED = "HALT_GPU_PREFLIGHT_REQUIRED"
    HALT_STAGE0_MECHANICAL_FAILURE = "HALT_STAGE0_MECHANICAL_FAILURE"


class PilotHalt(RuntimeError):
    def __init__(self, code: HaltCode, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code.value}: {detail}")


class Stage0Failure(PilotHalt):
    def __init__(self, step: int, quantity: str, detail: str) -> None:
        self.step = step
        self.quantity = quantity
        super().__init__(HaltCode.HALT_STAGE0_MECHANICAL_FAILURE, f"step={step} quantity={quantity}: {detail}")
