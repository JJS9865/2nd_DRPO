from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import HaltCode, PilotHalt


APPROVED_MANIFEST_SHA256 = "be7c88666e022b7ff593857b14e4d7921f7be5555842b0620a1190c508bc1064"


@dataclass(frozen=True)
class FrozenConfig:
    root: Path
    manifest_path: Path
    source_commit: str
    reference_subtree: str
    implementation_spec: Path
    pilot_protocol: Path
    theory: Path
    walker2d_id: str
    ant_id: str
    batch_size: int
    tau: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _quoted(text: str, key: str) -> str:
    matches = re.findall(rf"^\s*{re.escape(key)}:\s*[\"']([^\"']+)[\"']\s*$", text, re.MULTILINE)
    if not matches:
        raise PilotHalt(HaltCode.ABORT_UNRESOLVED_STATIC_FIELD, f"manifest field missing: {key}")
    return matches[-1]


def load_frozen_config(root: Path, expected_manifest_sha256: str = APPROVED_MANIFEST_SHA256) -> FrozenConfig:
    root = root.resolve()
    manifest = root / "configs/environment_manifest.yaml"
    actual = sha256_file(manifest)
    if actual != expected_manifest_sha256:
        raise PilotHalt(HaltCode.ABORT_UNRESOLVED_STATIC_FIELD, f"manifest SHA-256 {actual} != approved {expected_manifest_sha256}")
    text = manifest.read_text()
    if _quoted(text, "audit_status") != "PASS":
        raise PilotHalt(HaltCode.ABORT_UNRESOLVED_STATIC_FIELD, "manifest audit_status is not PASS")
    source_commit = _quoted(text, "parent_repository_source_commit")
    subtree = _quoted(text, "reference_subtree_path")
    docs = {
        "implementation": root / "docs/DRPO_implementation_spec.md",
        "protocol": root / "docs/DRPO_pilot_protocol.md",
        "theory": root / "docs/DRPO_theory_unified.md",
    }
    expected_hashes = re.findall(r'^\s*sha256:\s*"([0-9a-f]{64})"\s*$', text, re.MULTILINE)[:3]
    for path, expected in zip(docs.values(), expected_hashes, strict=True):
        if sha256_file(path) != expected:
            raise PilotHalt(HaltCode.ABORT_UNRESOLVED_STATIC_FIELD, f"frozen spec hash mismatch: {path}")
    result = subprocess.run(["git", "diff", "--quiet", source_commit, "--", subtree, *map(str, docs.values())], cwd=root, check=False)
    if result.returncode != 0:
        raise PilotHalt(HaltCode.ABORT_UNRESOLVED_STATIC_FIELD, "pinned source/spec scope differs from source commit")
    return FrozenConfig(root, manifest, source_commit, subtree, docs["implementation"], docs["protocol"], docs["theory"], "Walker2d-v5", "Ant-v5", 256, 0.005)
