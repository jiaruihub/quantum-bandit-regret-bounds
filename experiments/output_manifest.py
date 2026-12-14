"""Source and artifact hashes, atomic run state, and verified output reads."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import experiment_config as C
from experiment_io import write_json
from numerical_diagnostics import experiment_metadata


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(source_dir) -> dict[str, str]:
    root = Path(source_dir)
    files = sorted(root.glob("*.py")) + sorted((root / "tests").glob("*.py"))
    return {path.relative_to(root).as_posix(): sha256(path) for path in files}


def configuration(trials) -> dict:
    def encode(value):
        if isinstance(value, Fraction):
            return str(value)
        if isinstance(value, (tuple, list)):
            return [encode(item) for item in value]
        return value

    values = {
        name: encode(value)
        for name, value in vars(C).items()
        if name.isupper() and isinstance(value, (str, int, float, tuple, list, Fraction))
    }
    return dict(values, requested_trials=trials)


class RunManifest:
    def __init__(self, output_dir=None, source_dir=None, trials=C.MAIN_TRIALS):
        self.output_dir = Path(output_dir or C.OUT_DIR).resolve()
        self.source_dir = Path(source_dir or C.CODES_DIR).resolve()
        self.path = self.output_dir / "manifest.json"
        self.data = dict(
            schema="controlled_outputs/2",
            run_id=uuid4().hex,
            state="running",
            started_utc=utc_now(),
            configuration=configuration(trials),
            source_sha256=source_hashes(self.source_dir),
            artifacts={},
            steps={},
            **experiment_metadata(),
        )
        self.data["query_budgets"] = {
            "A1_B_C": "normalized_interface",
            "A2": "explicit_finite_schedule",
        }
        self.write()

    @property
    def run_id(self):
        return self.data["run_id"]

    def write(self):
        write_json(self.path, self.data, atomic=True)

    def register(self, paths):
        for path in paths:
            path = Path(path).resolve()
            name = path.relative_to(self.output_dir).as_posix()
            self.data["artifacts"][name] = dict(
                sha256=sha256(path),
                size_bytes=path.stat().st_size,
            )
        self.write()

    def finish(self, state, error=None):
        self.data.update(state=state, finished_utc=utc_now())
        if error is not None:
            self.data["error"] = str(error)
        self.write()


def checked_artifact(path, run_id=None, output_dir=None, source_dir=None):
    root = Path(output_dir or C.OUT_DIR).resolve()
    source = Path(source_dir or C.CODES_DIR).resolve()
    path = Path(path).resolve()
    name = path.relative_to(root).as_posix()
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if run_id is not None:
        if data["run_id"] != run_id or data["state"] != "running":
            raise ValueError("artifact does not belong to the active run")
    elif data["state"] not in ("completed", "completed_with_errors"):
        raise ValueError("run is incomplete; refusing stale output")
    record = data["artifacts"].get(name)
    if record is None or sha256(path) != record["sha256"]:
        raise ValueError(f"unlisted or changed output: {name}")
    for relative, expected in data["source_sha256"].items():
        stored_source = (source / relative).resolve()
        stored_source.relative_to(source)
        if not stored_source.is_file() or sha256(stored_source) != expected:
            raise ValueError(f"source changed since output generation: {relative}")
    if set(source_hashes(source)) != set(data["source_sha256"]):
        raise ValueError("source changed since output generation: source file set differs")
    return path
