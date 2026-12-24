"""Publish and import the selected ERM's neutral runtime, never a live producer."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from binradar import binradar_setup, observation_plan, paths
from binradar import binradar_taosc_predicates as predicates

from .dataset import _load_runtime_manifest, bound_path, canonical, read_json, sha256
from .preparation import _check_map


def selection_inputs(selection: dict) -> dict[str, str]:
    return {item["path"]: item["sha256"] for item in selection["artifacts"].values()
            if Path(item["path"]).parts[0] not in ("out", "trials", "concrete")}


# v2 requires the finding-stop-aware live producer contract.
PREPARED_VERSION = 2


def build_identity() -> dict:
    """Bind embedded runtime inputs and the compatibility of the prepared layout."""
    sources = (paths.BRPATCH_SOURCE, paths.BRPATCH_CACHED_SOURCE, paths.BR_OBSERVATION_SOURCE)
    return {'prepared_version': PREPARED_VERSION, **{path.name: sha256(path) for path in sources}}


def _versioned_build(build):
    legacy = {'binradar_setup.py', 'binradar_config.py', 'binradar_utils.py',
              'binradar_taosc_predicates.py', 'observation_plan.py', 'paths.py'}
    if not isinstance(build, dict) or 'prepared_version' in build or not legacy.issubset(build):
        return build
    return {'prepared_version': 1, **{k: v for k, v in build.items() if k not in legacy}}


def _inventory(selection: dict, plan_sha256: str) -> dict[str, str | None]:
    # Only these setup outputs can replace selected inputs. Never let a saved
    # manifest choose paths to write into a new attempt.
    cached = selection["binary"] + ".brcached"
    files: dict[str, str | None] = dict(selection_inputs(selection))
    files["observation-plan.json"] = plan_sha256
    for name in (cached, cached + ".json", cached + ".e9map.json", cached + ".brobs.json",
                 "generate-binradar.env", predicates.RUNTIME_MANIFEST_NAME, "brobs_plan.inc", "br-observation.h"):
        files[name] = None
    return files


def _validate_runtime(workdir: Path, selection: dict, binding: dict, files: dict) -> None:
    binary = selection["binary"]
    cached = workdir / (binary + ".brcached")
    family = predicates.PATCH_FORMAT_TO_FAMILY[selection["patch_format"]]
    env = binradar_setup.load_env(workdir / "generate-binradar.env")
    if (not os.access(cached, os.X_OK) or env.get("BINARY") != binary
            or env.get("PATCH_LOC") != selection["patch_location"]
            or env.get("BINRADAR_GENERATE_BINRADAR") != "1" or env.get("TOTAL_PATCHES") != "0"
            or env.get("BINRADAR_PATCH_KIND") != family.value):
        raise ValueError("prepared environment does not select the neutral ERM runtime")
    runtime = _load_runtime_manifest(workdir / predicates.RUNTIME_MANIFEST_NAME, family)
    if runtime.predicates or runtime.observation != binding:
        raise ValueError("prepared runtime is not neutral or does not bind the observation plan")
    _check_map(workdir, binary, artifacts={name: {"sha256": files[name]}
                                           for name in (cached.name, binary + ".orig")})
    observation_plan.artifact_observation_environment(cached, expected_binding=binding, known_digests=files)


def _regular(root: Path, name: str) -> Path:
    path = bound_path(root, name)
    if not path.is_file():
        raise ValueError(f"missing prepared file: {path}")
    return path


def _identity(selection: dict, binding: dict, build: dict) -> dict:
    return {"schema_version": 1, "selection_sha256": hashlib.sha256(canonical(selection)).hexdigest(),
            "observation": binding, "build": build}


def publish(root: Path, workdir: Path, selection: dict, plan: dict, build: dict) -> str:
    """Move only admitted inputs and outputs, leaving setup scratch in the attempt log."""
    if build != build_identity():
        raise ValueError("cached build implementation changed during setup")
    files = {}
    for name, expected in _inventory(selection, plan["file_sha256"]).items():
        digest = sha256(_regular(workdir, name))
        if expected is not None and digest != expected:
            raise ValueError(f"setup changed authenticated input: {name}")
        files[name] = digest
    _validate_runtime(workdir, selection, plan["binding"], files)
    manifest = _identity(selection, plan["binding"], build)
    payload = canonical({**manifest, "files": files}) + b"\n"
    with TemporaryDirectory(dir=root, prefix=".prepared-") as directory:
        stage = Path(directory)
        for name in files:
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (workdir / name).rename(destination)
        (stage / "manifest.json").write_bytes(payload)
        stage.rename(root / "prepared")
    return hashlib.sha256(payload).hexdigest()


def load(root: Path, selection: dict, plan: Path, binding: dict) -> tuple[dict, str]:
    """Pin the completed producer's file inventory before reserving a consumer run."""
    prepared = root / "prepared"
    if prepared.is_symlink() or (root / "observation-analysis").is_symlink():
        raise ValueError("prepared inputs must not be symlink directories")
    record = read_json(_regular(root, "run.json"))
    if (not isinstance(record, dict) or record.get("engine") != "taosc-llm-run"
            or record.get("status") != "finished" or record.get("exit_code") != 0
            or not isinstance(record.get("options"), dict) or record["options"].get("stop_after") != "preparation"
            or record.get("patch_selection") != selection):
        raise ValueError("expected a completed preparation run for this selection")
    path = _regular(prepared, "manifest.json")
    digest = sha256(path)
    if record.get("prepared_manifest_sha256") != digest:
        raise ValueError("prepared manifest checksum mismatch")
    manifest = read_json(path)
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict)
            or hashlib.sha256(canonical(manifest) + b"\n").hexdigest() != digest):
        raise ValueError("invalid prepared manifest")
    files = manifest.pop("files")
    manifest["build"] = _versioned_build(manifest.get("build"))
    if manifest != _identity(selection, binding, build_identity()):
        raise ValueError("prepared selection, observation binding or build implementation changed; prepare a fresh run")
    expected = _inventory(selection, sha256(plan))
    if files.keys() != expected.keys() or any(files[k] != v for k, v in expected.items() if v is not None):
        raise ValueError("prepared inventory disagrees with the selection or exact observation plan")
    return files, digest


def restore(root: Path, private: Path, files: dict, selection: dict, binding: dict) -> None:
    """Validate the bytes actually copied before any child can use them."""
    private.mkdir(mode=0o700)
    for name, digest in files.items():
        source = _regular(root / "prepared", name)
        destination = private / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, destination)
        if sha256(destination) != digest:
            raise ValueError(f"prepared file checksum mismatch: {name}")
    _validate_runtime(private, selection, binding, files)
