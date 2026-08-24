"""Exact, fail-closed tensor contracts for SkyAnchor weight artifacts.

The file inventory in a checkpoint manifest binds bytes.  This module adds the
semantic half of that contract: which safetensors files are model components
and the exact key, shape, dtype, and value digest of every component.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Mapping


PARAMETER_CONTRACT_SCHEMA_VERSION = 2
COMPONENT_NAMES = ("adapter", "partial", "full")
_SHARD_RE = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DTYPE_ALIASES = {
    "bool": "BOOL",
    "uint8": "U8",
    "uint16": "U16",
    "uint32": "U32",
    "uint64": "U64",
    "int8": "I8",
    "int16": "I16",
    "int32": "I32",
    "int64": "I64",
    "float16": "F16",
    "half": "F16",
    "bfloat16": "BF16",
    "float32": "F32",
    "float": "F32",
    "float64": "F64",
    "double": "F64",
    "complex64": "C64",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}
_CANONICAL_DTYPES = {
    "BOOL", "U8", "U16", "U32", "U64", "I8", "I16", "I32", "I64",
    "F16", "BF16", "F32", "F64", "C64", "F8_E4M3", "F8_E5M2",
}
_RUNTIME_SOURCE_SUFFIXES = {
    ".py", ".yaml", ".yml", ".json", ".c", ".cc", ".cpp", ".cu",
    ".cuh", ".h", ".hpp", ".pyc", ".so", ".pyd", ".dll", ".dylib",
}
_NATIVE_IMPORT_SUFFIXES = {".so", ".pyd", ".dll", ".dylib"}
_IMPORTABLE_SUFFIXES = _NATIVE_IMPORT_SUFFIXES | {".py", ".pyc"}
_REQUIRED_RUNTIME_SOURCES = (
    "skyanchor/checkpoint_contract.py",
    "skyanchor/constants.py",
    "skyanchor/model/builder.py",
    "skyanchor/model/qwen2_5_vl.py",
    "skyanchor/model/token_router.py",
    "skyanchor/training_protocol.py",
    "skyanchor/utils/env.py",
    "sam2/build_sam.py",
    "sam2/modeling/sam2_base.py",
    "sam2/configs/sam2.1_hiera_b+.yaml",
)


class CheckpointContractError(ValueError):
    """Raised when a weight artifact has an ambiguous or incomplete contract."""


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def build_local_runtime_source_inventory(
        repo_root: str | Path, *, entrypoint: str,
        package_names: tuple[str, ...] = ("skyanchor", "sam2"),
        extra_files: tuple[str, ...] = ("requirements.txt", "pyproject.toml"),
        required_sources: tuple[str, ...] = _REQUIRED_RUNTIME_SOURCES,
        allowed_root_sources: tuple[str, ...] = ("run_streaming.py",),
        ) -> list[dict[str, object]]:
    """Content-bind all local model/runtime sources used during a merge."""

    try:
        root = Path(repo_root).expanduser().resolve(strict=True)
    except OSError as exc:
        raise CheckpointContractError(
            f"cannot resolve merge source root {repo_root}: {exc}") from exc
    if not root.is_dir() or root.is_symlink():
        raise CheckpointContractError(
            f"merge source root must be a real directory: {root}")
    entry = root / entrypoint
    if (entry.is_symlink() or not entry.is_file()
            or entry.resolve().parent != root):
        raise CheckpointContractError(
            f"merge entrypoint must be a root-level regular file: {entry}")
    candidates = {entry.resolve()}
    root_source_names = {entry.name}
    for relative in allowed_root_sources:
        if (not isinstance(relative, str) or not relative
                or Path(relative).name != relative
                or Path(relative).suffix.lower() not in _IMPORTABLE_SUFFIXES):
            raise CheckpointContractError(
                f"invalid allowed root runtime source: {relative!r}")
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise CheckpointContractError(
                f"allowed root runtime source is missing/linked: {path}")
        root_source_names.add(path.name)
        candidates.add(path.resolve())
    package_name_set = set(package_names)
    for path in root.iterdir():
        if path.is_symlink():
            if path.name not in package_name_set:
                raise CheckpointContractError(
                    f"unexpected root symlink may shadow an import: {path}")
            continue
        if path.is_file() and path.suffix.lower() in _IMPORTABLE_SUFFIXES:
            if path.name not in root_source_names:
                raise CheckpointContractError(
                    f"unexpected root importable file may shadow a dependency: {path}")
            candidates.add(path.resolve())
        if path.is_dir() and path.name not in package_name_set:
            package_markers = [path / "__init__.py", path / "__init__.pyc"]
            package_markers.extend(path.glob("__init__.*"))
            if any(marker.is_file() or marker.is_symlink()
                   for marker in package_markers):
                raise CheckpointContractError(
                    f"unexpected root package may shadow a dependency: {path}")
    cache_root = root / "__pycache__"
    if cache_root.is_dir():
        for bytecode in cache_root.glob("*.pyc"):
            module = bytecode.name.split(".", 1)[0]
            source = root / f"{module}.py"
            if source.name not in root_source_names or not source.is_file():
                raise CheckpointContractError(
                    f"sourceless root bytecode may shadow a dependency: {bytecode}")
            candidates.add(bytecode.resolve())
    for relative in extra_files:
        if (not isinstance(relative, str) or not relative
                or Path(relative).name != relative):
            raise CheckpointContractError(
                f"invalid runtime source filename: {relative!r}")
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise CheckpointContractError(
                f"merge runtime source file is missing/linked: {path}")
        candidates.add(path.resolve())
    for relative in required_sources:
        if (not isinstance(relative, str) or not relative
                or Path(relative).is_absolute() or ".." in Path(relative).parts):
            raise CheckpointContractError(
                f"invalid required runtime source: {relative!r}")
        required = root / relative
        if required.is_symlink() or not required.is_file():
            raise CheckpointContractError(
                f"required merge runtime source is missing/linked: {required}")
        candidates.add(required.resolve())
    for package_name in package_names:
        if (not isinstance(package_name, str) or not package_name
                or Path(package_name).name != package_name):
            raise CheckpointContractError(
                f"invalid runtime source package name: {package_name!r}")
        package_root = root / package_name
        if package_root.is_symlink() or not package_root.is_dir():
            raise CheckpointContractError(
                f"merge runtime source package is missing/linked: {package_root}")
        for path in package_root.rglob("*"):
            if path.is_symlink():
                raise CheckpointContractError(
                    f"merge runtime source must not be a symlink: {path}")
            if path.suffix.lower() not in _RUNTIME_SOURCE_SUFFIXES:
                continue
            if path.is_file():
                suffix = path.suffix.lower()
                if suffix == ".pyc":
                    if path.parent.name == "__pycache__":
                        module = path.name.split(".", 1)[0]
                        source = path.parent.parent / f"{module}.py"
                    else:
                        source = path.with_suffix(".py")
                    if source.is_symlink() or not source.is_file():
                        raise CheckpointContractError(
                            f"sourceless Python bytecode is forbidden: {path}")
                if suffix in _NATIVE_IMPORT_SUFFIXES:
                    module = path.name.split(".", 1)[0]
                    source = path.with_name(f"{module}.py")
                    if source.is_file():
                        raise CheckpointContractError(
                            f"native extension shadows Python source: {path}")
                resolved = path.resolve()
                try:
                    resolved.relative_to(package_root)
                except ValueError as exc:
                    raise CheckpointContractError(
                        f"merge runtime source escapes its package: {path}") from exc
                candidates.add(resolved)
    files: list[dict[str, object]] = []
    for path in sorted(candidates):
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
        except OSError as exc:
            raise CheckpointContractError(
                f"cannot fingerprint merge runtime source {path}: {exc}") from exc
        files.append({
            "role": "merge_entrypoint" if path == entry.resolve()
            else "local_runtime_source",
            "path": path.relative_to(root).as_posix(),
            "sha256": digest.hexdigest(),
            "size_bytes": size,
        })
    return files


def _normalise_dtype(dtype: object) -> str:
    value = str(dtype)
    if value.startswith("torch."):
        value = value[6:]
    if value in _CANONICAL_DTYPES:
        return value
    canonical = _DTYPE_ALIASES.get(value.lower())
    if canonical is None:
        raise CheckpointContractError(f"unsupported tensor dtype in contract: {dtype!r}")
    return canonical


def _normalise_shape(shape: object) -> list[int]:
    try:
        dimensions = list(shape)  # type: ignore[arg-type]
    except TypeError as exc:
        raise CheckpointContractError(f"invalid tensor shape: {shape!r}") from exc
    if any(isinstance(dimension, bool) or not isinstance(dimension, int)
           for dimension in dimensions):
        raise CheckpointContractError(
            f"tensor dimensions must be integers (not booleans/floats): {shape!r}")
    result = dimensions
    if any(dimension < 0 for dimension in result):
        raise CheckpointContractError(f"negative tensor dimension: {shape!r}")
    return result


def tensor_specs_from_state_dict(
        state_dict: Mapping[str, object], *, allow_empty: bool = False,
        key_transform: Callable[[str], str] | None = None) -> list[dict[str, object]]:
    """Return canonical tensor metadata without serialising tensor values."""

    if not isinstance(state_dict, Mapping):
        raise CheckpointContractError("state_dict must be a mapping")
    specs: list[dict[str, object]] = []
    transformed: dict[str, str] = {}
    for raw_key, tensor in state_dict.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise CheckpointContractError("tensor keys must be non-empty strings")
        key = key_transform(raw_key) if key_transform is not None else raw_key
        if not isinstance(key, str) or not key:
            raise CheckpointContractError(
                f"tensor key {raw_key!r} maps to an empty/invalid target")
        previous = transformed.get(key)
        if previous is not None and previous != raw_key:
            raise CheckpointContractError(
                f"tensor prefix collision: {previous!r} and {raw_key!r} both map to {key!r}")
        transformed[key] = raw_key
        if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
            raise CheckpointContractError(f"state entry {raw_key!r} is not tensor-like")
        specs.append({
            "key": key,
            "shape": _normalise_shape(getattr(tensor, "shape")),
            "dtype": _normalise_dtype(getattr(tensor, "dtype")),
        })
    specs.sort(key=lambda item: str(item["key"]))
    if not specs and not allow_empty:
        raise CheckpointContractError("tensor component is empty")
    return specs


def _tensor_value_sha256(tensor: object) -> str:
    """Hash the exact dense tensor bytes without dtype conversion."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - required runtime dependency
        raise CheckpointContractError(
            "torch is required to verify tensor value digests") from exc
    if not isinstance(tensor, torch.Tensor):
        raise CheckpointContractError("state entry is not a torch tensor")
    if tensor.device.type == "meta":
        raise CheckpointContractError("cannot hash a meta tensor")
    if tensor.layout != torch.strided:
        raise CheckpointContractError(
            f"cannot hash non-strided tensor layout: {tensor.layout}")
    try:
        value = tensor.detach().contiguous().to(device="cpu")
        raw = value.view(torch.uint8).numpy().tobytes(order="C")
    except Exception as exc:
        raise CheckpointContractError(
            f"cannot obtain canonical tensor bytes: {exc}") from exc
    return hashlib.sha256(raw).hexdigest()


def component_expectation_from_state_dict(
        state_dict: Mapping[str, object], *,
        materialize: Callable[[object], object] | None = None,
        allow_empty: bool = False) -> dict[str, object]:
    """Build a small, value-bound expectation from independently live tensors.

    ``materialize`` is used by the trainer to gather a sharded parameter one at
    a time.  This avoids retaining a second full model in host memory while
    still proving that the just-written artifact contains the live values.
    """

    if not isinstance(state_dict, Mapping):
        raise CheckpointContractError("state_dict must be a mapping")
    specs: list[dict[str, object]] = []
    values: list[dict[str, str]] = []
    keys = list(state_dict)
    if any(not isinstance(key, str) or not key for key in keys):
        raise CheckpointContractError("tensor keys must be non-empty strings")
    for key in sorted(keys):
        source = state_dict[key]
        tensor = materialize(source) if materialize is not None else source
        item = tensor_specs_from_state_dict({key: tensor})[0]
        specs.append(item)
        values.append({"key": key, "sha256": _tensor_value_sha256(tensor)})
    if not specs and not allow_empty:
        raise CheckpointContractError("tensor component is empty")
    return {
        "kind": "skyanchor_live_component_expectation",
        "tensors": specs,
        "values_sha256": canonical_sha256(values),
    }


def _validate_component_expectation(record: Mapping[str, object], *,
                                    allow_empty: bool) -> dict[str, object]:
    required = {"kind", "tensors", "values_sha256"}
    if (set(record) != required
            or record.get("kind") != "skyanchor_live_component_expectation"
            or not isinstance(record.get("tensors"), list)
            or not isinstance(record.get("values_sha256"), str)
            or _SHA256_RE.fullmatch(str(record["values_sha256"])) is None):
        raise CheckpointContractError("invalid live component expectation")
    specs = record["tensors"]
    canonical_specs: list[dict[str, object]] = []
    keys: set[str] = set()
    for spec in specs:
        if (not isinstance(spec, Mapping)
                or set(spec) != {"key", "shape", "dtype"}
                or not isinstance(spec.get("key"), str) or not spec["key"]
                or spec["key"] in keys
                or not isinstance(spec.get("shape"), list)
                or _normalise_shape(spec["shape"]) != spec["shape"]
                or _normalise_dtype(spec.get("dtype")) != spec.get("dtype")):
            raise CheckpointContractError("invalid tensor spec in live expectation")
        keys.add(str(spec["key"]))
        canonical_specs.append(dict(spec))
    if canonical_specs != sorted(canonical_specs, key=lambda item: item["key"]):
        raise CheckpointContractError("live expectation tensor specs are not canonical")
    if not canonical_specs and not allow_empty:
        raise CheckpointContractError("live component expectation is empty")
    if not canonical_specs and record["values_sha256"] != canonical_sha256([]):
        raise CheckpointContractError("empty live expectation has a non-empty value digest")
    return dict(record)


def _empty_component(name: str) -> dict[str, object]:
    tensors: list[dict[str, object]] = []
    return {
        "name": name,
        "present": False,
        "files": [],
        "tensor_count": 0,
        "tensors": tensors,
        "tensors_sha256": canonical_sha256(tensors),
        "values_sha256": canonical_sha256([]),
    }


def _read_safetensors(
        files: list[Path], root: Path,
        ) -> tuple[list[str], list[dict[str, object]], str]:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - required runtime dependency
        raise CheckpointContractError(
            "safetensors is required to verify parameter contracts") from exc

    relative_files: list[str] = []
    specs: list[dict[str, object]] = []
    values: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise CheckpointContractError(f"weight component is not a regular file: {path}")
        relative = path.relative_to(root).as_posix()
        relative_files.append(relative)
        try:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if not isinstance(key, str) or not key:
                        raise CheckpointContractError(
                            f"invalid tensor key in {relative}: {key!r}")
                    if key in seen:
                        raise CheckpointContractError(
                            f"duplicate tensor key {key!r} in {seen[key]} and {relative}")
                    tensor_slice = handle.get_slice(key)
                    specs.append({
                        "key": key,
                        "shape": _normalise_shape(tensor_slice.get_shape()),
                        "dtype": _normalise_dtype(tensor_slice.get_dtype()),
                    })
                    values.append({
                        "key": key,
                        "sha256": _tensor_value_sha256(handle.get_tensor(key)),
                    })
                    seen[key] = relative
        except CheckpointContractError:
            raise
        except Exception as exc:
            raise CheckpointContractError(
                f"cannot inspect safetensors component {path}: {exc}") from exc
    relative_files.sort()
    specs.sort(key=lambda item: str(item["key"]))
    values.sort(key=lambda item: item["key"])
    if not specs:
        raise CheckpointContractError(
            f"safetensors component is empty: {', '.join(relative_files)}")
    return relative_files, specs, canonical_sha256(values)


def _component(name: str, files: list[Path], root: Path) -> dict[str, object]:
    if not files:
        return _empty_component(name)
    relative_files, tensors, values_sha256 = _read_safetensors(files, root)
    return {
        "name": name,
        "present": True,
        "files": relative_files,
        "tensor_count": len(tensors),
        "tensors": tensors,
        "tensors_sha256": canonical_sha256(tensors),
        "values_sha256": values_sha256,
    }


def _full_weight_files(root: Path) -> list[Path]:
    single = root / "model.safetensors"
    shards = sorted(root.glob("model-*-of-*.safetensors"))
    if single.is_file() and shards:
        raise CheckpointContractError(
            "ambiguous full model: both model.safetensors and sharded weights exist")
    if single.is_file():
        if (root / "model.safetensors.index.json").exists():
            raise CheckpointContractError(
                "unsharded model has a stale model.safetensors.index.json")
        return [single]
    if not shards:
        if (root / "model.safetensors.index.json").exists():
            raise CheckpointContractError(
                "stale model.safetensors.index.json has no full-model shards")
        return []

    parsed = []
    for path in shards:
        match = _SHARD_RE.fullmatch(path.name)
        if match is None:
            raise CheckpointContractError(f"invalid full-model shard name: {path.name}")
        parsed.append((int(match.group(1)), int(match.group(2)), path))
    totals = {total for _, total, _ in parsed}
    if len(totals) != 1:
        raise CheckpointContractError("full-model shards disagree on total shard count")
    total = totals.pop()
    if total <= 0 or [index for index, _, _ in parsed] != list(range(1, total + 1)):
        raise CheckpointContractError("full-model shard sequence is incomplete or duplicated")

    index_path = root / "model.safetensors.index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointContractError(
            f"sharded full model requires a valid {index_path.name}: {exc}") from exc
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (not isinstance(weight_map, dict) or not weight_map
            or any(not isinstance(key, str) or not key
                   or not isinstance(value, str) for key, value in weight_map.items())):
        raise CheckpointContractError("full-model shard index has an invalid weight_map")
    allowed = {path.name for _, _, path in parsed}
    if set(weight_map.values()) != allowed:
        raise CheckpointContractError(
            "full-model shard index does not reference exactly the shard set")
    return [path for _, _, path in parsed]


def _validate_shard_index(root: Path, component: Mapping[str, object]) -> None:
    files = component["files"]
    if (not isinstance(files, list) or not files
            or not str(files[0]).startswith("model-")):
        return
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover
        raise CheckpointContractError("safetensors is required") from exc
    observed: dict[str, str] = {}
    for relative in files:
        with safe_open(str(root / relative), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                observed[key] = str(relative)
    if weight_map != observed:
        missing = sorted(set(observed) - set(weight_map))[:10]
        extra = sorted(set(weight_map) - set(observed))[:10]
        raise CheckpointContractError(
            "full-model shard index tensor/file mapping mismatch; "
            f"missing={missing}, extra={extra}")


def inspect_parameter_contract(
        artifact_dir: str | Path, *, artifact_kind: str) -> dict[str, object]:
    """Inspect only recognised model weights and return their canonical contract."""

    if artifact_kind not in {"checkpoint", "derived_model"}:
        raise CheckpointContractError(f"unsupported artifact kind: {artifact_kind!r}")
    try:
        root = Path(artifact_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise CheckpointContractError(
            f"cannot resolve weight artifact {artifact_dir}: {exc}") from exc
    if not root.is_dir():
        raise CheckpointContractError(f"weight artifact is not a directory: {root}")

    adapter_files = [root / "adapter_model.safetensors"] \
        if (root / "adapter_model.safetensors").is_file() else []
    partial_files = [root / "pytorch_model.safetensors"] \
        if (root / "pytorch_model.safetensors").is_file() else []
    full_files = _full_weight_files(root)

    recognised = {path.resolve() for path in adapter_files + partial_files + full_files}
    unknown = []
    for path in root.rglob("*.safetensors"):
        if path.resolve() not in recognised:
            unknown.append(path.relative_to(root).as_posix())
    if unknown:
        raise CheckpointContractError(
            f"unrecognised safetensors weight files: {sorted(unknown)}")
    forbidden_binary_weights = sorted(
        path.relative_to(root).as_posix()
        for pattern in ("adapter_model.bin", "pytorch_model.bin", "model*.bin")
        for path in root.rglob(pattern)
        if path.name != "training_args.bin")
    if forbidden_binary_weights:
        raise CheckpointContractError(
            "binary model weights are unsupported by the exact tensor contract: "
            f"{forbidden_binary_weights}")

    components = {
        "adapter": _component("adapter", adapter_files, root),
        "partial": _component("partial", partial_files, root),
        "full": _component("full", full_files, root),
    }
    _validate_shard_index(root, components["full"])
    overlays = components["adapter"]["present"] or components["partial"]["present"]
    if overlays and components["full"]["present"]:
        raise CheckpointContractError(
            "artifact ambiguously mixes adapter/partial overlays with full weights")
    if not overlays and not components["full"]["present"]:
        raise CheckpointContractError(
            "artifact has no recognised model component; training_args.bin and "
            "trainer state are not model weights")
    if artifact_kind == "derived_model" and (
            not components["full"]["present"] or overlays):
        raise CheckpointContractError(
            "derived model must contain exactly one non-empty full-weight component")

    payload: dict[str, object] = {
        "schema_version": PARAMETER_CONTRACT_SCHEMA_VERSION,
        "kind": "skyanchor_parameter_contract",
        "artifact_kind": artifact_kind,
        "components": components,
    }
    return {**payload, "contract_sha256": canonical_sha256(payload)}


def validate_parameter_contract(record: Mapping[str, object], *,
                                artifact_kind: str | None = None) -> dict[str, object]:
    if not isinstance(record, Mapping):
        raise CheckpointContractError("parameter contract is not an object")
    required = {
        "schema_version", "kind", "artifact_kind", "components", "contract_sha256"}
    if (set(record) != required
            or record.get("schema_version") != PARAMETER_CONTRACT_SCHEMA_VERSION
            or record.get("kind") != "skyanchor_parameter_contract"
            or record.get("artifact_kind") not in {"checkpoint", "derived_model"}
            or not isinstance(record.get("contract_sha256"), str)):
        raise CheckpointContractError("unsupported or incomplete parameter contract")
    if artifact_kind is not None and record["artifact_kind"] != artifact_kind:
        raise CheckpointContractError(
            f"parameter contract artifact kind is not {artifact_kind!r}")
    components = record["components"]
    if not isinstance(components, Mapping) or set(components) != set(COMPONENT_NAMES):
        raise CheckpointContractError("parameter contract has invalid components")
    for name in COMPONENT_NAMES:
        component = components[name]
        component_keys = {
            "name", "present", "files", "tensor_count", "tensors",
            "tensors_sha256", "values_sha256"}
        if (not isinstance(component, Mapping) or set(component) != component_keys
                or component.get("name") != name
                or not isinstance(component.get("present"), bool)
                or not isinstance(component.get("files"), list)
                or not isinstance(component.get("tensor_count"), int)
                or isinstance(component.get("tensor_count"), bool)
                or not isinstance(component.get("tensors"), list)
                or not isinstance(component.get("tensors_sha256"), str)
                or not isinstance(component.get("values_sha256"), str)
                or _SHA256_RE.fullmatch(str(component["values_sha256"])) is None):
            raise CheckpointContractError(f"invalid {name} component contract")
        files = component["files"]
        if (any(not isinstance(value, str) or not value
                or Path(value).name != value for value in files)
                or files != sorted(set(files))):
            raise CheckpointContractError(
                f"{name} component files are not canonical basenames")
        if name == "adapter" and files not in ([], ["adapter_model.safetensors"]):
            raise CheckpointContractError("adapter component has invalid files")
        if name == "partial" and files not in ([], ["pytorch_model.safetensors"]):
            raise CheckpointContractError("partial component has invalid files")
        if name == "full" and files:
            if files != ["model.safetensors"]:
                parsed = [_SHARD_RE.fullmatch(value) for value in files]
                if any(match is None for match in parsed):
                    raise CheckpointContractError("full component has invalid shard files")
                indices = [int(match.group(1)) for match in parsed]  # type: ignore[union-attr]
                totals = {int(match.group(2)) for match in parsed}  # type: ignore[union-attr]
                if (len(totals) != 1 or indices != list(range(1, totals.pop() + 1))):
                    raise CheckpointContractError("full component shard list is incomplete")
        tensors = component["tensors"]
        canonical_specs = []
        keys = set()
        for spec in tensors:
            if (not isinstance(spec, Mapping)
                    or set(spec) != {"key", "shape", "dtype"}
                    or not isinstance(spec.get("key"), str) or not spec["key"]
                    or spec["key"] in keys
                    or not isinstance(spec.get("shape"), list)
                    or _normalise_shape(spec.get("shape")) != spec.get("shape")
                    or _normalise_dtype(spec.get("dtype")) != spec.get("dtype")):
                raise CheckpointContractError(f"invalid tensor spec in {name} component")
            keys.add(spec["key"])
            canonical_specs.append(dict(spec))
        if canonical_specs != sorted(canonical_specs, key=lambda item: item["key"]):
            raise CheckpointContractError(f"{name} tensor specs are not canonical")
        present = component["present"]
        if (present != bool(tensors) or present != bool(component["files"])
                or component["tensor_count"] != len(tensors)
                or component["tensors_sha256"] != canonical_sha256(tensors)):
            raise CheckpointContractError(f"inconsistent {name} component contract")
        if not present and component["values_sha256"] != canonical_sha256([]):
            raise CheckpointContractError(
                f"empty {name} component has a non-empty value digest")
    full = bool(components["full"]["present"])
    overlays = bool(components["adapter"]["present"] or components["partial"]["present"])
    if full == overlays:
        raise CheckpointContractError(
            "parameter contract must describe either full weights or overlay components")
    if record["artifact_kind"] == "derived_model" and not full:
        raise CheckpointContractError("derived-model contract must contain full weights")
    payload = {key: record[key] for key in required - {"contract_sha256"}}
    if record["contract_sha256"] != canonical_sha256(payload):
        raise CheckpointContractError("parameter contract digest mismatch")
    return dict(record)


def validate_expected_components(
        contract: Mapping[str, object], *,
        expected: Mapping[str, Mapping[str, object] | None],
        compare_values: bool = False) -> None:
    """Compare an artifact with independently derived live model state.

    Resume/load callers use the default metadata-only mode because the live
    model has not loaded the artifact yet.  Writers must set ``compare_values``
    so an artifact with stale values but matching key/shape/dtype cannot be
    blessed as having come from the live model.
    """

    validated = validate_parameter_contract(contract)
    if set(expected) != set(COMPONENT_NAMES):
        raise CheckpointContractError(
            f"expected live components must be exactly {COMPONENT_NAMES}")
    components = validated["components"]
    for name in COMPONENT_NAMES:
        state = expected[name]
        if state is None:
            expectation = component_expectation_from_state_dict(
                {}, allow_empty=True)
        elif (isinstance(state.get("kind"), str)
              and state["kind"] == "skyanchor_live_component_expectation"):
            expectation = _validate_component_expectation(
                state, allow_empty=True)
        else:
            expectation = component_expectation_from_state_dict(
                state, allow_empty=True)
        specs = expectation["tensors"]
        component = components[name]
        if specs != component["tensors"]:  # type: ignore[index]
            actual_keys = {item["key"] for item in component["tensors"]}  # type: ignore[index]
            expected_keys = {item["key"] for item in specs}
            missing = sorted(expected_keys - actual_keys)[:10]
            extra = sorted(actual_keys - expected_keys)[:10]
            raise CheckpointContractError(
                f"{name} component does not match live model state; "
                f"missing={missing}, extra={extra}, shape_or_dtype_mismatch="
                f"{not missing and not extra}")
        if compare_values and expectation["values_sha256"] != component[
                "values_sha256"]:  # type: ignore[index]
            raise CheckpointContractError(
                f"{name} component values do not match live model state")


def validate_component_expected_state(
        component: Mapping[str, object], expected_state: Mapping[str, object]) -> None:
    """Require an individual component to equal an independently derived key set."""

    specs = tensor_specs_from_state_dict(expected_state, allow_empty=True)
    actual = component.get("tensors")
    if not isinstance(actual, list) or actual != specs:
        actual_keys = {
            item.get("key") for item in actual if isinstance(item, Mapping)
        } if isinstance(actual, list) else set()
        expected_keys = {item["key"] for item in specs}
        raise CheckpointContractError(
            "component does not equal expected live state; "
            f"missing={sorted(expected_keys - actual_keys)[:10]}, "
            f"extra={sorted(actual_keys - expected_keys)[:10]}, "
            f"shape_or_dtype_mismatch={actual_keys == expected_keys}")


def validate_component_against_state(
        component: Mapping[str, object], state_dict: Mapping[str, object], *,
        key_transform: Callable[[str], str] | None = None) -> list[str]:
    """Require every contracted tensor to map one-to-one onto live model state."""

    if not component.get("present"):
        return []
    specs = component.get("tensors")
    if not isinstance(specs, list) or not specs:
        raise CheckpointContractError("cannot validate an empty component")
    mapped: list[dict[str, object]] = []
    sources: dict[str, str] = {}
    for spec in specs:
        raw = str(spec["key"])
        target = key_transform(raw) if key_transform is not None else raw
        if not target:
            raise CheckpointContractError(f"component key {raw!r} maps to empty target")
        if target in sources and sources[target] != raw:
            raise CheckpointContractError(
                f"tensor prefix collision: {sources[target]!r} and {raw!r} map to {target!r}")
        sources[target] = raw
        mapped.append({"key": target, "shape": spec["shape"], "dtype": spec["dtype"]})
    if not mapped:
        raise CheckpointContractError("component has zero matching tensors")
    live_specs = {
        item["key"]: item
        for item in tensor_specs_from_state_dict(state_dict, allow_empty=True)
    }
    missing = [item["key"] for item in mapped if item["key"] not in live_specs]
    mismatch = [
        item["key"] for item in mapped
        if item["key"] in live_specs and live_specs[item["key"]] != item
    ]
    if missing or mismatch:
        raise CheckpointContractError(
            "component is incompatible with live model; "
            f"missing={missing[:10]}, shape_or_dtype_mismatch={mismatch[:10]}")
    return [str(item["key"]) for item in mapped]


def validate_state_dict_against_state(
        component_state: Mapping[str, object], live_state: Mapping[str, object], *,
        key_transform: Callable[[str], str] | None = None) -> list[str]:
    """Validate an in-memory component before passing it to ``load_state_dict``."""

    specs = tensor_specs_from_state_dict(component_state)
    return validate_component_against_state(
        {"present": True, "tensors": specs}, live_state,
        key_transform=key_transform)


def strip_peft_base_prefix(key: str) -> str:
    return key.removeprefix("base_model.model.")


def remap_state_dict_keys(
        state_dict: Mapping[str, object], *,
        key_transform: Callable[[str], str]) -> dict[str, object]:
    """Remap component values while rejecting many-to-one prefix collisions."""

    result: dict[str, object] = {}
    sources: dict[str, str] = {}
    for raw, value in state_dict.items():
        target = key_transform(raw)
        if not target:
            raise CheckpointContractError(f"component key {raw!r} maps to empty target")
        if target in result:
            raise CheckpointContractError(
                f"tensor prefix collision: {sources[target]!r} and {raw!r} map to {target!r}")
        result[target] = value
        sources[target] = raw
    if not result:
        raise CheckpointContractError("component has zero tensors after key mapping")
    return result
