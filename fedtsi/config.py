"""Load layered YAML configurations and validate them before importing training code."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import yaml

from fedtsi.options import build_parser

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"data", "model", "training", "method", "evaluation", "parameters"}
RUNNERS = {"training", "heterogeneity", "efficiency"}
LAUNCHER_FIELDS = {
    "heterogeneity": {"methods", "gpus", "data_root", "dataset", "arch_manifest", "threads", "timeout_hours", "seed"},
    "efficiency": {"methods", "seeds", "gpu_map", "max_parallel", "data_root", "device", "timeout_hours", "protocol"},
}


class ConfigError(ValueError):
    """A configuration cannot be interpreted without ambiguity."""


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ConfigError(f"Mapping keys must be unique strings: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read(path, stack):
    path = Path(path).resolve()
    if path in stack:
        raise ConfigError("Configuration inheritance cycle: " + " -> ".join(map(str, [*stack, path])))
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"Expected a mapping in {path}")
    parents = document.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or any(not isinstance(p, str) for p in parents):
        raise ConfigError("extends must be a path or a list of paths")
    result = {}
    for parent in parents:
        result = merge(result, _read(path.parent / parent, [*stack, path]))
    return merge(result, document)


def load_config(path, overrides=()):
    config = _read(path, [])
    for override in overrides:
        key, separator, raw = override.partition("=")
        parts = key.split(".")
        if not separator or len(parts) != 2:
            raise ConfigError("Overrides use --set section.key=value")
        section, field = parts
        if section not in config or not isinstance(config[section], dict) or field not in config[section]:
            raise ConfigError(f"Unknown override: {key}")
        config[section][field] = yaml.load(raw, Loader=UniqueLoader)
    validate_config(config)
    return config


def training_values(config):
    values = {}
    for group in sorted(GROUPS):
        for key, value in config.get(group, {}).items():
            if key in values:
                raise ConfigError(f"Argument specified in multiple sections: {key}")
            values[key] = value
    runtime = config.get("runtime", {})
    repeated = set(values) & {key for key in ("seed", "device", "device_id") if key in runtime}
    if repeated:
        raise ConfigError(f"Arguments also specified in runtime: {sorted(repeated)}")
    values.update({k: runtime[k] for k in ("seed", "device", "device_id") if k in runtime})
    return values


def validate_config(config):
    unknown = set(config) - GROUPS - {"schema_version", "name", "description", "runner", "runtime", "launcher", "provenance"}
    if unknown:
        raise ConfigError(f"Unknown top-level fields: {sorted(unknown)}")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ConfigError("schema_version must be 1")
    name = config.get("name", "")
    if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
        raise ConfigError("name must contain only lowercase letters, digits, underscores or hyphens")
    runner = config.get("runner", "training")
    if runner not in RUNNERS:
        raise ConfigError(f"Unknown runner: {runner}")
    for group in GROUPS | {"runtime", "launcher"}:
        if not isinstance(config.get(group, {}), dict):
            raise ConfigError(f"{group} must be a mapping")
    runtime = config.get("runtime", {})
    if set(runtime) - {"device", "device_id", "seed", "deterministic", "threads"}:
        raise ConfigError("Unknown runtime option")
    if "deterministic" in runtime and type(runtime["deterministic"]) is not bool:
        raise ConfigError("runtime.deterministic must be boolean")
    if "threads" in runtime and (type(runtime["threads"]) is not int or runtime["threads"] < 1):
        raise ConfigError("runtime.threads must be a positive integer")
    if runner != "training":
        if runtime or any(config.get(g) for g in GROUPS):
            raise ConfigError("Specialized runners use launcher options; training/runtime sections are not accepted")
        launcher = config.get("launcher", {})
        if set(launcher) - LAUNCHER_FIELDS[runner]:
            raise ConfigError(f"Unknown {runner} launcher option: {set(launcher) - LAUNCHER_FIELDS[runner]}")
        for key, value in launcher.items():
            if key in {"seed", "threads", "max_parallel"}:
                if type(value) is not int or value < (0 if key == "seed" else 1):
                    raise ConfigError(f"Invalid launcher.{key}")
            elif key == "timeout_hours":
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ConfigError("timeout_hours must be positive and finite")
            elif not isinstance(value, str):
                raise ConfigError(f"launcher.{key} must be a string (quote GPU IDs and seed lists)")
        if runner == "heterogeneity" and launcher.get("seed", 0) != 0:
            raise ConfigError("The preserved heterogeneity runner supports only seed 0")
        if runner == "efficiency":
            from fedtsi.protocols import load_protocol
            protocol_path = ROOT / launcher["protocol"] if launcher.get("protocol") else None
            try:
                protocol = load_protocol(protocol_path)
                requested = [int(v) for v in launcher["seeds"].split(",")] if "seeds" in launcher else protocol["training"]["seeds"]
            except (OSError, ValueError, KeyError) as exc:
                raise ConfigError(f"Invalid efficiency protocol or seeds: {exc}") from exc
            if not requested or len(set(requested)) != len(requested) or any(s not in protocol["training"]["seeds"] for s in requested):
                raise ConfigError("Efficiency seeds must be unique and declared by the selected protocol")
        return
    if config.get("launcher"):
        raise ConfigError("training does not accept launcher fields")
    actions = {a.dest: a for a in build_parser()._actions if a.dest != "help"}
    values = training_values(config)
    if values.get("paper_arch_manifest"):
        from fedtsi.architectures import MIXED_ALGORITHMS
        if values.get("algorithm") not in MIXED_ALGORITHMS:
            raise ConfigError("The selected algorithm does not support mixed client backbones")
    for key, value in values.items():
        if key not in actions:
            raise ConfigError(f"Unknown training argument: {key}")
        action = actions[key]
        expected = bool if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)) else action.type
        if value is None:
            if action.default is not None:
                raise ConfigError(f"{key} cannot be null")
            continue
        if expected is bool and type(value) is not bool:
            raise ConfigError(f"{key} must be boolean")
        if expected is int and type(value) is not int:
            raise ConfigError(f"{key} must be an integer")
        if expected is float and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ConfigError(f"{key} must be a finite number")
        if expected is str and not isinstance(value, str):
            raise ConfigError(f"{key} must be a string")
        if action.choices and value not in action.choices:
            raise ConfigError(f"{key} must be one of {action.choices}")
    for key in ("global_rounds", "num_clients", "num_classes", "batch_size", "local_epochs", "eval_gap", "vib_latent_dim"):
        if values.get(key, 1) < 1:
            raise ConfigError(f"{key} must be positive")
    if values.get("seed", 0) < 0 or not 0 < values.get("join_ratio", 1) <= 1:
        raise ConfigError("seed must be nonnegative and join_ratio must be in (0, 1]")
    if any(key in values for key in ("goal", "save_folder_name", "prev", "times")):
        raise ConfigError("goal/save_folder_name/prev/times are managed per run; use runtime.seed")


def as_argv(values):
    """Encode the shared schema, including legacy type=bool without passing 'False'."""
    actions = {a.dest: a for a in build_parser()._actions}
    argv = []
    for key, value in values.items():
        if value is None:
            continue
        action = actions[key]
        flag = next(option for option in action.option_strings if option.startswith("--"))
        if isinstance(action, argparse._StoreTrueAction):
            if value:
                argv.append(flag)
        elif action.type is bool:
            if value:
                argv.extend([flag, "True"])
            elif action.default is not False:
                raise ConfigError(f"Cannot safely encode false for legacy option {key}")
        else:
            argv.extend([flag, str(value)])
    return argv


def config_digest(config):
    import hashlib
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
