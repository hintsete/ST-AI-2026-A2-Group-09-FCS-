"""Frozen twelve-block FEMNIST extension around the unchanged final runner.

Planning is read-only. Execution delegates each genuine run to the parent runner's
unchanged ``_run_one`` implementation. Combined analysis is reconstructed from
hash-verified per-run summaries, never from aggregate statistics.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

import fcs
from . import femnist_evaluation as parent
from .reproducibility import sha256_file, write_json
from .evaluation_config import software_versions, source_identity
from .evaluation_methods import BASELINES


EXTENSION_KEYS = {
    "schema_version", "study_id", "base_configuration", "original_artifact_root",
    "original_manifest_sha256", "original_plan_sha256", "original_aggregation_sha256",
    "output_root", "combined_output_root", "protocol_file", "prior_results_notice",
    "combined_block_total", "seed_blocks",
}
EXPECTED_NOTICE = (
    "Original eight-block FEMNIST comparative results were inspected before this fixed "
    "twelve-block sample-size extension; this is not an outcome-blind extension."
)
IDENTITY_ONLY_KEYS = {"study_id", "output_root", "smoke_output_root", "seed_blocks", "smoke"}


def _resolve(path: str | Path) -> Path:
    return Path(path).resolve()


@functools.lru_cache(maxsize=32)
def _sha256_at_identity(path_text: str, size: int, modified_ns: int) -> str:
    del size, modified_ns  # They key the cache and intentionally invalidate it on change.
    return sha256_file(Path(path_text))


def _cached_sha256(path: Path) -> str:
    stat = path.stat()
    return _sha256_at_identity(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _behavior_projection(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key not in IDENTITY_ONLY_KEYS}


def _seed_values(blocks: Sequence[Mapping[str, Any]]) -> list[int]:
    return [int(value) for block in blocks for key, value in block.items() if key != "replicate"]


def _verify_parent_snapshot(base_path: Path, base: Mapping[str, Any], root: Path,
                            extension: Mapping[str, Any]) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    plan_path = root / "plan.json"
    aggregation_path = root / "aggregation.json"
    for path in (manifest_path, plan_path, aggregation_path):
        if not path.is_file():
            raise RuntimeError(f"required original artifact file is missing: {path}")
    manifest = json.loads(manifest_path.read_text())
    expected_hashes = {
        manifest_path: extension["original_manifest_sha256"],
        plan_path: extension["original_plan_sha256"],
        aggregation_path: extension["original_aggregation_sha256"],
    }
    for artifact, expected in expected_hashes.items():
        if _cached_sha256(artifact) != expected:
            raise RuntimeError(f"preserved original artifact hash changed: {artifact}")
    if manifest.get("plan_identity", {}).get("expected_runs") != 432:
        raise RuntimeError("the preserved parent manifest is not the frozen 432-run study")
    if sha256_file(base_path) != manifest.get("configuration_file_sha256"):
        raise RuntimeError("the parent configuration bytes differ from the original manifest")
    if parent._digest(base) != manifest["plan_identity"]["configuration_sha256"]:
        raise RuntimeError("the parent configuration semantics differ from the original plan identity")
    source_dir = Path(parent.__file__).resolve().parent
    mismatches = {}
    for name, expected in manifest.get("source_sha256", {}).items():
        path = source_dir / name
        actual = sha256_file(path) if path.is_file() else None
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    if mismatches:
        raise RuntimeError(f"behavior source differs from original snapshot: {mismatches}")
    return manifest


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    extension = yaml.safe_load(path.read_text())
    if not isinstance(extension, dict) or set(extension) != EXTENSION_KEYS:
        raise ValueError("extension configuration fields do not match the frozen schema")
    if extension["schema_version"] != 1 or extension["combined_block_total"] != 20:
        raise ValueError("unsupported extension schema or combined block total")
    if extension["prior_results_notice"] != EXPECTED_NOTICE:
        raise ValueError("the mandatory post-inspection disclosure changed")
    base_path = _resolve(extension["base_configuration"])
    original_root = _resolve(extension["original_artifact_root"])
    base = parent.load_config(base_path)
    original_manifest = _verify_parent_snapshot(base_path, base, original_root, extension)

    blocks = extension["seed_blocks"]
    if not isinstance(blocks, list) or len(blocks) != 12:
        raise ValueError("the extension requires exactly twelve seed blocks")
    replicates = [int(block["replicate"]) for block in blocks]
    if replicates != list(range(9, 21)):
        raise ValueError("extension replicate identifiers must be 9..20 in order")
    extension_seeds = _seed_values(blocks)
    original_seeds = _seed_values(base["seed_blocks"] + [base["smoke"]["seeds"]])
    if len(extension_seeds) != len(set(extension_seeds)):
        raise ValueError("extension seed domains overlap one another")
    if set(extension_seeds) & set(original_seeds):
        raise ValueError("extension seeds overlap the parent final/smoke seeds")
    roots = [_resolve(extension[key]) for key in ("output_root", "combined_output_root")]
    if roots[0] == roots[1] or original_root in roots:
        raise ValueError("original, extension, and combined roots must be distinct")
    if _resolve(extension["protocol_file"]).name != "REVISION_FINAL_EXTENSION_PROTOCOL.md":
        raise ValueError("unexpected extension protocol identity")

    runtime = dict(base)
    runtime.update({
        "study_id": extension["study_id"],
        "output_root": extension["output_root"],
        "smoke_output_root": "not_used_by_extension_runner",
        "seed_blocks": blocks,
    })
    if _behavior_projection(runtime) != _behavior_projection(base):
        raise RuntimeError("extension changes a frozen behavior-bearing setting")
    return extension, runtime, original_manifest


def build_plan(runtime: Mapping[str, Any]) -> list[dict[str, Any]]:
    plan = parent.build_plan(runtime, smoke=False)
    if len(plan) != 648 or sum(int(item["rounds"]) for item in plan) != 31_104:
        raise RuntimeError("extension plan is not exactly 648 runs / 31,104 opportunities")
    return plan


def _analysis(completed: list[dict[str, Any]], config: Mapping[str, Any],
              replicates: Sequence[int]) -> dict[str, Any]:
    indexed = {(row["run"]["alpha"], row["run"]["dropout_mean"],
                row["run"]["replicate"], row["run"]["method"]): row["summary"]
               for row in completed}
    families: dict[str, list[dict[str, Any]]] = {
        "learning": [], "fairness_deadline": [], "ablation": []}

    def add(family, alpha, delta, left, right, endpoint, getter, direction):
        pairs = [(indexed.get((alpha, delta, replicate, left)),
                  indexed.get((alpha, delta, replicate, right))) for replicate in replicates]
        if not all(a is not None and b is not None and getter(a) is not None and getter(b) is not None
                   for a, b in pairs):
            return
        values_left = [float(getter(a)) for a, _ in pairs]
        values_right = [float(getter(b)) for _, b in pairs]
        seed = int(hashlib.sha256(
            f"{family}|{alpha}|{delta}|{left}|{right}|{endpoint}".encode()).hexdigest()[:16], 16)
        record = {
            "condition": {"alpha": alpha, "dropout_mean": delta},
            "contrast": f"{left}-{right}", "endpoint": endpoint,
            "preferred_direction": direction,
            **parent._paired_stats(values_left, values_right,
                                   tolerance=float(config["tie_tolerance"]),
                                   resamples=int(config["bootstrap_resamples"]), seed=seed),
        }
        families[family].append(record)

    for alpha in config["alphas"]:
        for delta in config["dropout_means"]:
            for baseline in BASELINES:
                add("learning", alpha, delta, "row_d", baseline,
                    "final_weighted_test_accuracy",
                    lambda s: None if s.get("final_test") is None else
                    s["final_test"]["sample_weighted_accuracy"], "higher")
                add("learning", alpha, delta, "row_d", baseline,
                    "restricted_rounds_to_sustained_10pct",
                    lambda s: s["restricted_rounds_to_target"], "lower")
                add("fairness_deadline", alpha, delta, "row_d", baseline,
                    "jain_accepted_count_all_50", lambda s: s["jain_accepted_count_all_50"],
                    "higher")
                add("fairness_deadline", alpha, delta, "row_d", baseline,
                    "nonempty_round_overrun_rate", lambda s: s["nonempty_round_overrun_rate"],
                    "lower")
            for left, right, endpoint, getter, direction in (
                ("row_b", "row_a", "true_accepted_raw_positive_shortfall_mean_all_50",
                 lambda s: s.get("true_accepted_raw_positive_shortfall_mean_all_50"), "lower"),
                ("row_c", "row_b", "ga_feasible_offspring_yield",
                 lambda s: s.get("ga_feasible_offspring_yield"), "higher"),
                ("row_d", "row_c", "initial_memory_fitness_gain_mean",
                 lambda s: s.get("initial_memory_fitness_gain_mean"), "higher"),
            ):
                add("ablation", alpha, delta, left, right, endpoint, getter, direction)
                add("ablation", alpha, delta, left, right, "final_validation_accuracy",
                    lambda s: s["final_validation"]["sample_weighted_accuracy"], "higher")
    planned = {"learning": 60, "fairness_deadline": 60, "ablation": 36}
    for name, records in families.items():
        parent._holm(records, planned[name])
    count = len(replicates)
    return {
        "families": families, "planned_hypotheses": planned,
        "available_hypotheses": {key: len(value) for key, value in families.items()},
        f"wilcoxon_minimum_two_sided_p_with_{count}_nonzero_pairs": 2.0 / (2 ** count),
        "multiplicity_note": (
            "Holm families remain 60/60/36 across all six conditions; absent pairs "
            "remain explicitly unavailable."
        ),
    }


def _initialize_root(root: Path, config_path: Path, extension: Mapping[str, Any],
                     runtime: Mapping[str, Any], original_manifest: Mapping[str, Any],
                     plan: list[dict[str, Any]], resume: bool) -> None:
    identity = parent._plan_identity(runtime, plan, False)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text())
        if current.get("plan_identity") != identity:
            raise RuntimeError("existing extension root is incompatible and was preserved")
        checks = {
            "configuration_file_sha256": sha256_file(config_path),
            "extension_runner_sha256": sha256_file(Path(__file__)),
            "protocol_sha256": sha256_file(_resolve(extension["protocol_file"])),
        }
        for key, expected in checks.items():
            if current.get(key) != expected:
                raise RuntimeError(f"existing extension root has incompatible {key}")
        if current.get("behavior_source_sha256") != original_manifest.get("source_sha256"):
            raise RuntimeError("existing extension root has incompatible behavior source")
        if not resume:
            raise RuntimeError("extension root exists; pass --resume after inspecting it")
        return
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("nonempty extension root lacks a compatible manifest; preserving it")
    root.mkdir(parents=True, exist_ok=True)
    original_root = _resolve(extension["original_artifact_root"])
    protocol = _resolve(extension["protocol_file"])
    write_json(manifest_path, {
        "plan_identity": identity,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "behavior_source_sha256": original_manifest["source_sha256"],
        "extension_runner_sha256": sha256_file(Path(__file__)),
        "configuration_file": str(config_path.resolve()),
        "configuration_file_sha256": sha256_file(config_path),
        "extension_configuration": dict(extension),
        "runtime_configuration": dict(runtime),
        "protocol_file": str(protocol), "protocol_sha256": sha256_file(protocol),
        "original_artifact": {
            "root": str(original_root),
            "manifest_sha256": sha256_file(original_root / "manifest.json"),
            "plan_sha256": sha256_file(original_root / "plan.json"),
            "aggregation_sha256": sha256_file(original_root / "aggregation.json"),
            "plan_identity": original_manifest["plan_identity"],
        },
        "prior_results_inspected": True,
        "fixed_combined_block_total": 20,
        "imported_package_path": str(Path(fcs.__file__).resolve()),
        "software_versions": software_versions(),
        "test_evaluation": "once at final checkpoint per completed extension run",
    })
    write_json(root / "plan.json", {"identity": identity, "runs": plan})


def _collect_rows(root: Path, require_complete: bool) -> tuple[dict[str, Any], dict[str, Any],
                                                               list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads((root / "manifest.json").read_text())
    plan_doc = json.loads((root / "plan.json").read_text())
    if manifest["plan_identity"] != plan_doc["identity"]:
        raise RuntimeError(f"manifest/plan identity mismatch at {root}")
    rows, incomplete = [], []
    for spec in plan_doc["runs"]:
        run_dir = root / "runs" / spec["run_id"]
        identity = {"plan_identity": plan_doc["identity"], "run": spec}
        if run_dir.exists() and parent._verified_complete(run_dir, identity):
            rows.append({"run": spec, "summary": json.loads((run_dir / "summary.json").read_text())})
        else:
            status_path = run_dir / "status.json"
            status = json.loads(status_path.read_text()) if status_path.is_file() else {"status": "pending"}
            incomplete.append({"run": spec, "status": status})
    if require_complete and incomplete:
        raise RuntimeError(f"{root} has {len(incomplete)} incomplete or invalid runs")
    return manifest, plan_doc, rows, incomplete


def aggregate_extension(root: Path) -> Path:
    manifest, plan_doc, rows, incomplete = _collect_rows(root.resolve(), require_complete=False)
    config = manifest["runtime_configuration"]
    result = {
        "plan_identity": manifest["plan_identity"], "complete": len(rows),
        "expected": len(plan_doc["runs"]), "partial": bool(incomplete),
        "completed_runs": rows, "incomplete_runs": incomplete,
        "paired_analysis": _analysis(rows, config, range(9, 21)),
        "post_inspection_extension": True,
    }
    path = root.resolve() / "aggregation.json"
    write_json(path, result)
    return path


def execute(config_path: Path, *, resume: bool) -> Path:
    extension, runtime, original_manifest = load_config(config_path)
    plan = build_plan(runtime)
    root = _resolve(extension["output_root"])
    _initialize_root(root, config_path, extension, runtime, original_manifest, plan, resume)
    torch.set_num_threads(runtime["intraop_threads"])
    torch.set_num_interop_threads(runtime["interop_threads"])
    for spec in plan:
        run_dir = root / "runs" / spec["run_id"]
        identity = {"plan_identity": parent._plan_identity(runtime, plan, False), "run": spec}
        if run_dir.exists() and parent._verified_complete(run_dir, identity):
            continue
        if run_dir.exists():
            if not resume:
                raise RuntimeError(f"incomplete run preserved at {run_dir}; pass --resume")
            archive = root / "incomplete-attempts" / (
                f"{spec['run_id']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run_dir), str(archive))
        run_dir.mkdir(parents=True)
        write_json(run_dir / "status.json", {
            "status": "running", "run": spec,
            "started_utc": datetime.now(timezone.utc).isoformat(),
        })
        try:
            parent._run_one(runtime, spec, run_dir)
            completion = {
                "status": "completed", "run_identity_sha256": parent._digest(identity),
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": parent._completion_hashes(run_dir),
            }
            write_json(run_dir / "completion.json", completion)
            write_json(run_dir / "status.json", completion)
        except Exception as exc:
            write_json(run_dir / "status.json", {
                "status": "failed", "run": spec,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(exc).__name__, "message": str(exc),
            })
            raise
    aggregate_extension(root)
    return root


def _validate_grid(plan: Sequence[Mapping[str, Any]], expected_replicates: Sequence[int]) -> dict[int, tuple]:
    by_rep: dict[int, list[Mapping[str, Any]]] = {}
    for spec in plan:
        by_rep.setdefault(int(spec["replicate"]), []).append(spec)
    if sorted(by_rep) != list(expected_replicates):
        raise RuntimeError("replicate identities do not match the frozen combined design")
    signatures = {}
    for replicate, specs in by_rep.items():
        expected_grid = {(alpha, delta, method) for alpha in (0.1, 0.5)
                         for delta in (0.1, 0.3, 0.5) for method in parent.METHODS}
        actual_grid = {(float(spec["alpha"]), float(spec["dropout_mean"]), spec["method"])
                       for spec in specs}
        if len(specs) != 54 or actual_grid != expected_grid:
            raise RuntimeError(f"replicate {replicate} does not contain the exact 6 x 9 grid")
        if any(int(spec["rounds"]) != 48 or spec.get("test_evaluation") is not True for spec in specs):
            raise RuntimeError(f"replicate {replicate} changes horizon or test boundary")
        block_signatures = {
            tuple(sorted((key, int(value)) for key, value in spec["seeds"].items()
                         if key != "policy")) for spec in specs}
        if len(block_signatures) != 1:
            raise RuntimeError(f"replicate {replicate} does not share one paired seed block")
        signatures[replicate] = next(iter(block_signatures))
    if len(set(signatures.values())) != len(signatures):
        raise RuntimeError("duplicate paired seed blocks detected")
    used: set[int] = set()
    for signature in signatures.values():
        values = {value for key, value in signature if key != "replicate"}
        if used & values:
            raise RuntimeError("seed-domain reuse detected across paired blocks")
        used.update(values)
    return signatures


def combine(config_path: Path) -> Path:
    extension, runtime, original_manifest = load_config(config_path)
    original_root = _resolve(extension["original_artifact_root"])
    extension_root = _resolve(extension["output_root"])
    combined_root = _resolve(extension["combined_output_root"])
    original_m, original_p, original_rows, _ = _collect_rows(original_root, require_complete=True)
    extension_m, extension_p, extension_rows, _ = _collect_rows(extension_root, require_complete=True)
    if len(original_rows) != 432 or len(extension_rows) != 648:
        raise RuntimeError("combined analysis requires exactly 432 parent and 648 extension runs")
    if original_m["source_sha256"] != extension_m.get("behavior_source_sha256"):
        raise RuntimeError("extension did not execute the parent behavior snapshot")
    recorded_parent = extension_m.get("original_artifact", {})
    current_parent = {
        "manifest_sha256": sha256_file(original_root / "manifest.json"),
        "plan_sha256": sha256_file(original_root / "plan.json"),
        "aggregation_sha256": sha256_file(original_root / "aggregation.json"),
    }
    if any(recorded_parent.get(key) != value for key, value in current_parent.items()):
        raise RuntimeError("extension is associated with different parent artifact bytes")
    if _behavior_projection(original_m["configuration"]) != _behavior_projection(runtime):
        raise RuntimeError("parent and extension behavior/configuration differ")
    _validate_grid(original_p["runs"], range(1, 9))
    _validate_grid(extension_p["runs"], range(9, 21))
    _validate_grid(original_p["runs"] + extension_p["runs"], range(1, 21))
    if combined_root.exists() and any(combined_root.iterdir()):
        raise RuntimeError("combined output root already exists and was preserved")

    rows = original_rows + extension_rows
    analysis = _analysis(rows, runtime, range(1, 21))
    combined_root.mkdir(parents=True, exist_ok=True)
    write_json(combined_root / "manifest.json", {
        "study_id": "revision-final-femnist-combined-20block-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "post_inspection_extension": True,
        "fixed_block_total": 20, "expected_runs": 1080,
        "original_root": str(original_root), "extension_root": str(extension_root),
        "original_manifest_sha256": sha256_file(original_root / "manifest.json"),
        "original_plan_sha256": sha256_file(original_root / "plan.json"),
        "original_aggregation_sha256": sha256_file(original_root / "aggregation.json"),
        "extension_manifest_sha256": sha256_file(extension_root / "manifest.json"),
        "extension_plan_sha256": sha256_file(extension_root / "plan.json"),
        "configuration_file_sha256": sha256_file(config_path),
        "aggregation_rule": "individual hash-verified paired observations; no aggregate or p-value averaging",
        "planned_hypothesis_families": {"learning": 60, "fairness_deadline": 60, "ablation": 36},
    })
    path = combined_root / "aggregation.json"
    write_json(path, {
        "complete": len(rows), "expected": 1080, "partial": False,
        "completed_runs": rows, "incomplete_runs": [], "paired_analysis": analysis,
        "post_inspection_extension": True,
        "original_eight_block_analysis_preserved_at": str(original_root / "aggregation.json"),
    })
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--aggregate-extension", action="store_true")
    action.add_argument("--combine", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    extension, runtime, original_manifest = load_config(config_path)
    if args.plan:
        plan = build_plan(runtime)
        print(json.dumps({
            "identity": parent._plan_identity(runtime, plan, False),
            "runs": plan,
            "parent_source_compatible": True,
            "parent_head_recorded": original_manifest["source"]["head"],
            "prior_results_inspected": True,
            "training_launched": False,
        }, indent=2))
        return
    if args.aggregate_extension:
        print(json.dumps({"aggregation": str(aggregate_extension(_resolve(extension["output_root"])))}, indent=2))
        return
    if args.combine:
        print(json.dumps({"combined_aggregation": str(combine(config_path))}, indent=2))
        return
    root = execute(config_path, resume=args.resume)
    print(json.dumps({"output_root": str(root), "aggregation": str(root / "aggregation.json")}, indent=2))


if __name__ == "__main__":
    main()
