"""
Fusion weight calibration for TASK 8 / M5.

Per-query tier results are cached once per fold, so the weight grid search is
pure ranking and does not re-run Tier 1 or Tier 2.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config, FusionConfig
from ..pipeline.infer import load_artifacts
from .harness import cache_fold, evaluate_cached, load_library_map


def _generate_weight_grid(step: float = 0.05) -> list[dict]:
    """Generate fusion weight combinations that sum to 1.0."""
    weights = []
    for w_t1 in np.arange(0.0, 1.0 + step / 2, step):
        for w_t2 in np.arange(0.0, 1.0 - w_t1 + step / 2, step):
            for w_mass in np.arange(0.0, 1.0 - w_t1 - w_t2 + step / 2, step):
                w_prior = 1.0 - w_t1 - w_t2 - w_mass
                if w_prior >= -1e-9:
                    weights.append(
                        {
                            "w_t1": round(float(w_t1), 3),
                            "w_t2": round(float(w_t2), 3),
                            "w_mass": round(float(w_mass), 3),
                            "w_prior": round(float(max(0.0, w_prior)), 3),
                        }
                    )
    return weights


def _refine_grid(best: FusionConfig, step: float, radius: float) -> list[dict]:
    """Local grid around the best weights, constrained to sum to 1.0."""
    base = {"w_t1": best.w_t1, "w_t2": best.w_t2, "w_mass": best.w_mass}
    offsets = np.arange(-radius, radius + step / 2, step)
    out = []
    for dt1 in offsets:
        for dt2 in offsets:
            for dm in offsets:
                w_t1 = round(base["w_t1"] + float(dt1), 3)
                w_t2 = round(base["w_t2"] + float(dt2), 3)
                w_mass = round(base["w_mass"] + float(dm), 3)
                w_prior = round(1.0 - w_t1 - w_t2 - w_mass, 3)
                if min(w_t1, w_t2, w_mass) < 0 or w_prior < -1e-9:
                    continue
                out.append(
                    {
                        "w_t1": w_t1,
                        "w_t2": w_t2,
                        "w_mass": w_mass,
                        "w_prior": max(0.0, w_prior),
                    }
                )
    return out


def _activation_gate_grid() -> list[float]:
    return [0.95, 0.99]


def _library_subset(library_map: dict, name: str) -> set:
    return {
        str(key)
        for key, libs in library_map.items()
        if libs is not None and name in libs
    }


def _subset_mrr(records: list[dict], keys: set) -> float:
    vals = [
        1.0 / r["rank"]
        for r in records
        if r["molecule_id"] in keys and r["rank"] is not None and r["rank"] <= 25
    ]
    n = sum(1 for r in records if r["molecule_id"] in keys)
    return float(sum(vals) / n) if n else 0.0


def _evaluate_config(
    config: Config,
    caches: dict,
    fusion_config: FusionConfig,
    gate: float,
    modes: list[str],
    enveda_keys: set,
    top_k: int = 25,
) -> dict:
    mode_scores = {}
    per_fold = {}
    enveda_scores = []
    for mode in modes:
        fold_scores = []
        for (cached_mode, fold), cached in caches.items():
            if cached_mode != mode:
                continue
            metrics = evaluate_cached(
                config,
                cached,
                fusion_config=fusion_config,
                gate=gate,
                top_k=top_k,
                library_map=None,
                mode=mode,
                fold=fold,
            )
            fold_scores.append(float(metrics["mrr@25"]))
            if mode == "novel_db":
                enveda_scores.append(_subset_mrr(metrics["records"], enveda_keys))
            per_fold[f"{mode}:{fold}"] = float(metrics["mrr@25"])
        mode_scores[mode] = float(np.mean(fold_scores)) if fold_scores else 0.0

    enveda_mrr = float(np.mean(enveda_scores)) if enveda_scores else 0.0
    return {
        "mode_scores": mode_scores,
        "per_fold": per_fold,
        "enveda_180_mrr@25": enveda_mrr,
    }


def _is_valid(result: dict, closed_world_floor: float) -> bool:
    return float(result["mode_scores"].get("closed_world", 0.0)) >= closed_world_floor


def _make_fusion(base: FusionConfig, mode: str, weights: dict, **kwargs) -> FusionConfig:
    return dataclasses.replace(
        base,
        mode=mode,
        w_t1=weights["w_t1"],
        w_t2=weights["w_t2"],
        w_mass=weights["w_mass"],
        w_prior=weights["w_prior"],
        **kwargs,
    )


def _select_best(results: list[dict], enveda_floor: float) -> dict:
    def key(record: dict) -> tuple:
        return (
            record["novel_db_mrr@25"],
            record["closed_world_mrr@25"],
            record["enveda_180_mrr@25"],
        )

    pool = [
        r
        for r in results
        if r["valid"] and r["enveda_180_mrr@25"] >= enveda_floor
    ]
    if not pool:
        pool = [r for r in results if r["valid"]]
    if not pool:
        pool = results
    return max(pool, key=key)


def calibrate_fusion(
    config: Config,
    modes: list[str] = ("closed_world", "novel_db"),
    folds: list[int] = (0, 1, 2, 3, 4),
    limit_molecules: int = 50,
    weight_step: float = 0.1,
    refine_step: float = 0.05,
    refine_radius: float = 0.1,
    artifact_root: Optional[str] = None,
    output_dir: Optional[str] = None,
    closed_world_floor: float = 0.9539,
    enveda_floor: float = 0.0694,
    refine: bool = True,
) -> dict:
    if artifact_root is None:
        artifact_root = config.paths.artifact_root
    if output_dir is None:
        output_dir = Path(artifact_root) / "calibration"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    base = load_artifacts(config)
    library_map = load_library_map(config)
    enveda_keys = _library_subset(library_map, "enveda-180")

    caches: dict[tuple[str, int], list] = {}
    for mode in modes:
        mode_folds = [0] if mode == "enveda_np_holdout" else folds
        for fold in mode_folds:
            print(f"  caching {mode} fold {fold} ...")
            caches[(mode, fold)] = cache_fold(
                config,
                mode,
                fold,
                limit_molecules=limit_molecules,
                base=base,
                library_map=library_map,
            )

    weight_grid = _generate_weight_grid(weight_step)
    gates = _activation_gate_grid()
    print(
        f"Stage A: {len(weight_grid)} weights x {len(gates)} gates x "
        f"2 fusion modes"
    )

    results = []

    for fusion_mode in ("rank", "hybrid"):
        for gate in gates:
            for weights in weight_grid:
                fusion_config = _make_fusion(config.fusion, fusion_mode, weights)
                evaluated = _evaluate_config(
                    config, caches, fusion_config, gate, modes, enveda_keys
                )
                valid = _is_valid(evaluated, closed_world_floor)
                novel = float(evaluated["mode_scores"].get("novel_db", 0.0))
                enveda = float(evaluated["enveda_180_mrr@25"])
                objective = novel if valid else -1.0
                record = {
                    "stage": "A",
                    "fusion_mode": fusion_mode,
                    "weights": weights,
                    "gate": gate,
                    "tier1_floor": fusion_config.tier1_floor,
                    "tier1_ceiling": fusion_config.tier1_ceiling,
                    "tier2_floor": fusion_config.tier2_floor,
                    "tier2_ceiling": fusion_config.tier2_ceiling,
                    "valid": valid,
                    "objective": objective,
                    "novel_db_mrr@25": novel,
                    "closed_world_mrr@25": float(
                        evaluated["mode_scores"].get("closed_world", 0.0)
                    ),
                    "enveda_180_mrr@25": enveda,
                    "mode_scores": evaluated["mode_scores"],
                }
                results.append(record)

    best = _select_best(results, enveda_floor)

    if refine:
        print(
            f"Stage B: refining around {best['fusion_mode']} "
            f"w={best['weights']} gate={best['gate']}"
        )
        base_cfg = dataclasses.replace(
            config.fusion,
            mode=best["fusion_mode"],
            **best["weights"],
            tier1_floor=best["tier1_floor"],
            tier2_floor=best["tier2_floor"],
            tier2_ceiling=best["tier2_ceiling"],
        )
        local_grid = _refine_grid(base_cfg, refine_step, refine_radius)
        floor_grid = [
            (0.98, 1.0, 0.40, 0.55),
            (0.99, 1.0, 0.40, 0.55),
            (0.995, 1.0, 0.40, 0.55),
            (0.99, 1.0, 0.45, 0.60),
            (0.99, 1.0, 0.50, 0.65),
        ]
        seen = {
            (
                best["weights"]["w_t1"],
                best["weights"]["w_t2"],
                best["weights"]["w_mass"],
                best["gate"],
                best["tier1_floor"],
                best["tier2_floor"],
                best["tier2_ceiling"],
            )
        }
        for weights in local_grid:
            for t1f, t1c, t2f, t2c in floor_grid:
                for gate in gates:
                    key = (
                        weights["w_t1"],
                        weights["w_t2"],
                        weights["w_mass"],
                        gate,
                        t1f,
                        t2f,
                        t2c,
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    fusion_config = _make_fusion(
                        config.fusion,
                        best["fusion_mode"],
                        weights,
                        tier1_floor=t1f,
                        tier1_ceiling=t1c,
                        tier2_floor=t2f,
                        tier2_ceiling=t2c,
                    )
                    evaluated = _evaluate_config(
                        config, caches, fusion_config, gate, modes, enveda_keys
                    )
                    valid = _is_valid(evaluated, closed_world_floor)
                    novel = float(evaluated["mode_scores"].get("novel_db", 0.0))
                    enveda = float(evaluated["enveda_180_mrr@25"])
                    record = {
                        "stage": "B",
                        "fusion_mode": best["fusion_mode"],
                        "weights": weights,
                        "gate": gate,
                        "tier1_floor": t1f,
                        "tier1_ceiling": t1c,
                        "tier2_floor": t2f,
                        "tier2_ceiling": t2c,
                        "valid": valid,
                        "objective": novel if valid else -1.0,
                        "novel_db_mrr@25": novel,
                        "closed_world_mrr@25": float(
                            evaluated["mode_scores"].get("closed_world", 0.0)
                        ),
                        "enveda_180_mrr@25": enveda,
                        "mode_scores": evaluated["mode_scores"],
                    }
                    results.append(record)

    best = _select_best(results, enveda_floor)
    results.sort(
        key=lambda r: (
            r["valid"],
            r["novel_db_mrr@25"],
            r["closed_world_mrr@25"],
            r["enveda_180_mrr@25"],
        ),
        reverse=True,
    )
    report = {
        "best": best,
        "best_novel_db_mrr": best["novel_db_mrr@25"],
        "constraint_closed_world_mrr": closed_world_floor,
        "constraint_enveda_180_mrr": enveda_floor,
        "weight_step": weight_step,
        "refine_step": refine_step,
        "refine_radius": refine_radius,
        "n_configs": len(results),
        "top_results": results[:100],
        "config_hash": config_hash(config),
    }
    with open(Path(output_dir) / "calibration_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    fusion_weights = {
        "mode": best["fusion_mode"],
        "w_t1": best["weights"]["w_t1"],
        "w_t2": best["weights"]["w_t2"],
        "w_mass": best["weights"]["w_mass"],
        "w_prior": best["weights"]["w_prior"],
        "w_t3": 0.0,
        "tier1_floor": best["tier1_floor"],
        "tier1_ceiling": best.get("tier1_ceiling", 1.0),
        "tier2_floor": best["tier2_floor"],
        "tier2_ceiling": best["tier2_ceiling"],
        "activation_gate": best["gate"],
        "novel_db_mrr@25": best["novel_db_mrr@25"],
        "closed_world_mrr@25": best["closed_world_mrr@25"],
        "enveda_180_mrr@25": best["enveda_180_mrr@25"],
        "config_hash": config_hash(config),
    }
    weights_path = Path(artifact_root) / "models" / "fusion_weights.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with open(weights_path, "w") as f:
        json.dump(fusion_weights, f, indent=2)
    print(f"Best weights saved to {weights_path}")
    print(
        f"Calibration complete: novel_db={best['novel_db_mrr@25']:.4f} "
        f"closed_world={best['closed_world_mrr@25']:.4f} "
        f"enveda-180={best['enveda_180_mrr@25']:.4f}"
    )
    return report


def config_hash(config: Config) -> str:
    import hashlib

    data = dataclasses.asdict(config)
    json_str = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(json_str.encode()).hexdigest()
