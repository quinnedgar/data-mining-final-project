"""
Fusion calibration (M5, revised in TASK 9).

Per-query tier results are cached once per (mode, fold), so every grid point
is pure re-ranking and does not re-run Tier 1 or Tier 2.

TASK 9 change: the objective is a weighted mean of MRR@25 over the realistic
modes ``known_loo`` and ``novel_coconut`` (see ``eval/splits.py``). The old
objective (``novel_db`` subject to a ``closed_world`` floor) rewarded a Tier 1
floor of 0.99 because ``closed_world`` is a self-match; it is no longer the
default. The grid now also searches Tier 1 confidence floors, the activation
gate (1.01 = Tier 2 always on), Tier 2 floors, and the source prior.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..config import Config, FusionConfig
from ..pipeline.infer import load_artifacts
from .harness import cache_fold, evaluate_cached, load_library_map

DEFAULT_OBJECTIVE = {"known_loo": 0.5, "novel_coconut": 0.5}

TIER1_FLOORS_COARSE = (0.5, 0.7, 0.9, 0.99)
TIER1_FLOORS_FINE = (0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)
GATES_COARSE = (0.9, 1.01)
GATES_FINE = (0.9, 0.99, 1.01)
TIER2_BANDS_COARSE = ((0.0, 1.0), (0.5, 0.65))
TIER2_BANDS_FINE = (
    (0.0, 1.0),
    (0.2, 0.6),
    (0.3, 0.6),
    (0.4, 0.55),
    (0.4, 0.7),
    (0.5, 0.65),
    (0.5, 0.8),
)


def _simplex(n: int, step: float) -> list[tuple]:
    units = int(round(1.0 / step))
    out = []

    def rec(prefix, remaining, slots):
        if slots == 1:
            out.append(prefix + (remaining,))
            return
        for k in range(remaining + 1):
            rec(prefix + (k,), remaining - k, slots - 1)

    rec((), units, n)
    return [tuple(round(k * step, 3) for k in combo) for combo in out]


def _generate_weight_grid(step: float = 0.05, include_fp: bool = False) -> list[dict]:
    """Fusion weights on the simplex (sum 1). ``w_fp`` is included on request."""
    names = ["w_t1", "w_t2", "w_mass", "w_prior"] + (["w_fp"] if include_fp else [])
    grid = []
    for combo in _simplex(len(names), step):
        weights = dict(zip(names, combo))
        weights.setdefault("w_fp", 0.0)
        grid.append(weights)
    return grid


def _refine_grid(
    best: FusionConfig, step: float, radius: float, include_fp: bool = False
) -> list[dict]:
    """Local grid around the best weights (prior = remainder, sum 1)."""
    names = ["w_t1", "w_t2", "w_mass"] + (["w_fp"] if include_fp else [])
    base = {n: float(getattr(best, n)) for n in names}
    offsets = np.arange(-radius, radius + step / 2, step)
    out = []
    for deltas in np.array(np.meshgrid(*[offsets] * len(names))).T.reshape(-1, len(names)):
        weights = {n: round(base[n] + float(d), 3) for n, d in zip(names, deltas)}
        prior = round(1.0 - sum(weights.values()), 3)
        if min(weights.values()) < 0 or prior < -1e-9:
            continue
        weights["w_prior"] = max(0.0, prior)
        weights.setdefault("w_fp", 0.0)
        out.append(weights)
    return out


def _library_subset(library_map: dict, name: str) -> set:
    return {
        str(key)
        for key, libs in library_map.items()
        if libs is not None and name in libs
    }


def _subset_mrr(records: list[dict], keys: set) -> Optional[float]:
    n = sum(1 for r in records if r["molecule_id"] in keys)
    if not n:
        return None
    vals = [
        1.0 / r["rank"]
        for r in records
        if r["molecule_id"] in keys and r["rank"] is not None and r["rank"] <= 25
    ]
    return float(sum(vals) / n)


class _Evaluator:
    """Scores one fusion setting over every cached (mode, fold)."""

    def __init__(
        self,
        config: Config,
        caches: dict,
        modes: Sequence[str],
        objective_weights: dict,
        constraints: dict,
        subsets: dict,
    ):
        self.config = config
        self.caches = caches
        self.modes = list(modes)
        self.objective_weights = objective_weights
        self.constraints = constraints
        self.subsets = subsets

    def __call__(self, fusion: FusionConfig, gate: float, stage: str) -> dict:
        mode_scores: dict[str, float] = {}
        subset_scores: dict[str, list] = {}
        for mode in self.modes:
            all_records = []
            for (cached_mode, fold), cached in self.caches.items():
                if cached_mode != mode:
                    continue
                metrics = evaluate_cached(
                    self.config, cached, fusion_config=fusion, gate=gate,
                    mode=mode, fold=fold,
                )
                all_records.extend(metrics["records"])
            ranks = [r["rank"] for r in all_records]
            mode_scores[mode] = float(
                np.mean([1.0 / r if r is not None and r <= 25 else 0.0 for r in ranks])
            ) if ranks else 0.0
            for name, keys in self.subsets.items():
                value = _subset_mrr(all_records, keys)
                if value is not None:
                    subset_scores[f"{mode}:{name}"] = value
        total_w = sum(self.objective_weights.get(m, 0.0) for m in self.modes) or 1.0
        objective = sum(
            self.objective_weights.get(m, 0.0) * mode_scores[m] for m in self.modes
        ) / total_w
        valid = all(
            mode_scores.get(m, 0.0) >= floor for m, floor in self.constraints.items()
        )
        return {
            "stage": stage,
            "fusion_mode": fusion.mode,
            "weights": {
                "w_t1": fusion.w_t1,
                "w_t2": fusion.w_t2,
                "w_mass": fusion.w_mass,
                "w_prior": fusion.w_prior,
                "w_fp": fusion.w_fp,
            },
            "gate": gate,
            "tier1_floor": fusion.tier1_floor,
            "tier1_ceiling": fusion.tier1_ceiling,
            "tier2_floor": fusion.tier2_floor,
            "tier2_ceiling": fusion.tier2_ceiling,
            "valid": valid,
            "objective": objective,
            "mode_scores": mode_scores,
            "subset_scores": subset_scores,
        }


def _rank_key(record: dict, modes: Sequence[str]) -> tuple:
    return (record["valid"], record["objective"]) + tuple(
        record["mode_scores"].get(m, 0.0) for m in modes
    )


def _fusion_from(base: FusionConfig, record: dict) -> FusionConfig:
    return dataclasses.replace(
        base,
        mode=record["fusion_mode"],
        tier1_floor=record["tier1_floor"],
        tier1_ceiling=record["tier1_ceiling"],
        tier2_floor=record["tier2_floor"],
        tier2_ceiling=record["tier2_ceiling"],
        **record["weights"],
    )


def calibrate_fusion(
    config: Config,
    modes: Sequence[str] = ("known_loo", "novel_coconut"),
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    limit_molecules: int = 50,
    weight_step: float = 0.1,
    refine_step: float = 0.05,
    refine_radius: float = 0.1,
    artifact_root: Optional[str] = None,
    output_dir: Optional[str] = None,
    objective_weights: Optional[dict] = None,
    constraints: Optional[dict] = None,
    refine: bool = True,
    query_libraries: Optional[Sequence[str]] = None,
    max_query_spectra: int = 0,
    loo_scope: str = "library",
    fusion_modes: Sequence[str] = ("hybrid",),
) -> dict:
    if artifact_root is None:
        artifact_root = config.paths.artifact_root
    if output_dir is None:
        output_dir = Path(artifact_root) / "calibration"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    objective_weights = dict(objective_weights or DEFAULT_OBJECTIVE)
    constraints = dict(constraints or {})

    base = load_artifacts(config)
    library_map = load_library_map(config)
    subsets = {
        "enveda-180": _library_subset(library_map, "enveda-180"),
        "enveda-np-examples": _library_subset(library_map, "enveda-np-examples"),
    }

    caches: dict[tuple[str, int], list] = {}
    for mode in modes:
        mode_folds = [0] if mode == "enveda_np_holdout" else list(folds)
        for fold in mode_folds:
            print(f"  caching {mode} fold {fold} ...", flush=True)
            caches[(mode, fold)] = cache_fold(
                config,
                mode,
                fold,
                limit_molecules=limit_molecules,
                base=base,
                library_map=library_map,
                query_libraries=query_libraries,
                max_query_spectra=max_query_spectra,
                loo_scope=loo_scope,
            )

    evaluate = _Evaluator(
        config, caches, modes, objective_weights, constraints, subsets
    )
    results: list[dict] = []

    # References: the submitted config and a mass-only baseline.
    reference = evaluate(config.fusion, config.tier2.activation_gate, "reference")
    mass_only = evaluate(
        dataclasses.replace(
            config.fusion, mode="hybrid", w_t1=0.0, w_t2=0.0, w_mass=1.0,
            w_prior=0.0, w_fp=0.0,
        ),
        config.tier2.activation_gate,
        "mass_only",
    )
    print(
        f"Reference (input config): objective={reference['objective']:.4f} "
        f"{reference['mode_scores']}"
    )
    print(
        f"Mass-only baseline:       objective={mass_only['objective']:.4f} "
        f"{mass_only['mode_scores']}"
    )

    include_fp = bool(config.tiers.fp_mlp)
    if include_fp:
        # Five weights: keep the confidence grids small (TASK 9 settled them).
        t1_coarse, gates_coarse, t2_coarse = (0.6, 0.7, 0.8), (0.99,), ((0.0, 1.0),)
        t1_fine, gates_fine = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85), (0.99,)
    else:
        t1_coarse, gates_coarse, t2_coarse = (
            TIER1_FLOORS_COARSE, GATES_COARSE, TIER2_BANDS_COARSE
        )
        t1_fine, gates_fine = TIER1_FLOORS_FINE, GATES_FINE
    weight_grid = _generate_weight_grid(weight_step, include_fp=include_fp)
    n_a = (
        len(fusion_modes) * len(weight_grid) * len(t1_coarse)
        * len(gates_coarse) * len(t2_coarse)
    )
    print(f"Stage A: {n_a} configurations", flush=True)
    for fusion_mode in fusion_modes:
        for weights in weight_grid:
            for t1f in t1_coarse:
                for t2f, t2c in t2_coarse:
                    for gate in gates_coarse:
                        fusion = dataclasses.replace(
                            config.fusion,
                            mode=fusion_mode,
                            tier1_floor=t1f,
                            tier1_ceiling=1.0,
                            tier2_floor=t2f,
                            tier2_ceiling=t2c,
                            **weights,
                        )
                        results.append(evaluate(fusion, gate, "A"))

    best = max(results, key=lambda r: _rank_key(r, modes))
    print(f"Stage A best: objective={best['objective']:.4f} {best['mode_scores']}")

    if refine:
        # B1: local weights x fine Tier 1 floors/ceilings x gates.
        base_fusion = _fusion_from(config.fusion, best)
        local = _refine_grid(base_fusion, refine_step, refine_radius, include_fp)
        print(f"Stage B1: {len(local)} weights x Tier 1 floors x gates", flush=True)
        for weights in local:
            for t1f in t1_fine:
                for t1c in sorted({1.0, round(min(1.0, t1f + 0.2), 3)}):
                    if t1c <= t1f:
                        continue
                    for gate in gates_fine:
                        fusion = dataclasses.replace(
                            base_fusion,
                            tier1_floor=t1f,
                            tier1_ceiling=t1c,
                            **weights,
                        )
                        results.append(evaluate(fusion, gate, "B1"))
        best = max(results, key=lambda r: _rank_key(r, modes))
        # B2: Tier 2 confidence band around the B1 winner.
        base_fusion = _fusion_from(config.fusion, best)
        for t2f, t2c in TIER2_BANDS_FINE:
            fusion = dataclasses.replace(
                base_fusion, tier2_floor=t2f, tier2_ceiling=t2c
            )
            results.append(evaluate(fusion, best["gate"], "B2"))
        best = max(results, key=lambda r: _rank_key(r, modes))

    results.sort(key=lambda r: _rank_key(r, modes), reverse=True)
    print(f"Best: objective={best['objective']:.4f} {best['mode_scores']}")

    report = {
        "best": best,
        "reference_input_config": reference,
        "mass_only_baseline": mass_only,
        "objective_weights": objective_weights,
        "constraints": constraints,
        "modes": list(modes),
        "folds": list(folds),
        "limit_molecules": limit_molecules,
        "query_libraries": list(query_libraries) if query_libraries else None,
        "max_query_spectra": max_query_spectra,
        "loo_scope": loo_scope,
        "n_queries": {f"{m}:{f}": len(c) for (m, f), c in caches.items()},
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
        **best["weights"],
        "w_t3": 0.0,
        "tier1_floor": best["tier1_floor"],
        "tier1_ceiling": best["tier1_ceiling"],
        "tier2_floor": best["tier2_floor"],
        "tier2_ceiling": best["tier2_ceiling"],
        "activation_gate": best["gate"],
        "objective": best["objective"],
        "mode_scores": best["mode_scores"],
        "config_hash": config_hash(config),
    }
    # Written next to the report (not artifacts/models/) so earlier calibration
    # records are not overwritten.
    with open(Path(output_dir) / "fusion_weights.json", "w") as f:
        json.dump(fusion_weights, f, indent=2)
    print(f"Wrote {Path(output_dir) / 'calibration_report.json'}")
    report["best_objective"] = best["objective"]
    return report


def config_hash(config: Config) -> str:
    import hashlib

    data = dataclasses.asdict(config)
    json_str = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(json_str.encode()).hexdigest()
