#!/usr/bin/env python
"""Evaluate generated CIFs with CHGNet as a fast physical proxy.

This is a DFT pre-screening layer, not a replacement for DFT stability.
The reported energies are CHGNet/MLIP energies and should be treated as
relative proxy scores for ranking generated candidates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Structure

from chgnet.model import CHGNet
from chgnet.model.dynamics import StructOptimizer


def min_distance(structure: Structure) -> float | None:
    if len(structure) < 2:
        return None
    distances = structure.distance_matrix
    distances = distances + np.eye(len(structure)) * 1e9
    return float(np.min(distances))


class Timeout:
    def __init__(self, seconds: int | None):
        self.seconds = seconds

    def __enter__(self) -> None:
        if not self.seconds:
            return

        def handler(signum: int, frame: Any) -> None:
            raise TimeoutError(f"Timed out after {self.seconds}s")

        signal.signal(signal.SIGALRM, handler)
        signal.alarm(self.seconds)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.seconds:
            signal.alarm(0)


def finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def predict(model: CHGNet, structure: Structure) -> dict[str, Any]:
    pred = model.predict_structure(structure)
    forces = np.asarray(pred.get("f", []), dtype=float)
    max_force = float(np.max(np.linalg.norm(forces, axis=1))) if forces.size else None
    energy_per_atom = finite_or_none(pred.get("e"))
    return {
        "energy_per_atom": energy_per_atom,
        "energy_total": energy_per_atom * len(structure) if energy_per_atom is not None else None,
        "max_force": max_force,
    }


def evaluate_one(
    cif_path: Path,
    model: CHGNet,
    optimizer: StructOptimizer | None,
    *,
    relax: bool,
    fmax: float,
    steps: int,
    timeout_s: int | None,
    relaxed_dir: Path | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "cif": str(cif_path),
        "name": cif_path.stem,
        "parse_success": False,
        "chgnet_success": False,
        "relax_attempted": relax,
        "relax_success": False,
        "error": "",
    }
    started = time.time()
    try:
        structure = Structure.from_file(cif_path)
        row.update(
            {
                "parse_success": True,
                "formula": structure.composition.reduced_formula,
                "num_sites": len(structure),
                "initial_volume": float(structure.volume),
                "initial_density": float(structure.density),
                "initial_min_distance": min_distance(structure),
            }
        )
        initial = predict(model, structure)
        row.update({f"initial_{k}": v for k, v in initial.items()})
        row["chgnet_success"] = True

        final_structure = structure
        if relax:
            if optimizer is None:
                raise RuntimeError("relax=True requires a StructOptimizer")
            with Timeout(timeout_s):
                result = optimizer.relax(
                    structure,
                    fmax=fmax,
                    steps=steps,
                    relax_cell=True,
                    verbose=False,
                    loginterval=steps + 1,
                )
            final_structure = result["final_structure"]
            final = predict(model, final_structure)
            row.update({f"relaxed_{k}": v for k, v in final.items()})
            row.update(
                {
                    "relax_success": True,
                    "relaxed_volume": float(final_structure.volume),
                    "relaxed_density": float(final_structure.density),
                    "relaxed_min_distance": min_distance(final_structure),
                    "volume_change_frac": (
                        float(final_structure.volume / structure.volume - 1)
                        if structure.volume
                        else None
                    ),
                }
            )
            if (
                row.get("initial_energy_per_atom") is not None
                and row.get("relaxed_energy_per_atom") is not None
            ):
                row["relax_energy_drop_per_atom"] = (
                    row["initial_energy_per_atom"] - row["relaxed_energy_per_atom"]
                )
            if relaxed_dir is not None:
                relaxed_dir.mkdir(parents=True, exist_ok=True)
                final_structure.to(filename=str(relaxed_dir / f"{cif_path.stem}.relaxed.cif"))
    except Exception as exc:
        row["error"] = repr(exc)
    row["elapsed_s"] = round(time.time() - started, 3)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def vals(key: str) -> list[float]:
        out = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                out.append(float(value))
        return out

    summary: dict[str, Any] = {
        "num_cifs": len(rows),
        "parse_success_rate": sum(bool(r.get("parse_success")) for r in rows) / len(rows)
        if rows
        else 0,
        "chgnet_success_rate": sum(bool(r.get("chgnet_success")) for r in rows) / len(rows)
        if rows
        else 0,
        "relax_success_rate": sum(bool(r.get("relax_success")) for r in rows) / len(rows)
        if rows and any(r.get("relax_attempted") for r in rows)
        else None,
    }
    for key in [
        "initial_energy_per_atom",
        "initial_max_force",
        "relaxed_energy_per_atom",
        "relaxed_max_force",
        "relax_energy_drop_per_atom",
        "volume_change_frac",
        "relaxed_min_distance",
        "elapsed_s",
    ]:
        numbers = vals(key)
        if numbers:
            summary[f"{key}_mean"] = float(np.mean(numbers))
            summary[f"{key}_median"] = float(np.median(numbers))
            summary[f"{key}_min"] = float(np.min(numbers))
            summary[f"{key}_max"] = float(np.max(numbers))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cif_dir", type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--relax", action="store_true")
    parser.add_argument("--fmax", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--relaxed-dir", type=Path)
    args = parser.parse_args()

    cif_paths = sorted(args.cif_dir.glob("*.cif"))
    if args.limit and args.limit > 0:
        cif_paths = cif_paths[: args.limit]

    model = CHGNet.load(use_device=args.device)
    optimizer = (
        StructOptimizer(model=model, use_device=args.device, on_isolated_atoms="warn")
        if args.relax
        else None
    )
    # predict_structure uses the model's device. This mirrors StructOptimizer when possible.
    try:
        model.to(args.device)
    except Exception:
        pass

    rows = [
        evaluate_one(
            path,
            model,
            optimizer,
            relax=args.relax,
            fmax=args.fmax,
            steps=args.steps,
            timeout_s=args.timeout_s,
            relaxed_dir=args.relaxed_dir,
        )
        for path in cif_paths
    ]
    summary = summarize(rows)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )

    fieldnames = sorted({key for row in rows for key in row})
    with args.out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
