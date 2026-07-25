#!/usr/bin/env python
"""DFT-pre-screen physical/chemical proxy metrics for generated CIFs.

This script does not run DFT and does not prove thermodynamic stability.
It reports lightweight structure, geometry, chemistry, and electrostatic
proxy metrics to help rank generated crystals before expensive validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.analysis.ewald import EwaldSummation
from pymatgen.core import Element, Structure


try:
    from chemistry_validity import smact_validity
except Exception:
    smact_validity = None


class TimeoutError(Exception):
    pass


def _timeout_handler(signum: int, frame: Any) -> None:
    raise TimeoutError("timed out")


def finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def infer_checkpoint_name(cif_dir: Path) -> str:
    name = cif_dir.name
    return name[:-4] if name.endswith("_gen") else name


def cif_paths_for(cif_dir: Path, limit: int) -> list[Path]:
    paths = sorted(cif_dir.glob("*.cif"))
    if limit and limit > 0:
        return paths[:limit]
    return paths


def min_pair_distance(structure: Structure) -> float | None:
    if len(structure) < 2:
        return None
    dist_mat = structure.distance_matrix + np.eye(len(structure)) * 1e9
    return float(np.min(dist_mat))


def radius_value(element: Element) -> float | None:
    for attr in ("covalent_radius", "atomic_radius_calculated", "atomic_radius"):
        value = getattr(element, attr, None)
        if value is None:
            continue
        numeric = finite_or_none(value)
        if numeric is not None and numeric > 0:
            return numeric
    return None


def radius_collision_metrics(structure: Structure, threshold: float) -> dict[str, Any]:
    unknown: set[str] = set()
    ratios: list[float] = []
    collision_count = 0

    for i in range(len(structure)):
        elem_i = Element(str(structure[i].specie.symbol))
        r_i = radius_value(elem_i)
        if r_i is None:
            unknown.add(elem_i.symbol)
            continue
        for j in range(i + 1, len(structure)):
            elem_j = Element(str(structure[j].specie.symbol))
            r_j = radius_value(elem_j)
            if r_j is None:
                unknown.add(elem_j.symbol)
                continue
            radius_sum = r_i + r_j
            if radius_sum <= 0:
                continue
            ratio = float(structure.distance_matrix[i, j] / radius_sum)
            ratios.append(ratio)
            if ratio < threshold:
                collision_count += 1

    return {
        "min_radius_ratio": float(np.min(ratios)) if ratios else None,
        "collision_pair_count": collision_count,
        "radius_collision": collision_count > 0,
        "unknown_radius_elements": ",".join(sorted(unknown)),
        "radius_pairs_checked": len(ratios),
    }


def lattice_is_abnormal(structure: Structure) -> tuple[bool, str]:
    lat = structure.lattice
    lengths = [lat.a, lat.b, lat.c]
    angles = [lat.alpha, lat.beta, lat.gamma]
    reasons = []
    if any(not math.isfinite(x) or x <= 0 for x in lengths + angles):
        reasons.append("nonfinite_or_nonpositive_lattice")
    if any(x < 1.5 or x > 80 for x in lengths):
        reasons.append("length_outside_1p5_80a")
    if any(x < 30 or x > 150 for x in angles):
        reasons.append("angle_outside_30_150deg")
    return bool(reasons), ";".join(reasons)


def bounded_smact_check(structure: Structure, timeout_s: int) -> tuple[bool | None, str]:
    if smact_validity is None:
        return None, "smact_unavailable"
    species_numbers = [int(Element(str(site.specie.symbol)).Z) for site in structure]
    counts = Counter(species_numbers)
    elem_order = sorted(counts.keys())
    if len(elem_order) > 6:
        return False, "smact_skipped_too_many_elements"
    comp_counts = np.array([counts[z] for z in elem_order], dtype=int)
    gcd = np.gcd.reduce(comp_counts)
    comp_counts = (comp_counts // gcd).astype(int)

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_s)
    try:
        return bool(smact_validity(tuple(elem_order), tuple(comp_counts))), ""
    except TimeoutError:
        return False, "smact_timeout"
    except Exception as exc:
        return None, f"smact_error:{type(exc).__name__}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def oxidation_guess(structure: Structure, timeout_s: int) -> tuple[dict[str, float] | None, str]:
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_s)
    try:
        guesses = structure.composition.oxi_state_guesses()
    except TimeoutError:
        return None, "oxidation_guess_timeout"
    except Exception as exc:
        return None, f"oxidation_guess_error:{type(exc).__name__}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    if not guesses:
        return None, "oxidation_guess_empty"
    first = {str(k): float(v) for k, v in guesses[0].items()}
    return first, ""


def ewald_metrics(structure: Structure, oxidation_states: dict[str, float] | None) -> dict[str, Any]:
    if not oxidation_states:
        return {
            "ewald_success": False,
            "ewald_energy": None,
            "ewald_energy_per_atom": None,
            "ewald_reason": "no_oxidation_states",
        }
    try:
        charged = structure.copy()
        charged.add_oxidation_state_by_element(oxidation_states)
        ewald = EwaldSummation(charged)
        energy = float(ewald.total_energy)
        return {
            "ewald_success": True,
            "ewald_energy": energy,
            "ewald_energy_per_atom": energy / len(charged) if len(charged) else None,
            "ewald_reason": "",
        }
    except Exception as exc:
        return {
            "ewald_success": False,
            "ewald_energy": None,
            "ewald_energy_per_atom": None,
            "ewald_reason": f"ewald_error:{type(exc).__name__}",
        }


def bool_pass(value: float | None, low: float, high: float) -> bool | None:
    if value is None:
        return None
    return low <= value <= high


def evaluate_one(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    row: dict[str, Any] = {
        "file": str(path),
        "name": path.stem,
        "parse_success": False,
        "formula": "",
        "num_sites": None,
        "volume": None,
        "density": None,
        "volume_per_atom": None,
        "lattice_a": None,
        "lattice_b": None,
        "lattice_c": None,
        "lattice_alpha": None,
        "lattice_beta": None,
        "lattice_gamma": None,
        "min_pair_distance": None,
        "min_distance_pass": False,
        "density_reasonable": False,
        "volume_per_atom_reasonable": False,
        "lattice_abnormal": True,
        "lattice_abnormal_reason": "not_parsed",
        "min_radius_ratio": None,
        "collision_pair_count": None,
        "radius_collision": None,
        "unknown_radius_elements": "",
        "radius_pairs_checked": None,
        "composition_validity": None,
        "composition_validity_method": "none",
        "composition_validity_reason": "",
        "oxidation_guess_success": False,
        "oxidation_states": "",
        "charge_neutral_candidate": False,
        "ewald_success": False,
        "ewald_energy": None,
        "ewald_energy_per_atom": None,
        "ewald_reason": "",
        "hard_filter_pass": False,
        "reason": "",
    }

    try:
        structure = Structure.from_file(path)
        row["parse_success"] = True
    except Exception as exc:
        row["reason"] = f"parse_error:{type(exc).__name__}:{exc}"
        return row

    try:
        lat = structure.lattice
        num_sites = len(structure)
        volume = finite_or_none(structure.volume)
        density = finite_or_none(structure.density)
        volume_per_atom = volume / num_sites if volume is not None and num_sites else None
        min_dist = min_pair_distance(structure)
        lattice_abnormal, lattice_reason = lattice_is_abnormal(structure)

        row.update(
            {
                "formula": structure.composition.reduced_formula,
                "num_sites": num_sites,
                "volume": volume,
                "density": density,
                "volume_per_atom": volume_per_atom,
                "lattice_a": finite_or_none(lat.a),
                "lattice_b": finite_or_none(lat.b),
                "lattice_c": finite_or_none(lat.c),
                "lattice_alpha": finite_or_none(lat.alpha),
                "lattice_beta": finite_or_none(lat.beta),
                "lattice_gamma": finite_or_none(lat.gamma),
                "min_pair_distance": min_dist,
                "min_distance_pass": bool(min_dist is not None and min_dist >= args.min_distance),
                "density_reasonable": bool(bool_pass(density, args.density_min, args.density_max)),
                "volume_per_atom_reasonable": bool(
                    bool_pass(volume_per_atom, args.volume_per_atom_min, args.volume_per_atom_max)
                ),
                "lattice_abnormal": lattice_abnormal,
                "lattice_abnormal_reason": lattice_reason,
            }
        )
        row.update(radius_collision_metrics(structure, args.radius_collision_ratio))

        smact_ok, smact_reason = bounded_smact_check(structure, args.smact_timeout_s)
        if smact_ok is not None:
            row["composition_validity"] = smact_ok
            row["composition_validity_method"] = "smact"
            row["composition_validity_reason"] = smact_reason

        oxi_states, oxi_reason = oxidation_guess(structure, args.oxidation_timeout_s)
        if oxi_states:
            row["oxidation_guess_success"] = True
            row["oxidation_states"] = json.dumps(oxi_states, sort_keys=True)
            row["charge_neutral_candidate"] = True
            if row["composition_validity"] is None:
                row["composition_validity"] = True
                row["composition_validity_method"] = "pymatgen_oxidation_guess"
        else:
            row["composition_validity_reason"] = row["composition_validity_reason"] or oxi_reason
            if row["composition_validity"] is None:
                row["composition_validity"] = False
                row["composition_validity_method"] = "pymatgen_oxidation_guess"

        row.update(ewald_metrics(structure, oxi_states))

        row["hard_filter_pass"] = bool(
            row["parse_success"]
            and row["min_distance_pass"]
            and row["density_reasonable"]
            and row["volume_per_atom_reasonable"]
            and not row["lattice_abnormal"]
            and not row["radius_collision"]
            and row["charge_neutral_candidate"]
        )
        row["reason"] = "ok"
    except Exception as exc:
        row["reason"] = f"eval_error:{type(exc).__name__}:{exc}"

    return row


def values(rows: list[dict[str, Any]], key: str) -> list[float]:
    out = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            out.append(float(value))
    return out


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(bool(row.get(key)) for row in rows) / len(rows) if rows else 0.0


def summarize(checkpoint: str, cif_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "checkpoint": checkpoint,
        "cif_dir": str(cif_dir),
        "total_cifs": len(rows),
        "parse_success_rate": rate(rows, "parse_success"),
        "min_distance_pass_rate": rate(rows, "min_distance_pass"),
        "density_reasonable_rate": rate(rows, "density_reasonable"),
        "volume_per_atom_reasonable_rate": rate(rows, "volume_per_atom_reasonable"),
        "lattice_abnormal_rate": rate(rows, "lattice_abnormal"),
        "radius_collision_rate": rate(rows, "radius_collision"),
        "oxidation_guess_success_rate": rate(rows, "oxidation_guess_success"),
        "charge_neutral_candidate_rate": rate(rows, "charge_neutral_candidate"),
        "ewald_success_rate": rate(rows, "ewald_success"),
        "hard_filter_pass_count": sum(bool(row.get("hard_filter_pass")) for row in rows),
        "hard_filter_pass_rate": rate(rows, "hard_filter_pass"),
        "reason_counts": Counter(str(row.get("reason", "")) for row in rows).most_common(),
        "ewald_reason_counts": Counter(str(row.get("ewald_reason", "")) for row in rows).most_common(),
    }
    for key in [
        "density",
        "volume_per_atom",
        "min_pair_distance",
        "min_radius_ratio",
        "ewald_energy_per_atom",
    ]:
        nums = values(rows, key)
        summary[f"mean_{key}"] = float(np.mean(nums)) if nums else None
        summary[f"median_{key}"] = float(np.median(nums)) if nums else None
    return summary


def write_outputs(rows: list[dict[str, Any]], summary: dict[str, Any], out_prefix: Path) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    summary_path = out_prefix.parent / f"{out_prefix.name}_summary.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cif_dirs", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=20, help="0 means all CIFs")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--min-distance", type=float, default=1.0)
    parser.add_argument("--density-min", type=float, default=0.05)
    parser.add_argument("--density-max", type=float, default=25.0)
    parser.add_argument("--volume-per-atom-min", type=float, default=2.0)
    parser.add_argument("--volume-per-atom-max", type=float, default=120.0)
    parser.add_argument("--radius-collision-ratio", type=float, default=0.6)
    parser.add_argument("--smact-timeout-s", type=int, default=5)
    parser.add_argument("--oxidation-timeout-s", type=int, default=5)
    args = parser.parse_args()

    summaries = []
    for cif_dir in args.cif_dirs:
        checkpoint = infer_checkpoint_name(cif_dir)
        paths = cif_paths_for(cif_dir, args.limit)
        rows = [evaluate_one(path, args) for path in paths]
        summary = summarize(checkpoint, cif_dir, rows)
        summaries.append(summary)
        out_prefix = args.out_dir / f"physical_proxy_{checkpoint}"
        write_outputs(rows, summary, out_prefix)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    if len(summaries) > 1:
        combined_path = args.out_dir / "physical_proxy_summary_all.json"
        with combined_path.open("w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
