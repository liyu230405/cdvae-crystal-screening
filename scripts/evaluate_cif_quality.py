#!/usr/bin/env python
import argparse
import csv
import json
import signal
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure

from chemistry_validity import smact_validity, structure_validity


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("timed out")


def bounded_smact_validity(elem_order, comp_counts, timeout_s=5):
    if len(elem_order) > 6:
        return False, "composition_invalid_too_many_elements"

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_s)
    try:
        return bool(smact_validity(tuple(elem_order), tuple(comp_counts))), ""
    except TimeoutError:
        return False, "composition_invalid_smact_timeout"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def reduced_counts(species_numbers):
    counts = np.array(list(Counter(species_numbers).values()), dtype=int)
    divisor = np.gcd.reduce(counts)
    return (counts // divisor).astype(int)


def min_pair_distance(structure):
    if len(structure) < 2:
        return None
    dist_mat = structure.distance_matrix
    dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * 1e6)
    return float(dist_mat.min())


def evaluate_one(path, cutoff):
    row = {
        "file": str(path),
        "readable": False,
        "comp_valid": False,
        "struct_valid": False,
        "valid": False,
        "formula": "",
        "num_sites": None,
        "volume": None,
        "density": None,
        "min_distance": None,
        "reason": "",
    }

    try:
        structure = Structure.from_file(path)
        row["readable"] = True
    except Exception as exc:
        row["reason"] = f"read_error: {type(exc).__name__}: {exc}"
        return row

    try:
        species_numbers = [int(Element(str(site.specie)).Z) for site in structure]
        elem_order = sorted(Counter(species_numbers).keys())
        comp_counts = []
        for elem in elem_order:
            comp_counts.append(sum(1 for z in species_numbers if z == elem))
        comp_counts = np.array(comp_counts, dtype=int)
        comp_counts = (comp_counts // np.gcd.reduce(comp_counts)).astype(int)

        row["formula"] = structure.composition.reduced_formula
        row["num_sites"] = len(structure)
        row["volume"] = float(structure.volume)
        row["density"] = float(structure.density)
        row["min_distance"] = min_pair_distance(structure)
        row["comp_valid"], comp_reason = bounded_smact_validity(elem_order, comp_counts)
        row["struct_valid"] = bool(structure_validity(structure, cutoff=cutoff))
        row["valid"] = bool(row["comp_valid"] and row["struct_valid"])

        if not row["comp_valid"]:
            row["reason"] = comp_reason or "composition_invalid"
        elif not row["struct_valid"]:
            row["reason"] = "structure_invalid"
        else:
            row["reason"] = "ok"
    except Exception as exc:
        row["reason"] = f"eval_error: {type(exc).__name__}: {exc}"

    return row


def summarize(rows):
    total = len(rows)
    readable = sum(r["readable"] for r in rows)
    comp_valid = sum(r["comp_valid"] for r in rows)
    struct_valid = sum(r["struct_valid"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    formulas = Counter(r["formula"] for r in rows if r["formula"])
    reasons = Counter(r["reason"] for r in rows)

    numeric_keys = ["num_sites", "volume", "density", "min_distance"]
    stats = {}
    for key in numeric_keys:
        values = [r[key] for r in rows if r[key] is not None]
        if values:
            stats[key] = {
                "min": float(np.min(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values)),
            }

    return {
        "total": total,
        "readable": readable,
        "readable_rate": readable / total if total else 0,
        "comp_valid": comp_valid,
        "comp_valid_rate": comp_valid / total if total else 0,
        "struct_valid": struct_valid,
        "struct_valid_rate": struct_valid / total if total else 0,
        "valid": valid,
        "valid_rate": valid / total if total else 0,
        "top_formulas": formulas.most_common(20),
        "reasons": reasons.most_common(),
        "stats": stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif_dir", required=True, type=Path)
    parser.add_argument("--out_json", required=True, type=Path)
    parser.add_argument("--out_csv", required=True, type=Path)
    parser.add_argument("--cutoff", type=float, default=0.5)
    args = parser.parse_args()

    paths = sorted(args.cif_dir.glob("*.cif"))
    rows = [evaluate_one(path, args.cutoff) for path in paths]
    summary = summarize(rows)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "file", "readable", "comp_valid", "struct_valid", "valid", "formula",
        "num_sites", "volume", "density", "min_distance", "reason",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
