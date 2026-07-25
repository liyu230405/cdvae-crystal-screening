#!/usr/bin/env python
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core.structure import Structure
from scipy.stats import wasserstein_distance


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_quality_rows(path):
    rows = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows[Path(row["file"]).name] = row
    return rows


def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def as_float(value):
    if value in (None, ""):
        return None
    return float(value)


def shannon_entropy(values):
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return float(-sum((c / total) * math.log(c / total) for c in counts.values()))


def element_set(structure):
    return {str(el) for el in structure.composition.elements}


def read_train_structures(train_csv, limit=None):
    df = pd.read_csv(train_csv)
    if limit:
        df = df.head(limit)

    rows = []
    by_formula = defaultdict(list)
    formulas = set()
    elements = set()

    for idx, row in df.iterrows():
        try:
            structure = Structure.from_str(row["cif"], fmt="cif")
        except Exception:
            continue
        formula = structure.composition.reduced_formula
        item = {
            "idx": int(idx),
            "formula": formula,
            "structure": structure,
            "density": float(structure.density),
            "volume": float(structure.volume),
            "num_sites": int(len(structure)),
            "num_elements": int(len(structure.composition.elements)),
        }
        rows.append(item)
        by_formula[formula].append(structure)
        formulas.add(formula)
        elements.update(element_set(structure))

    return rows, by_formula, formulas, elements


def read_generated(cif_dir, quality_rows):
    items = []
    for path in sorted(Path(cif_dir).glob("*.cif")):
        q = quality_rows.get(path.name, {})
        try:
            structure = Structure.from_file(path)
            readable = True
            reason = q.get("reason", "ok")
        except Exception as exc:
            structure = None
            readable = False
            reason = f"read_error:{type(exc).__name__}"

        formula = q.get("formula") or (structure.composition.reduced_formula if structure else "")
        item = {
            "file": str(path),
            "name": path.name,
            "structure": structure,
            "readable": readable,
            "comp_valid": as_bool(q.get("comp_valid", False)),
            "struct_valid": as_bool(q.get("struct_valid", False)),
            "valid": as_bool(q.get("valid", False)),
            "formula": formula,
            "num_sites": int(float(q["num_sites"])) if q.get("num_sites") else (len(structure) if structure else None),
            "volume": as_float(q.get("volume")),
            "density": as_float(q.get("density")),
            "min_distance": as_float(q.get("min_distance")),
            "reason": reason,
        }
        if structure is not None:
            item["num_elements"] = int(len(structure.composition.elements))
            item["elements"] = sorted(element_set(structure))
        else:
            item["num_elements"] = None
            item["elements"] = []
        items.append(item)
    return items


def assign_unique_clusters(items, matcher):
    clusters = []
    for item in items:
        if not item["valid"] or item["structure"] is None:
            item["unique_cluster_id"] = None
            item["is_unique_representative"] = False
            continue

        assigned = False
        for cluster_id, rep in enumerate(clusters):
            try:
                if matcher.fit(item["structure"], rep):
                    item["unique_cluster_id"] = cluster_id
                    item["is_unique_representative"] = False
                    assigned = True
                    break
            except Exception:
                pass
        if not assigned:
            item["unique_cluster_id"] = len(clusters)
            item["is_unique_representative"] = True
            clusters.append(item["structure"])
    return clusters


def assign_novelty(items, train_by_formula, train_formulas, matcher):
    for item in items:
        if not item["valid"] or item["structure"] is None:
            item["novel_formula"] = False
            item["novel_structure"] = False
            continue

        formula = item["formula"]
        item["novel_formula"] = formula not in train_formulas
        if item["novel_formula"]:
            item["novel_structure"] = True
            continue

        is_match = False
        for train_structure in train_by_formula.get(formula, []):
            try:
                if matcher.fit(item["structure"], train_structure):
                    is_match = True
                    break
            except Exception:
                pass
        item["novel_structure"] = not is_match


def numeric_values(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def stats(values):
    if not values:
        return {"min": None, "mean": None, "median": None, "max": None}
    arr = np.array(values, dtype=float)
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def summarize(exp_name, dataset, items, train_rows, train_formulas, train_elements, quality_summary):
    total = len(items)
    valid_items = [x for x in items if x["valid"]]
    strict_items = [x for x in valid_items if x["min_distance"] is not None and x["min_distance"] >= 1.0]
    unique_reps = [x for x in valid_items if x["is_unique_representative"]]
    novel_formula_items = [x for x in valid_items if x["novel_formula"]]
    novel_structure_items = [x for x in valid_items if x["novel_structure"]]
    vun_items = [x for x in valid_items if x["is_unique_representative"] and x["novel_structure"]]
    strict_vun_items = [x for x in vun_items if x in strict_items]

    gen_elements = set()
    for item in valid_items:
        gen_elements.update(item["elements"])

    gen_formula_counts = Counter(x["formula"] for x in valid_items)
    train_formula_counts = Counter(x["formula"] for x in train_rows)

    dist = {}
    for key in ["density", "volume", "num_sites", "num_elements"]:
        gen_vals = numeric_values(valid_items, key)
        train_vals = numeric_values(train_rows, key)
        dist[key] = {
            "generated": stats(gen_vals),
            "train": stats(train_vals),
            "wasserstein": float(wasserstein_distance(gen_vals, train_vals)) if gen_vals and train_vals else None,
        }

    return {
        "experiment": exp_name,
        "dataset": dataset,
        "total": total,
        "readable": quality_summary.get("readable"),
        "readable_rate": quality_summary.get("readable_rate"),
        "comp_valid": quality_summary.get("comp_valid"),
        "comp_valid_rate": quality_summary.get("comp_valid_rate"),
        "struct_valid": quality_summary.get("struct_valid"),
        "struct_valid_rate": quality_summary.get("struct_valid_rate"),
        "valid": len(valid_items),
        "valid_rate": len(valid_items) / total if total else 0,
        "strict_valid_min_distance_ge_1a": len(strict_items),
        "strict_valid_min_distance_ge_1a_rate": len(strict_items) / total if total else 0,
        "unique_formula_count": len(gen_formula_counts),
        "unique_structure_count": len(unique_reps),
        "unique_structure_rate_among_valid": len(unique_reps) / len(valid_items) if valid_items else 0,
        "novel_formula_count": len(novel_formula_items),
        "novel_formula_rate_among_valid": len(novel_formula_items) / len(valid_items) if valid_items else 0,
        "novel_structure_count": len(novel_structure_items),
        "novel_structure_rate_among_valid": len(novel_structure_items) / len(valid_items) if valid_items else 0,
        "vun_count": len(vun_items),
        "vun_rate": len(vun_items) / total if total else 0,
        "strict_vun_count": len(strict_vun_items),
        "strict_vun_rate": len(strict_vun_items) / total if total else 0,
        "formula_entropy": shannon_entropy([x["formula"] for x in valid_items]),
        "train_formula_entropy": shannon_entropy([x["formula"] for x in train_rows]),
        "element_coverage_count": len(gen_elements & train_elements),
        "element_coverage_rate_vs_train": len(gen_elements & train_elements) / len(train_elements) if train_elements else 0,
        "generated_element_count": len(gen_elements),
        "train_element_count": len(train_elements),
        "top_generated_formulas": gen_formula_counts.most_common(20),
        "top_train_formulas": train_formula_counts.most_common(20),
        "distribution_fit": dist,
    }


def write_report(summary, out_md):
    lines = [
        f"# CrystalGen Benchmark: {summary['experiment']}",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Generated CIFs: {summary['total']}",
        f"- Valid: {summary['valid']} ({summary['valid_rate']:.2%})",
        f"- Strict valid, min distance >= 1 A: {summary['strict_valid_min_distance_ge_1a']} ({summary['strict_valid_min_distance_ge_1a_rate']:.2%})",
        f"- Unique formulas: {summary['unique_formula_count']}",
        f"- Unique structures: {summary['unique_structure_count']} ({summary['unique_structure_rate_among_valid']:.2%} of valid)",
        f"- Novel formulas: {summary['novel_formula_count']} ({summary['novel_formula_rate_among_valid']:.2%} of valid)",
        f"- Novel structures: {summary['novel_structure_count']} ({summary['novel_structure_rate_among_valid']:.2%} of valid)",
        f"- VUN: {summary['vun_count']} ({summary['vun_rate']:.2%} of generated)",
        f"- Strict VUN: {summary['strict_vun_count']} ({summary['strict_vun_rate']:.2%} of generated)",
        "",
        "## Distribution Fit",
        "",
        "| Metric | Generated median | Train median | Wasserstein |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, value in summary["distribution_fit"].items():
        lines.append(
            f"| {key} | {value['generated']['median']} | {value['train']['median']} | {value['wasserstein']} |"
        )
    lines.extend(["", "## Top Generated Formulas", ""])
    for formula, count in summary["top_generated_formulas"][:20]:
        lines.append(f"- {formula}: {count}")
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--dataset", default="perov")
    parser.add_argument("--cif_dir", required=True, type=Path)
    parser.add_argument("--quality_json", required=True, type=Path)
    parser.add_argument("--quality_csv", required=True, type=Path)
    parser.add_argument("--train_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--train_limit", type=int, default=None)
    parser.add_argument("--ltol", type=float, default=0.3)
    parser.add_argument("--stol", type=float, default=0.5)
    parser.add_argument("--angle_tol", type=float, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matcher = StructureMatcher(ltol=args.ltol, stol=args.stol, angle_tol=args.angle_tol)

    quality_summary = load_json(args.quality_json)
    quality_rows = load_quality_rows(args.quality_csv)
    train_rows, train_by_formula, train_formulas, train_elements = read_train_structures(
        args.train_csv, limit=args.train_limit
    )
    items = read_generated(args.cif_dir, quality_rows)

    assign_unique_clusters(items, matcher)
    assign_novelty(items, train_by_formula, train_formulas, matcher)
    summary = summarize(args.exp_name, args.dataset, items, train_rows, train_formulas, train_elements, quality_summary)

    per_structure_path = args.out_dir / "per_structure.csv"
    with per_structure_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "name", "file", "formula", "readable", "comp_valid", "struct_valid", "valid",
            "num_sites", "num_elements", "volume", "density", "min_distance",
            "unique_cluster_id", "is_unique_representative", "novel_formula", "novel_structure",
            "reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow({k: item.get(k) for k in fieldnames})

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(summary, args.out_dir / "report.md")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
