"""Checked evaluator with separate legacy and strict-first counts. Run from repository root."""

import argparse, csv, hashlib, json, platform, sys, tempfile
from importlib.metadata import version
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crystalgen_benchmark as b
import evaluate_cif_quality as q

SPLITS = {
    "mp_20": (
        27136,
        "133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d",
    ),
    "carbon": (
        6091,
        "de142c40617954a8b56c66a98bffb1a541abba69c79020067083c74dc445fa5f",
    ),
    "perov": (
        11356,
        "99cc012c21f5670a3d70d53781e1c4f20a9748a2f54945012db7bec5b563af4c",
    ),
}


def strict_first(items, matcher, hashes):
    """Select eligible rows before clustering. Ties between byte-identical CIFs do not change counts."""
    keep = [
        dict(x)
        for x in items
        if x["valid"]
        and x["novel_structure"]
        and x["min_distance"] is not None
        and x["min_distance"] >= 1.0
    ]
    keep.sort(key=lambda x: (hashes[x["name"]], x["name"]))
    b.assign_unique_clusters(keep, matcher)
    matcher.check()
    reps = {x["name"] for x in keep if x["is_unique_representative"]}
    for x in items:
        x["strict_first_rep"] = x["name"] in reps
    return len(reps)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


class Guard:
    """The legacy functions swallow fit exceptions. Refuse publication after any such event."""

    def __init__(self, matcher):
        self.matcher, self.errors = matcher, []

    def fit(self, a, c):
        try:
            return self.matcher.fit(a, c)
        except Exception as exc:
            self.errors.append(repr(exc))
            raise

    def check(self):
        require(not self.errors, f"matcher errors: {self.errors[:3]}")


def validate_reference(path, scope, expected, expected_rows, limit):
    require(limit >= 0, "negative limit")
    if scope == "full":
        require(
            limit == 0 and expected and expected_rows and expected_rows > 0,
            "full requires pre-registered hash, row count and limit 0",
        )
        require(digest(path) == expected.lower(), "reference SHA-256 mismatch")
    frame = pd.read_csv(path)
    require("cif" in frame and len(frame) > 0, "empty or missing reference")
    if scope == "full":
        require(len(frame) == expected_rows, "reference length mismatch")
    ref = b.read_train_structures(path, limit)
    require(
        len(ref[0]) == (min(len(frame), limit) if limit else len(frame)),
        "reference parse loss",
    )
    return ref, len(frame)


def run(a):
    require(not a.out.exists(), "use a fresh output path")
    require(version("smact") == "2.8", "this audit wrapper requires SMACT 2.8")
    require(q.smact_validity((11, 17), (1, 1)), "NaCl preflight failed")
    files = sorted(a.cifs.glob("*.cif"))
    require(files, "no generated CIFs")
    hashes = {p.name: digest(p) for p in files}
    before = digest(a.train_csv)
    require(a.dataset in SPLITS, "unknown dataset")
    count, expected = SPLITS[a.dataset]
    if a.scope == "subset":
        require(
            before == expected and 0 < a.limit < count,
            "subset requires a prefix of the pinned split",
        )
    if a.scope == "demo":
        require(
            a.dataset == "perov"
            and a.limit == 0
            and before
            == "a27faa2dc38b419381d8bcbf00a200f5eb9511a3a758ae4bf7d39935071bbd30",
            "demo requires bundled perov tiny",
        )
    (rows, by_formula, formulas, elements), n = validate_reference(
        a.train_csv, a.scope, expected, count, a.limit
    )
    quality = {p.name: q.evaluate_one(p, 0.5) for p in files}
    bad = {
        k: v["reason"]
        for k, v in quality.items()
        if v["reason"].startswith("eval_error")
        or "timeout" in v["reason"]
        or "too_many" in v["reason"]
    }
    require(not bad, f"chemistry incomplete: {bad}")
    items = b.read_generated(a.cifs, quality)
    require([x["name"] for x in items] == list(quality), "input list changed")
    for x in items:
        require(
            x["readable"] == quality[x["name"]]["readable"]
            and (not x["valid"] or x["readable"]),
            "readability changed",
        )
    settings = dict(
        ltol=0.3,
        stol=0.5,
        angle_tol=10,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
    )
    matcher = Guard(b.StructureMatcher(**settings))
    b.assign_unique_clusters(items, matcher)
    matcher.check()
    b.assign_novelty(items, by_formula, formulas, matcher)
    matcher.check()
    summary = b.summarize(
        a.run_id,
        a.dataset,
        items,
        rows,
        formulas,
        elements,
        q.summarize(list(quality.values())),
    )
    eligible = strict_first(items, matcher, hashes)
    seen = [x for x in items if x["valid"] and not x["novel_formula"]]
    hits = sum(x["novel_structure"] for x in seen)
    summary.update(
        strict_first_count=eligible,
        strict_first_rate=eligible / len(items),
        seen_formula_rows=len(seen),
        seen_formula_novel_structure_count=hits,
        seen_formula_novel_structure_rate=hits / len(seen) if seen else None,
    )
    if not summary["valid"]:
        for k in list(summary):
            if k.endswith("_among_valid") or k == "formula_entropy":
                summary[k] = None
    require(
        before == digest(a.train_csv)
        and hashes == {p.name: digest(p) for p in sorted(a.cifs.glob("*.cif"))},
        "inputs changed",
    )
    summary["audit"] = {
        "scope": a.scope,
        "metric": "legacy+strict-first-sha256/v2",
        "train_sha256": before,
        "train_rows": n,
        "limit": a.limit,
        "parsed": len(rows),
        "parse_failures": 0,
        "matcher_errors": 0,
        "matcher": settings,
        "cutoff_angstrom": 0.5,
        "strict_angstrom": 1.0,
        "file_sha256": hashes,
        "reference_selection": "head" if a.limit else "all_supplied_rows",
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in ("numpy", "scipy", "pandas", "smact", "pymatgen", "pymatgen-core")
        },
        "code_sha256": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(b.__file__),
                Path(q.__file__),
                Path(q.__file__).with_name("chemistry_validity.py"),
            ]
        },
        "reasons": q.summarize(list(quality.values()))["reasons"],
    }
    encoded = json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        with (stage / "per_structure.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[k for k in items[0] if k not in ("structure", "elements")]
                + ["sha256"],
                extrasaction="ignore",
            )
            w.writeheader()
            for x in items:
                w.writerow(dict(x, sha256=hashes[x["name"]]))
        (stage / "summary.json").write_text(encoded + "\n", encoding="utf-8")
        stage.rename(a.out)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "cifs", "train-csv"):
        p.add_argument("--" + arg, required=True, type=Path)
    for arg in ("run-id", "dataset"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--scope", choices=["demo", "subset", "full"], required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    s = run(a)
    print(
        a.scope,
        a.run_id,
        "valid",
        s["valid"],
        "strict_vun",
        s["strict_vun_count"],
        "files",
        s["total"],
    )
