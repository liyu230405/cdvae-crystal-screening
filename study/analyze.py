"""MP-20 reference ablation and false novelty controls. Run at project root."""

import hashlib, json, random, sys
from pathlib import Path
from functools import lru_cache
import pandas as pd
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

sys.path.insert(0, str(Path("scripts").resolve()))
import crystalgen_benchmark as b
from evaluate_cif_quality import min_pair_distance, structure_validity

SEEDS = [20260528, 20260529, 20260530, 20260531, 20260601]
LIMITS = [64, 1000, 2000, 3000, 5000, 10000, 20000, 27136]
TOLS = [0.2, 0.35, 0.5]


class Checked:
    def __init__(self, tol):
        self.m = StructureMatcher(
            ltol=0.3,
            stol=tol,
            angle_tol=10,
            scale=True,
            primitive_cell=True,
            attempt_supercell=False,
        )
        self.errors = []

    def fit(self, x, y):
        try:
            return self.m.fit(x, y)
        except Exception as e:
            self.errors.append(repr(e))
            raise

    def check(self):
        if self.errors:
            raise RuntimeError(self.errors)


def score_order(rows, matcher, strict_first):
    # For the controlled test only, all rows already passed validity and novelty.
    xs = [dict(r) for r in rows]
    if strict_first:
        xs = sorted((x for x in xs if x["minimum"] >= 1), key=lambda x: x["key"])
    b.assign_unique_clusters(xs, matcher)
    matcher.check()
    return sum(x["is_unique_representative"] and x["minimum"] >= 1 for x in xs)


def main(split, root, out):
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((root / "index.json").read_text())
    assert idx["sha256"] == hashlib.sha256(split.read_bytes()).hexdigest()
    groups = idx["groups"]
    df = pd.read_csv(split)
    n = len(df)
    assert sorted(i for g in groups.values() for i in g) == list(range(n))

    @lru_cache(maxsize=2048)
    def ref(i):
        return Structure.from_str(df.cif[i], fmt="cif")

    controls = random.Random(731904).sample(range(n), 320)
    # No validity conditioning for a known-copy retrieval test.
    replay = []
    for i in controls:
        x = ref(i).copy()
        f = x.composition.reduced_formula
        matches = {}
        for t in TOLS:
            m = Checked(t)
            hits = [j for j in groups[f] if m.fit(x, ref(j))]
            if i not in hits:
                raise RuntimeError(("self mismatch", i, t))
            matches[t] = hits
        replay.append(
            dict(
                row=i + 1,
                material_id=df.material_id[i],
                formula=f,
                **{
                    "matched_1based_" + str(t): " ".join(str(j + 1) for j in matches[t])
                    for t in TOLS
                },
            )
        )
    pd.DataFrame(replay).to_csv(out / "known_copies.csv", index=False)
    ablation = []
    for rep in range(-1, 50):
        order = list(range(n))
        if rep != -1:
            random.Random(48000 + rep).shuffle(order)
        rank = {i + 1: r + 1 for r, i in enumerate(order)}
        for t in TOLS:
            first = [
                min(rank[int(k)] for k in r["matched_1based_" + str(t)].split())
                for r in replay
            ]
            for m in LIMITS:
                ablation.append(
                    dict(
                        design="prefix" if rep == -1 else "random",
                        rep=rep,
                        stol=t,
                        rows=m,
                        false_novel=sum(r > m for r in first),
                        copies=len(first),
                    )
                )
    pd.DataFrame(ablation).to_csv(out / "reference_sweep.csv", index=False)
    print("copy control complete", flush=True)
    all_rows = []
    summary = []
    stress = []
    for seed in SEEDS:
        items = json.loads((root / f"{seed}.json").read_text())
        for r in items:
            p = root / str(seed) / r["file"]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"]
            r["structure"] = Structure.from_file(p)
            assert r["structure"].composition.reduced_formula == r["formula"]
        for t in TOLS:
            m = Checked(t)
            b.assign_unique_clusters(items, m)
            m.check()
            # Verify no sample changes representative status upon input reversal.
            rev = [dict(r) for r in reversed(items)]
            b.assign_unique_clusters(rev, m)
            m.check()
            for r, v in zip(items, reversed(rev)):
                assert r["is_unique_representative"] == v["is_unique_representative"]
            for r in items:
                if not r["valid"]:
                    continue
                refs = groups.get(r["formula"], [])
                hits = [j for j in refs if m.fit(r["structure"], ref(j))]
                r[f"hit_{t}"] = min(hits) + 1 if hits else None
                r["first_formula_row"] = min(refs) + 1 if refs else None
            for k in LIMITS:

                def unseen(r, field):
                    return r[field] is None or r[field] > k

                for r in items:
                    r["novel_structure"] = r["valid"] and unseen(r, f"hit_{t}")
                    r["novel_formula"] = r["valid"] and unseen(r, "first_formula_row")
                    r["strict_vun"] = (
                        r["novel_structure"]
                        and r["is_unique_representative"]
                        and r["distance_pass"]
                    )
                    r["joint"] = r["strict_vun"] and r["hard"]
                summary.append(
                    dict(
                        seed=seed,
                        stol=t,
                        rows=k,
                        files=len(items),
                        **{
                            f: sum(bool(r[f]) for r in items)
                            for f in [
                                "valid",
                                "novel_formula",
                                "novel_structure",
                                "is_unique_representative",
                                "strict_vun",
                                "hard",
                                "joint",
                            ]
                        },
                    )
                )
        for r in items:
            all_rows.append({k: v for k, v in r.items() if k != "structure"})
        # Synthetic boundary pairs. Select first eight valid unseen compositions per batch.
        selected = [
            r
            for r in items
            if r["valid"] and r["first_formula_row"] is None and r["minimum"]
        ][:8]
        assert len(selected) == 8
        for r in selected:
            variants = []
            for d in [0.95, 1.05]:
                s = r["structure"].copy()
                s.scale_lattice(s.volume * (d / r["minimum"]) ** 3)
                distance = min_pair_distance(s)
                assert abs(distance - d) < 1e-5 and structure_validity(s, cutoff=0.5)
                variants.append(
                    dict(structure=s, minimum=distance, valid=True, key=str(d))
                )
            m = Checked(0.5)
            stress.append(
                dict(
                    seed=seed,
                    file=r["file"],
                    formula=r["formula"],
                    legacy_low_first=score_order(variants, m, False),
                    legacy_high_first=score_order(variants[::-1], m, False),
                    strict_first_low=score_order(variants, m, True),
                    strict_first_high=score_order(variants[::-1], m, True),
                )
            )
        print(seed, summary[-1], flush=True)
    pd.DataFrame(stress).to_csv(out / "order_stress.csv", index=False)
    records = pd.DataFrame(all_rows)
    for k in ["first_formula_row", "hit_0.2", "hit_0.35", "hit_0.5"]:
        records[k] = records[k].astype("Int64")
    records.to_csv(out / "baseline_rows.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "baseline_sweep.csv", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
