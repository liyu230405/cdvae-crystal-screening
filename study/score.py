"""Score one seed using the repository's quality and physical evaluators."""

import hashlib, json, random, sys
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

sys.path.insert(0, str(Path("scripts").resolve()))
import evaluate_cif_quality as q
import evaluate_physical_proxy as p
from pymatgen.core import Structure
import smact
import numpy as np

args = SimpleNamespace(
    min_distance=1.0,
    density_min=0.05,
    density_max=25.0,
    volume_per_atom_min=2.0,
    volume_per_atom_max=120.0,
    radius_collision_ratio=0.6,
    smact_timeout_s=5,
    oxidation_timeout_s=5,
)


def score(split, root, seed):
    src = pd.read_csv(split, nrows=3000)
    indices = random.Random(seed).sample(range(3000), 64)
    paths = sorted((root / str(seed)).glob("*.cif"))
    if len(paths) != 64:
        raise ValueError(len(paths))
    result = []
    for path, idx in zip(paths, indices):
        a = Structure.from_str(src.cif[idx], fmt="cif")
        s = Structure.from_file(path)
        if not np.allclose(
            a.lattice.matrix, s.lattice.matrix, atol=1e-6
        ) or not np.allclose(a.distance_matrix, s.distance_matrix, atol=1e-5):
            # CIF reader may reorder sites by species
            if not np.allclose(
                a.lattice.matrix, s.lattice.matrix, atol=1e-6
            ) or not np.allclose(
                np.sort(a.distance_matrix.ravel()),
                np.sort(s.distance_matrix.ravel()),
                atol=1e-5,
            ):
                raise ValueError((idx, path))
        qual = q.evaluate_one(path, 0.5)
        phys = p.evaluate_one(path, args)
        if phys["reason"] != "ok" or qual["reason"] not in (
            "ok",
            "composition_invalid",
            "structure_invalid",
        ):
            raise ValueError((path, qual["reason"], phys["reason"]))
        if (
            phys["composition_validity_reason"]
            and "timeout" in phys["composition_validity_reason"]
        ):
            raise ValueError(phys)
        assert qual["formula"] == phys["formula"]
        result.append(
            dict(
                seed=seed,
                file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_row_1based=idx + 1,
                mp_id=src.material_id[idx],
                formula=qual["formula"],
                source_formula=a.composition.reduced_formula,
                all_metals=all(
                    el.symbol in smact.metals for el in s.composition.elements
                ),
                comp=qual["comp_valid"],
                struct=qual["struct_valid"],
                valid=qual["valid"],
                minimum=qual["min_distance"],
                distance_pass=phys["min_distance_pass"],
                collision=phys["radius_collision"],
                unknown_radius=phys["unknown_radius_elements"],
                oxi=phys["charge_neutral_candidate"],
                hard=phys["hard_filter_pass"],
            )
        )
    (root / f"{seed}.json").write_text(json.dumps(result, allow_nan=False))
    print(
        seed,
        len(result),
        sum(x["valid"] for x in result),
        sum(x["hard"] for x in result),
    )


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
