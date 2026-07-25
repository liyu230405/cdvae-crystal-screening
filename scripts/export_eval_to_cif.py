import argparse
from pathlib import Path
from typing import Optional

import torch
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.io.cif import CifWriter


def export_eval(eval_pt: Path, out_dir: Path, max_structures: Optional[int]) -> None:
    data = torch.load(eval_pt, map_location="cpu")

    frac_coords = data["frac_coords"][0]
    atom_types = data["atom_types"][0]
    lengths = data["lengths"][0]
    angles = data["angles"][0]
    num_atoms = data["num_atoms"][0]

    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0

    for idx, num_atom_tensor in enumerate(num_atoms):
        if max_structures is not None and idx >= max_structures:
            break

        num_atom = int(num_atom_tensor.item())
        stop = start + num_atom

        structure = Structure(
            lattice=Lattice.from_parameters(
                *(lengths[idx].tolist() + angles[idx].tolist())
            ),
            species=atom_types[start:stop].tolist(),
            coords=frac_coords[start:stop].tolist(),
            coords_are_cartesian=False,
        )

        CifWriter(structure).write_file(out_dir / f"generated_{idx:04d}.cif")
        start = stop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_pt", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--max_structures", type=int, default=None)
    args = parser.parse_args()

    export_eval(args.eval_pt, args.out_dir, args.max_structures)


if __name__ == "__main__":
    main()
