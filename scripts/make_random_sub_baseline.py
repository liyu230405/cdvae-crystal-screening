from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from pymatgen.core import Element, Structure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(args.out_dir.glob("*.cif"))
    if existing and not args.overwrite:
        raise SystemExit(
            f"{args.out_dir} already contains CIF files; pass --overwrite to replace them"
        )
    if args.overwrite:
        for path in existing:
            path.unlink()

    df = pd.read_csv(args.train_csv)
    element_pool: set[str] = set()
    structures: list[Structure] = []
    for _, row in df.head(args.train_limit).iterrows():
        try:
            structure = Structure.from_str(row["cif"], fmt="cif")
        except Exception:
            continue
        structures.append(structure)
        for element in structure.composition.elements:
            symbol = str(element)
            if Element(symbol).is_metal or symbol in {
                "O", "N", "S", "F", "Cl", "Br", "I", "P", "C"
            }:
                element_pool.add(symbol)

    if len(structures) < args.count:
        raise SystemExit(
            f"only {len(structures)} readable structures for count={args.count}"
        )

    pool = sorted(element_pool)
    for idx, structure in enumerate(random.sample(structures, args.count)):
        species = sorted({str(site.specie.symbol) for site in structure})
        mapping = {symbol: random.choice(pool) for symbol in species}
        mutated = Structure(
            structure.lattice,
            [mapping[str(site.specie.symbol)] for site in structure],
            structure.frac_coords,
            coords_are_cartesian=False,
        )
        mutated.to(
            fmt="cif",
            filename=str(args.out_dir / f"random_sub_{idx:04d}.cif"),
        )

    print(f"wrote {args.count} CIFs to {args.out_dir}")
    print(f"element pool size={len(pool)}")


if __name__ == "__main__":
    main()
