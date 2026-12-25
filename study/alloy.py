"""Sensitivity of the baseline scores to the all-metal shortcut. No physics labels."""

from collections import Counter
from pathlib import Path
import pandas as pd
from pymatgen.core import Structure
import math, sys, json, signal

sys.path.insert(0, str(Path("scripts").resolve()))
from chemistry_validity import smact_validity
from analyze import SEEDS
import evaluate_physical_proxy as phy
from score import args


def alarm_handler(*args):
    raise TimeoutError("SMACT incomplete")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    signal.signal(signal.SIGALRM, alarm_handler)
    out = []
    for seed in SEEDS:
        for r in json.loads((root / f"{seed}.json").read_text()):
            s = Structure.from_file(root / str(seed) / r["file"])
            counts = Counter(x.specie.Z for x in s)
            g = math.gcd(*counts.values())
            z = sorted(counts)
            c = [counts[k] // g for k in z]
            signal.alarm(10)
            try:
                assert bool(smact_validity(z, c)) == r["comp"]
                without = bool(smact_validity(z, c, include_alloys=False))
            finally:
                signal.alarm(0)
            ox, reason = phy.oxidation_guess(s, 10)
            if reason not in ("", "oxidation_guess_empty") or bool(ox) != r["oxi"]:
                raise ValueError((reason, r["file"]))
            geom = (
                r["distance_pass"]
                and args.density_min <= float(s.density) <= args.density_max
                and args.volume_per_atom_min
                <= s.volume / len(s)
                <= args.volume_per_atom_max
                and not phy.lattice_is_abnormal(s)[0]
                and not r["collision"]
            )
            assert bool(geom and ox) == r["hard"]
            out.append(
                dict(
                    geometry_only=bool(geom),
                    oxidation_result=reason or "found",
                    seed=seed,
                    file=r["file"],
                    sha256=r["sha256"],
                    n_elements=len(z),
                    all_metals=r["all_metals"],
                    default_comp=r["comp"],
                    no_alloy_shortcut=without,
                )
            )
    pd.DataFrame(out).to_csv(Path(sys.argv[2]) / "alloy.csv", index=False)
