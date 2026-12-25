"""Build a checked formula index. Never replace a parse error with an unseen formula."""

from pathlib import Path
import hashlib, json, sys
import pandas as pd
from pymatgen.core import Structure


def index(path):
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != "133bab58dba02d316f9f91174839f17802dce648be4e8659d1a42b32b97fa01d":
        raise ValueError("Wrong MP-20 split")
    table = pd.read_csv(path)
    assert len(table) == 27136
    groups = {}
    for i, cif in enumerate(table.cif):
        s = Structure.from_str(cif, fmt="cif")
        groups.setdefault(s.composition.reduced_formula, []).append(i)
    return {"sha256": sha, "groups": groups}


if __name__ == "__main__":
    result = index(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result))
    print(len(result["groups"]), "reduced formulas")
