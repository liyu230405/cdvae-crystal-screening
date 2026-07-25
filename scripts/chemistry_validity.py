"""Lightweight chemistry validity helpers used by the public benchmark."""

from __future__ import annotations

import itertools

import numpy as np
import smact
from pymatgen.core import Element
from smact.screening import pauling_test


def smact_validity(
    atomic_numbers,
    counts,
    use_pauling_test: bool = True,
    include_alloys: bool = True,
) -> bool:
    elem_symbols = tuple(Element.from_Z(int(z)).symbol for z in atomic_numbers)
    if len(set(elem_symbols)) == 1:
        return True
    if include_alloys and all(symbol in smact.metals for symbol in elem_symbols):
        return True

    space = smact.element_dictionary(elem_symbols)
    smact_elements = [item[1] for item in space.items()]
    electronegativities = [element.pauling_eneg for element in smact_elements]
    oxidation_state_sets = [element.oxidation_states for element in smact_elements]
    threshold = int(np.max(counts))
    stoichiometries = [(int(count),) for count in counts]

    for oxidation_states in itertools.product(*oxidation_state_sets):
        neutral, ratios = smact.neutral_ratios(
            oxidation_states,
            stoichs=stoichiometries,
            threshold=threshold,
        )
        if not neutral:
            continue
        if use_pauling_test:
            try:
                electronegativity_ok = pauling_test(
                    oxidation_states, electronegativities
                )
            except TypeError:
                electronegativity_ok = True
        else:
            electronegativity_ok = True
        if electronegativity_ok and ratios:
            return True
    return False


def structure_validity(structure, cutoff: float = 0.5) -> bool:
    distances = structure.distance_matrix
    distances = distances + np.eye(len(structure)) * (cutoff + 10.0)
    return bool(distances.min() >= cutoff and structure.volume >= 0.1)

