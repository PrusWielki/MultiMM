"""Regression tests for defects that were documented and then fixed."""
import inspect
import re

from multimm import model
from multimm.nucleosome_interpolation import NucleosomeInterpolation


def test_nucleosome_call_matches_signature():
    src = inspect.getsource(model.MultiMM.nuc_interpolation)
    n_passed = len(re.search(r"NucleosomeInterpolation\((.*?)\n\s*\)", src, re.S).group(1).split(","))
    n_params = len(inspect.signature(NucleosomeInterpolation.__init__).parameters) - 1  # self
    assert n_passed <= n_params + 1  # trailing comma gives one empty item
    assert "MAX_NUCS_PER_BEAD" not in src.split("NucleosomeInterpolation(")[1].split(")")[0]


def test_yukawa_compartment_uses_both_beads():
    src = inspect.getsource(model.MultiMM.add_compartment_blocks)
    yukawa = src.split('mode == "yukawa"')[1].split('mode == "theta"')[0]
    assert "delta(s2-1)" in yukawa
