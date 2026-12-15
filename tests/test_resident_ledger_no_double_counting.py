"""Regression tests for TEP-9 Issue #43: no overlapping chi-square Fisher double-counting."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_step113_deduplicated_primary_and_calibrated_mc():
    res = json.loads((PROJECT_ROOT / "results" / "step_b77_resident_ledger.json").read_text())
    comb = res["combined"]

    # Naive independent chi-square Fisher must NOT be present as a headline p-value
    assert "fisher_p" not in comb
    assert "fisher_p_vs_uniform" not in comb

    # Primary inferential statistic must be the deduplicated boundary-resident union (n=47, 27 in-cap)
    assert comb["primary_inferential_statistic"] == "union_boundary_resident"
    assert comb["primary_n"] == 47
    assert comb["primary_n_in"] == 27
    assert abs(comb["primary_p_vs_baseline"] - 0.019943) < 1e-4
    assert abs(comb["primary_p_poisson_binomial"] - 0.007103) < 1e-4

    # Object-preserving correlated MC calibration must be present and significant
    mc = comb["overlap_calibrated_joint"]
    assert mc["n_mc"] >= 50000
    assert 0.0 < mc["p_calibrated_mc"] < 0.01

    # Disjoint breakdown must explicitly record the 14 shared DES/SBDB objects
    bd = comb["disjoint_breakdown"]
    assert bd["sbdb_des_shared"]["n"] == 14
    assert bd["sbdb_des_shared"]["median_abs_dvarpi_deg"] < 0.5
    assert bd["sbdb_minus_des"]["n"] == 30
    assert bd["des_minus_sbdb"]["n"] == 2
