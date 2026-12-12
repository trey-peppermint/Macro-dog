# SPDX-License-Identifier: Apache-2.0

"""Quasi-static torque gates. CPU only. RS02 stays if these pass."""

from macrodog_sim.torque_audit import JAW_PAYLOAD_KG, audit, failures


def test_leg_margins_keep_the_rs02() -> None:
    for payload in (0.0, JAW_PAYLOAD_KG):
        rows = audit(payload_kg=payload)
        assert failures(rows) == []
        knees = [row for row in rows["single_foot"] if row.name.endswith("knee")]
        assert knees
        assert max(row.peak_fraction for row in knees) < 1.0
        assert all(row.thermal_margin > 0.4 for row in rows["trot"])
