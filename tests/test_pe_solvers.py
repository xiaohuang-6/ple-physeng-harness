# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
# Licensed under the Apache License, Version 2.0

"""Closed-form analytical ground-truth & boundary-cliff unit tests for pe_solvers.py."""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pe_solvers


def test_fea_cantilever_exact_closed_form() -> None:
  """Verifies tip deflection PL^3/(3EI), end moment PL, and reaction P."""
  L = 10.0
  E = 2.0e11
  I = 8.0e-5
  A = 0.01
  P = 12_000.0
  res = pe_solvers.solve_structural_fea({
      "mode": "frame2d",
      "nodes": [
          {"id": "N0", "x": 0.0, "y": 0.0, "fix": [True, True, True]},
          {"id": "N1", "x": L, "y": 0.0, "load": [0.0, -P, 0.0]},
      ],
      "elements": [
          {"id": "B1", "n1": "N0", "n2": "N1", "E": E, "A": A, "I": I, "Mc": 150_000.0, "Vc": 20_000.0}
      ],
  })
  assert res["passed"] is True and res["G"] == 1
  expected_defl = -P * (L ** 3) / (3.0 * E * I)
  assert res["displacements"]["N1"][1] == pytest.approx(expected_defl, rel=1e-6)
  assert res["elements"][0]["max_moment"] == pytest.approx(P * L, rel=1e-6)
  assert res["reactions"]["N0"][1] == pytest.approx(P, rel=1e-6)
  assert res["equilibrium_residual"] < 1e-9

  # Violate moment capacity -> G=0
  bad = pe_solvers.solve_structural_fea({
      "mode": "frame2d",
      "nodes": [
          {"id": "N0", "x": 0.0, "y": 0.0, "fix": [True, True, True]},
          {"id": "N1", "x": L, "y": 0.0, "load": [0.0, -P, 0.0]},
      ],
      "elements": [
          {"id": "B1", "n1": "N0", "n2": "N1", "E": E, "A": A, "I": I, "Mc": 100_000.0}
      ],
  })
  assert bad["passed"] is False and bad["G"] == 0


def test_fea_simply_supported_udl_and_euler_buckling() -> None:
  """Verifies 5wL^4/(384EI), wL^2/8 peak moment, and Euler buckling catch."""
  L = 8.0
  E = 2.0e11
  I = 5.0e-5
  A = 0.008
  w = -5000.0  # N/m downward
  res = pe_solvers.solve_structural_fea({
      "mode": "frame2d",
      "nodes": [
          {"id": "L", "x": 0.0, "y": 0.0, "fix": [True, True, False]},
          {"id": "R", "x": L, "y": 0.0, "fix": [False, True, False]},
      ],
      "elements": [
          {
              "id": "Span1", "n1": "L", "n2": "R", "E": E, "A": A, "I": I,
              "w_transverse": w, "Mc": 50_000.0, "deflection_limit_ratio": 240.0,
          }
      ],
  })
  assert res["passed"] is True and res["G"] == 1
  expected_m = abs(w) * L * L / 8.0
  expected_defl = 5.0 * abs(w) * (L ** 4) / (384.0 * E * I)
  assert res["elements"][0]["max_moment"] == pytest.approx(expected_m, rel=1e-5)
  assert res["elements"][0]["midspan_deflection"] == pytest.approx(expected_defl, rel=1e-5)

  # Euler buckling check on slender truss strut
  L_c = 5.0
  I_c = 2.0e-6
  p_cr = (math.pi ** 2) * E * I_c / (L_c ** 2)
  res_buck = pe_solvers.solve_structural_fea({
      "mode": "truss2d",
      "nodes": [
          {"id": "A", "x": 0.0, "y": 0.0, "fix": [True, True]},
          {"id": "B", "x": L_c, "y": 0.0, "fix": [False, True], "load": [-0.9 * p_cr, 0.0]},
      ],
      "elements": [
          {"id": "Strut", "n1": "A", "n2": "B", "E": E, "A": 0.004, "I": I_c, "K": 1.0, "buckling_fs_req": 1.67}
      ],
  })
  assert res_buck["passed"] is False and res_buck["G"] == 0
  assert res_buck["elements"][0]["buckling_fs"] == pytest.approx(1.0 / 0.9, rel=1e-4)


def test_circuit_mna_ac_and_short_circuit() -> None:
  """Verifies AC phasor impedance divider, KCL residual, and Thevenin bolted SCC."""
  res = pe_solvers.solve_circuit_mna({
      "freq_hz": 60.0,
      "components": [
          {"id": "Vs", "type": "V", "n1": "src", "n2": "0", "value": 480.0, "phase_deg": 0.0},
          {"id": "Z_line", "type": "Z", "n1": "src", "n2": "load", "r": 0.04, "x": 0.03, "i_rated_a": 250.0},
          {"id": "Z_load", "type": "Z", "n1": "load", "n2": "0", "r": 2.4, "x": 0.8},
      ],
      "bus_checks": [
          {"bus": "load", "v_nom": 480.0, "max_vd_pct": 3.0, "aic_rating_ka": 25.0}
      ],
  })
  assert res["passed"] is True and res["G"] == 1
  assert res["kcl_residual"] < 1e-10
  # Analytical divider: Z_line=0.04+0.03j, Z_load=2.4+0.8j -> |I| = 480 / |2.44+0.83j|
  i_exact = 480.0 / abs(complex(2.44, 0.83))
  assert res["branches"][0]["i_mag_a"] == pytest.approx(i_exact, rel=1e-5)
  # Thevenin bolted SCC at load bus: V_th / Z_th = V_src / Z_line = 480 / 0.05 = 9.6 kA
  assert res["bus_checks"][0]["bolted_scc_ka"] == pytest.approx(9.6, rel=1e-3)

  # Undersized AIC rating (5 kA < 9.6 kA) -> G=0
  bad = pe_solvers.solve_circuit_mna({
      "freq_hz": 60.0,
      "components": [
          {"id": "Vs", "type": "V", "n1": "src", "n2": "0", "value": 480.0},
          {"id": "Z_line", "type": "Z", "n1": "src", "n2": "load", "r": 0.04, "x": 0.03},
          {"id": "Z_load", "type": "Z", "n1": "load", "n2": "0", "r": 2.4, "x": 0.8},
      ],
      "bus_checks": [{"bus": "load", "v_nom": 480.0, "max_vd_pct": 3.0, "aic_rating_ka": 5.0}],
  })
  assert bad["passed"] is False and bad["G"] == 0


def test_fluid_pipe_network_and_heat_exchanger() -> None:
  """Verifies looped Colebrook pipe network mass conservation & 1st/2nd Law HX."""
  f_lam = pe_solvers.colebrook_friction(1000.0, 1e-4)
  assert f_lam == pytest.approx(0.064, rel=1e-9)
  f_turb = pe_solvers.colebrook_friction(1e5, 1e-3)
  assert 0.021 < f_turb < 0.023  # Moody chart value ~0.02217

  res = pe_solvers.solve_fluid_thermal({
      "pipe_network": {
          "nodes": [
              {"id": "R1", "fixed_head_m": 40.0, "elevation_m": 0.0},
              {"id": "J1", "demand_m3s": 0.02, "elevation_m": 2.0, "min_pressure_kpa": 150.0},
              {"id": "J2", "demand_m3s": 0.015, "elevation_m": 3.0, "min_pressure_kpa": 150.0},
          ],
          "pipes": [
              {"id": "P1", "n1": "R1", "n2": "J1", "length_m": 200.0, "diameter_m": 0.20, "max_velocity_ms": 3.0},
              {"id": "P2", "n1": "R1", "n2": "J2", "length_m": 250.0, "diameter_m": 0.20, "max_velocity_ms": 3.0},
              {"id": "P3", "n1": "J1", "n2": "J2", "length_m": 150.0, "diameter_m": 0.15, "max_velocity_ms": 3.0},
          ],
      },
      "heat_exchangers": [{
          "id": "HX-1", "config": "counterflow",
          "m_hot_kgs": 2.0, "cp_hot_jk": 4184.0, "t_hot_in_c": 80.0, "t_hot_out_c": 50.0,
          "m_cold_kgs": 3.0, "cp_cold_jk": 4184.0, "t_cold_in_c": 20.0, "t_cold_out_c": 40.0,
          "ua_w_k": 8000.0,
      }],
      "compressible": [{
          "id": "Duct1", "T_static_k": 300.0, "P_static_pa": 101325.0, "velocity_ms": 173.6,
          "max_mach": 0.8,
      }],
  })
  assert res["passed"] is True and res["G"] == 1
  assert res["metrics"]["pipe_network"]["mass_residual_m3s"] < 1e-10

  # Parallel-flow temperature cross violation -> G=0
  bad_hx = pe_solvers.solve_fluid_thermal({
      "heat_exchangers": [{
          "id": "HX-BAD", "config": "parallel",
          "m_hot_kgs": 2.0, "cp_hot_jk": 4184.0, "t_hot_in_c": 80.0, "t_hot_out_c": 35.0,
          "m_cold_kgs": 2.0, "cp_cold_jk": 4184.0, "t_cold_in_c": 20.0, "t_cold_out_c": 65.0,
      }]
  })
  assert bad_hx["passed"] is False and bad_hx["G"] == 0


def test_geotech_hydro_and_cad_obb_gdt() -> None:
  """Verifies Vesic bearing, retaining wall, Bishop slope, Manning depth, 3D OBB & GD&T."""
  geo_ok = pe_solvers.solve_geotech_hydro({
      "bearing_footings": [
          {"id": "Pad1", "B": 3.0, "L": 3.0, "D_f": 1.2, "c": 10.0, "phi_deg": 32.0, "gamma": 19.0, "q_applied": 200.0, "fs_required": 3.0}
      ],
      "retaining_walls": [
          {"id": "RW1", "H": 4.0, "B": 3.0, "gamma_backfill": 18.0, "phi_deg": 30.0, "mu_base": 0.55, "W_wall": 240.0, "x_cg_from_toe": 1.7, "q_allow": 200.0}
      ],
      "bishop_slopes": [{
          "id": "Embank1", "fs_required": 1.5,
          "slices": [
              {"b": 3.0, "W": 120.0, "alpha_deg": 5.0, "c_eff": 18.0, "phi_deg": 28.0, "u": 5.0},
              {"b": 3.0, "W": 210.0, "alpha_deg": 18.0, "c_eff": 18.0, "phi_deg": 28.0, "u": 12.0},
              {"b": 3.0, "W": 150.0, "alpha_deg": 32.0, "c_eff": 18.0, "phi_deg": 28.0, "u": 8.0},
          ],
      }],
      "open_channels": [
          {"id": "Ch1", "Q_design": 25.0, "b": 5.0, "z": 1.5, "S": 0.002, "n": 0.025, "bank_depth": 2.8, "min_freeboard": 0.5, "units": "si"}
      ],
  })
  assert geo_ok["passed"] is True and geo_ok["G"] == 1

  # 3D Rotated OBB SAT clash vs clear + GD&T stackup
  cad_ok = pe_solvers.verify_cad_tolerances({
      "default_clearance": 0.10,
      "obb_elements": [
          {"id": "Tray", "center": [0.0, 0.0, 3.0], "half_extents": [2.0, 0.3, 0.15], "euler_deg": [0.0, 0.0, 45.0]},
          {"id": "Duct", "center": [0.0, 0.0, 3.6], "half_extents": [2.0, 0.4, 0.25], "euler_deg": [0.0, 0.0, -30.0]},
      ],
      "tolerance_stackups": [{
          "id": "Gap1",
          "components": [
              {"name": "Housing", "nominal": 50.0, "tol": 0.05, "sign": 1.0, "cpk_input": 1.5},
              {"name": "Shaft", "nominal": 49.6, "tol": 0.05, "sign": -1.0, "cpk_input": 1.5},
          ],
          "lsl": 0.25, "usl": 0.55, "require_worst_case": True, "min_cpk": 1.33,
      }],
      "true_positions": [
          {"id": "BoltHole1", "dx": 0.08, "dy": 0.06, "base_tol": 0.18, "actual_size": 10.05, "mmc_size": 10.00, "feature_type": "hole"}
      ],
  })
  assert cad_ok["passed"] is True and cad_ok["G"] == 1

  # Rotated OBB penetrating -> G=0
  cad_hit = pe_solvers.verify_cad_tolerances({
      "default_clearance": 0.10,
      "obb_elements": [
          {"id": "Tray", "center": [0.0, 0.0, 3.0], "half_extents": [2.0, 0.3, 0.15], "euler_deg": [0.0, 0.0, 45.0]},
          {"id": "Duct", "center": [0.0, 0.0, 3.35], "half_extents": [2.0, 0.4, 0.25], "euler_deg": [0.0, 0.0, -30.0]},
      ],
  })
  assert cad_hit["passed"] is False and cad_hit["G"] == 0
