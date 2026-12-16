# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
# Licensed under the Apache License, Version 2.0

"""Unit tests for models_config and pe_verify deterministic engineering checks."""

from __future__ import annotations

import io
import pathlib
import sys
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import models_config
import pe_verify


def test_all_11_google_cloud_models_configured() -> None:
  assert len(models_config.GOOGLE_CLOUD_PROFILES) == 11
  for mid in models_config.GOOGLE_CLOUD_PROFILES:
    prof = models_config.resolve_profile(f"google-cloud/{mid}")
    assert prof.model_id == mid
    assert prof.context_window >= 131_072
    assert prof.max_output_tokens >= 16_384

  claude = models_config.resolve_profile("claude-opus-5-5")
  assert claude.needs_explicit_cache_markers is True
  assert claude.forbids_sampling_params is True
  assert claude.forbids_forced_tool_choice is True
  assert models_config.phase_effort("verify", claude, "balanced") == "max"

  argon = models_config.resolve_profile("gemini-4-argon")
  assert argon.forbids_thinking_budget is True
  assert models_config.phase_effort("verify", argon, "max_accuracy") == "high"

  msgs = [
      {"role": "system", "content": "sys"},
      {"role": "user", "content": "u1"},
      {"role": "assistant", "content": "a1"},
  ]
  marked_claude = models_config.apply_cache_breakpoints(msgs, claude)
  assert marked_claude[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
  assert marked_claude[1]["content"] == "u1"
  assert marked_claude[2]["content"][0]["cache_control"] == {"type": "ephemeral"}
  assert models_config.apply_cache_breakpoints(msgs, argon) == msgs


def test_verify_units_and_equations_pass_and_catch_errors() -> None:
  ok_res = pe_verify.verify_units_and_equations({
      "conversions": [
          {
              "name": "kip_to_kn",
              "from_value": 100.0,
              "from_unit": "kip",
              "to_unit": "kN",
              "expected_value": 444.822,
              "rel_tol": 1e-3,
          },
          {
              "name": "ton_to_kw",
              "from_value": 100.0,
              "from_unit": "ton_ref",
              "to_unit": "kW",
              "expected_value": 351.685,
              "rel_tol": 1e-3,
          },
      ],
      "equations": [
          {
              "name": "bending_stress",
              "lhs": "sigma",
              "rhs": "M / S",
              "variables": {
                  "sigma": {"value": 24.0, "unit": "ksi"},
                  "M": {"value": 200.0, "unit": "kip * foot"},
                  "S": {"value": 100.0, "unit": "inch ** 3"},
              },
              "rel_tol": 1e-3,
          }
      ],
  })
  assert ok_res["passed"] is True
  assert ok_res["passed_checks"] == 3

  bad_res = pe_verify.verify_units_and_equations({
      "conversions": [
          {
              "name": "unit_trap",
              "from_value": 10.0,
              "from_unit": "kip",
              "to_unit": "lbf",
              "expected_value": 10.0,  # forgot x1000
          }
      ],
      "equations": [
          {
              "name": "dim_mismatch",
              "lhs": "sigma",
              "rhs": "M * S",
              "variables": {
                  "sigma": {"value": 24.0, "unit": "ksi"},
                  "M": {"value": 200.0, "unit": "kip * foot"},
                  "S": {"value": 100.0, "unit": "inch ** 3"},
              },
          }
      ],
  })
  assert bad_res["passed"] is False
  assert len(bad_res["errors"]) == 2
  assert "dimensional mismatch" in bad_res["errors"][1]


def test_structural_civil_electrical_mechanical_checks() -> None:
  # Structural: pass vs DCR violation
  s_ok = pe_verify.verify_engineering_checks({
      "discipline": "structural",
      "members": [
          {"id": "W18x50", "demand": 180.0, "capacity": 240.0, "deflection": 0.4, "span": 240.0}
      ],
      "diaphragms": [
          {"id": "Roof-1", "shear_demand": 40_000, "width": 100.0, "length": 160.0, "unit_shear_capacity": 450.0}
      ],
  })
  assert s_ok["passed"] is True and s_ok["G"] == 1

  s_fail = pe_verify.verify_engineering_checks({
      "discipline": "structural",
      "members": [{"id": "B1", "demand": 260.0, "capacity": 240.0}],
  })
  assert s_fail["passed"] is False and s_fail["G"] == 0

  # Civil: Manning spillway & footing bearing
  c_ok = pe_verify.verify_engineering_checks({
      "discipline": "civil",
      "foundations": [
          {"id": "Pad-A", "q_applied": 3.0, "q_ult": 10.5, "fs_required": 3.0, "settlement": 0.65, "max_settlement": 1.0}
      ],
      "spillways": [
          {
              "id": "SW-1",
              "bottom_width": 20.0,
              "flow_depth": 4.0,
              "side_slope": 2.0,
              "slope": 0.01,
              "manning_n": 0.03,
              "design_flow": 1000.0,
              "crest_elevation": 106.0,
              "water_surface_elevation": 104.0,
              "min_freeboard": 1.5,
              "units": "us",
          }
      ],
  })
  assert c_ok["passed"] is True and c_ok["G"] == 1

  # Electrical: 3-phase 480V feeder voltage drop and ampacity
  e_ok = pe_verify.verify_engineering_checks({
      "discipline": "electrical",
      "circuits": [
          {
              "id": "FDR-1",
              "phases": 3,
              "voltage_ll": 480.0,
              "power_kw": 120.0,
              "power_factor": 0.9,
              "base_ampacity": 285.0,
              "temp_correction": 0.94,
              "fill_derating": 0.80,
              "continuous": True,
              "length_ft": 180.0,
              "r_ohm_per_kft": 0.052,
              "x_ohm_per_kft": 0.041,
              "max_vd_pct": 3.0,
              "available_scc_ka": 28.0,
              "aic_rating_ka": 35.0,
          }
      ],
  })
  assert e_ok["passed"] is True and e_ok["G"] == 1

  e_fail = pe_verify.verify_engineering_checks({
      "discipline": "electrical",
      "circuits": [
          {
              "id": "FDR-LONG",
              "phases": 3,
              "voltage_ll": 480.0,
              "power_kw": 200.0,
              "power_factor": 0.85,
              "base_ampacity": 285.0,
              "temp_correction": 0.88,
              "fill_derating": 0.80,
              "continuous": True,
              "length_ft": 650.0,
              "r_ohm_per_kft": 0.077,
              "x_ohm_per_kft": 0.043,
              "max_vd_pct": 3.0,
          }
      ],
  })
  assert e_fail["passed"] is False and e_fail["G"] == 0

  # Mechanical: thermal balance + 3D MEP clash detection + FDS D*/dx
  m_fail = pe_verify.verify_engineering_checks({
      "discipline": "mechanical",
      "thermal_loops": [
          {"id": "CHW-1", "flow_rate": 240.0, "flow_unit": "GPM", "delta_t": 10.0, "heat_load_reported": 100.0, "heat_unit": "ton"}
      ],
      "mep_elements": [
          {"id": "CableTray-A", "min_xyz": [0, 0, 3.0], "max_xyz": [10, 1.0, 3.3], "clearance": 0.1},
          {"id": "CHW-Pipe-1", "min_xyz": [4.0, -2.0, 3.1], "max_xyz": [4.4, 3.0, 3.5], "clearance": 0.1},
      ],
      "fire_cfd": [
          {"id": "PoolFire", "q_kw": 2500.0, "dx_m": 0.5, "dt_s": 0.25, "u_max_ms": 4.0}
      ],
  })
  assert m_fail["passed"] is False and m_fail["G"] == 0
  assert m_fail["metrics"]["mep_clash_count"] == 1
  assert any("3D clash" in msg for msg in m_fail["hard_failures"])
  assert any("LES mesh too coarse" in msg for msg in m_fail["hard_failures"])


def test_inspect_deliverable_bytes() -> None:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr("[Content_Types].xml", "<Types/>")
    zf.writestr("word/document.xml", "<w:document/>")
  assert pe_verify.inspect_deliverable_bytes("memo.docx", buf.getvalue())["ok"] is True
  assert pe_verify.inspect_deliverable_bytes("memo.docx", b"Plain text memo")["ok"] is False
  assert pe_verify.inspect_deliverable_bytes("report.pdf", b"%PDF-1.7\n...")["ok"] is True
  assert pe_verify.inspect_deliverable_bytes("report.pdf", b"not a pdf")["ok"] is False
  assert pe_verify.inspect_deliverable_bytes("model.ifc", b"ISO-10303-21;\nHEADER;")["ok"] is True
  assert pe_verify.inspect_deliverable_bytes("sol.py", b"def ok():\n    return 1\n")["ok"] is True
  assert pe_verify.inspect_deliverable_bytes("sol.py", b"def bad(:\n")["ok"] is False
  assert pe_verify.inspect_deliverable_bytes("notes.md", b"Value is TODO")["ok"] is False
