# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic physical-engineering verification engine.

Provides three offline verification primitives usable both as agent tools and
by the Stage-D independent critic:
1. `verify_units_and_equations`: Pint + SymPy dimensional homogeneity & numeric checks.
2. `verify_engineering_checks`: Hard safety/feasibility constraint checkers across
   structural, civil, electrical, and mechanical disciplines (including 3D AABB
   MEP clash detection and FDS/LES fire-mesh D*/dx & CFL checks).
3. `inspect_deliverable_bytes`: Binary/structured deliverable integrity checks
   (magic bytes, ZIP integrity, JSON/YAML/CSV/Python syntax, placeholder scan).
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import shlex
import zipfile
from typing import Any

import pint
import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# Lazily constructed Pint UnitRegistry with civil/structural/MEP engineering units.
_UREG: pint.UnitRegistry | None = None

_SYMPY_FUNCS: dict[str, Any] = {
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    "min": sympy.Min,
    "max": sympy.Max,
    "pi": sympy.pi,
}
_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|XXX|PLACEHOLDER)\b")
_BAD_FLOAT_RE = re.compile(r"\b(?:NaN|nan|INF|inf|-inf|Infinity)\b")


def get_ureg() -> pint.UnitRegistry:
  """Returns a cached `pint.UnitRegistry` populated with engineering units."""
  global _UREG
  if _UREG is not None:
    return _UREG
  ureg = pint.UnitRegistry()
  custom_defs = (
      "kip = 1000 * lbf",
      "ksi = kip / inch ** 2",
      "psf = lbf / foot ** 2",
      "ksf = kip / foot ** 2",
      "plf = lbf / foot",
      "klf = kip / foot",
      "kVA = 1000 * volt * ampere",
      "kVAR = 1000 * volt * ampere",
      "ton_ref = 12000 * Btu / hour",
      "CFM = foot ** 3 / minute",
      "GPM = gallon / minute",
  )
  for definition in custom_defs:
    name = definition.split("=", 1)[0].strip()
    if name not in ureg:
      ureg.define(definition)
  _UREG = ureg
  return ureg


def _quantity(ureg: pint.UnitRegistry, value: float, unit: str) -> pint.Quantity:
  """Builds a `pint.Quantity` cleanly supporting temperature offset units."""
  u = (unit or "dimensionless").strip()
  alias = {
      "F": "degF",
      "degF": "degF",
      "C": "degC",
      "degC": "degC",
      "K": "kelvin",
      "pcf": "lbf / foot ** 3",
      "kcf": "kip / foot ** 3",
      "cfs": "foot ** 3 / second",
      "cms": "meter ** 3 / second",
      "fpm": "foot / minute",
      "fps": "foot / second",
      "BTU/h": "Btu / hour",
      "BTU/hr": "Btu / hour",
      "tons": "ton_ref",
      "ton": "ton_ref",
      "in": "inch",
      "ohm/kft": "ohm / (1000 * foot)",
  }.get(u, u)
  return ureg.Quantity(float(value), alias)


_SYMPY_AST_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Add": sympy.Add,
    "Mul": sympy.Mul,
    "Pow": sympy.Pow,
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
    "Symbol": sympy.Symbol,
}


def _safe_eval_sympy(expr_text: str, env: dict[str, Any]) -> Any:
  """Safely parses and evaluates an algebraic expression without Python `eval`."""
  if not isinstance(expr_text, str) or not expr_text.strip():
    raise ValueError("expression must be a non-empty string")
  if "__" in expr_text:
    raise ValueError("dunder tokens are not permitted in equations")
  local_dict = dict(_SYMPY_FUNCS)
  for k in env:
    if not _IDENT_RE.fullmatch(k):
      raise ValueError(f"invalid variable name: {k!r}")
    local_dict[k] = sympy.Symbol(k)
  tree = parse_expr(
      expr_text,
      local_dict=local_dict,
      global_dict=_SYMPY_AST_GLOBALS,
      transformations=_TRANSFORMS,
      evaluate=False,
  )
  # Check that every free symbol is bound
  unbound = [str(s) for s in tree.free_symbols if str(s) not in env]
  if unbound:
    raise ValueError(f"unbound symbol(s): {', '.join(sorted(unbound))}")
  return _eval_ast(tree, env)


def _eval_ast(node: sympy.Basic, env: dict[str, Any]) -> Any:
  """Recursively evaluates a parsed SymPy AST over `pint.Quantity`/numeric values."""
  if isinstance(node, sympy.Symbol):
    return env[node.name]
  if isinstance(node, sympy.Number):
    return float(node)
  if node is sympy.pi:
    return math.pi
  if isinstance(node, sympy.Add):
    acc = _eval_ast(node.args[0], env)
    for arg in node.args[1:]:
      acc = acc + _eval_ast(arg, env)
    return acc
  if isinstance(node, sympy.Mul):
    acc = _eval_ast(node.args[0], env)
    for arg in node.args[1:]:
      acc = acc * _eval_ast(arg, env)
    return acc
  if isinstance(node, sympy.Pow):
    base = _eval_ast(node.args[0], env)
    exp = _eval_ast(node.args[1], env)
    if isinstance(exp, pint.Quantity):
      if not exp.dimensionless:
        raise ValueError("exponent must be dimensionless")
      exp = float(exp.magnitude)
    return base ** exp
  if isinstance(node, sympy.Abs):
    return abs(_eval_ast(node.args[0], env))
  if isinstance(node, sympy.Min):
    vals = [_eval_ast(a, env) for a in node.args]
    out = vals[0]
    for v in vals[1:]:
      out = out if out <= v else v
    return out
  if isinstance(node, sympy.Max):
    vals = [_eval_ast(a, env) for a in node.args]
    out = vals[0]
    for v in vals[1:]:
      out = out if out >= v else v
    return out
  func_map = {
      sympy.sin: math.sin,
      sympy.cos: math.cos,
      sympy.tan: math.tan,
      sympy.exp: math.exp,
      sympy.log: math.log,
  }
  for cls, fn in func_map.items():
    if isinstance(node, cls):
      arg = _eval_ast(node.args[0], env)
      if isinstance(arg, pint.Quantity):
        if not arg.dimensionless:
          raise ValueError(f"{cls.__name__} argument must be dimensionless")
        arg = float(arg.to("dimensionless").magnitude)
      return fn(float(arg))
  raise ValueError(f"unsupported expression node: {type(node).__name__}")


def verify_units_and_equations(payload: dict[str, Any]) -> dict[str, Any]:
  """Checks unit conversions and dimensional/numeric consistency of equations.

  Args:
    payload: Dictionary with optional `conversions` and `equations` lists.
      - Each conversion: `{from_value, from_unit, to_unit, expected_value, rel_tol?}`
      - Each equation: `{name?, lhs, rhs, variables: {var: {value, unit}}, rel_tol?}`

  Returns:
    Structured verification summary with `passed`, `checks`, and `errors`.
  """
  ureg = get_ureg()
  checks: list[dict[str, Any]] = []
  errors: list[str] = []

  for idx, conv in enumerate(payload.get("conversions") or []):
    label = str(conv.get("name") or f"conversion_{idx + 1}")
    try:
      q_src = _quantity(ureg, float(conv["from_value"]), str(conv["from_unit"]))
      q_dst = q_src.to(
          _quantity(ureg, 1.0, str(conv["to_unit"])).units
      )
      computed = float(q_dst.magnitude)
      expected = float(conv["expected_value"])
      tol = float(conv.get("rel_tol", 1e-3))
      denom = max(abs(expected), 1e-12)
      rel_err = abs(computed - expected) / denom
      ok = rel_err <= tol
      checks.append({
          "kind": "conversion",
          "name": label,
          "passed": ok,
          "computed": computed,
          "expected": expected,
          "unit": str(q_dst.units),
          "rel_err": rel_err,
      })
      if not ok:
        errors.append(
            f"{label}: {conv['from_value']} {conv['from_unit']} = {computed:.6g}"
            f" {q_dst.units}, expected {expected:.6g} (rel_err={rel_err:.2%})"
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      errors.append(f"{label}: {type(exc).__name__}: {exc}")
      checks.append({"kind": "conversion", "name": label, "passed": False, "error": str(exc)})

  for idx, eq in enumerate(payload.get("equations") or []):
    label = str(eq.get("name") or f"equation_{idx + 1}")
    try:
      env: dict[str, Any] = {}
      for var, spec in (eq.get("variables") or {}).items():
        if isinstance(spec, dict):
          env[var] = _quantity(
              ureg, float(spec["value"]), str(spec.get("unit", "dimensionless"))
          )
        else:
          env[var] = float(spec)
      lhs_val = _safe_eval_sympy(str(eq["lhs"]), env)
      rhs_val = _safe_eval_sympy(str(eq["rhs"]), env)
      lhs_q = lhs_val if isinstance(lhs_val, pint.Quantity) else ureg.Quantity(lhs_val, "")
      rhs_q = rhs_val if isinstance(rhs_val, pint.Quantity) else ureg.Quantity(rhs_val, "")
      if lhs_q.dimensionality != rhs_q.dimensionality:
        msg = (
            f"{label}: dimensional mismatch ({lhs_q.dimensionality} vs"
            f" {rhs_q.dimensionality})"
        )
        errors.append(msg)
        checks.append({
            "kind": "equation",
            "name": label,
            "passed": False,
            "error": msg,
        })
        continue
      rhs_in_lhs = rhs_q.to(lhs_q.units)
      lhs_mag = float(lhs_q.magnitude)
      rhs_mag = float(rhs_in_lhs.magnitude)
      tol = float(eq.get("rel_tol", 1e-3))
      rel_err = abs(lhs_mag - rhs_mag) / max(abs(lhs_mag), abs(rhs_mag), 1e-12)
      ok = rel_err <= tol
      checks.append({
          "kind": "equation",
          "name": label,
          "passed": ok,
          "lhs": lhs_mag,
          "rhs": rhs_mag,
          "unit": str(lhs_q.units),
          "rel_err": rel_err,
      })
      if not ok:
        errors.append(
            f"{label}: LHS={lhs_mag:.6g} {lhs_q.units} vs RHS={rhs_mag:.6g}"
            f" {lhs_q.units} (rel_err={rel_err:.2%})"
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      errors.append(f"{label}: {type(exc).__name__}: {exc}")
      checks.append({"kind": "equation", "name": label, "passed": False, "error": str(exc)})

  return {
      "passed": not errors,
      "total_checks": len(checks),
      "passed_checks": sum(1 for c in checks if c.get("passed")),
      "errors": errors,
      "checks": checks,
  }


def _check_structural(data: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any]]:
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}

  members = data.get("members") or []
  dcrs: list[float] = []
  for idx, m in enumerate(members):
    mid = str(m.get("id") or f"member_{idx + 1}")
    demand = float(m.get("demand", 0.0))
    capacity = float(m.get("capacity", 0.0))
    if capacity <= 0:
      hard_failures.append(f"{mid}: capacity must be > 0 (got {capacity})")
      continue
    dcr = demand / capacity
    dcrs.append(dcr)
    limit = float(m.get("max_dcr", 1.0))
    if dcr > limit:
      hard_failures.append(f"{mid}: DCR {dcr:.3f} exceeds limit {limit:.3f}")
    elif dcr > 0.95 * limit:
      warnings.append(f"{mid}: high utilization DCR {dcr:.3f} (near {limit:.3f})")
    if "deflection" in m and "span" in m:
      defl = abs(float(m["deflection"]))
      span = float(m["span"])
      ratio = float(m.get("deflection_limit_ratio", 240.0))
      allow = span / ratio
      if defl > allow:
        hard_failures.append(
            f"{mid}: deflection {defl:.4f} exceeds L/{ratio:.0f} ({allow:.4f})"
        )

  for idx, d in enumerate(data.get("diaphragms") or []):
    did = str(d.get("id") or f"diaphragm_{idx + 1}")
    shear = float(d.get("shear_demand", 0.0))
    width = float(d.get("width", 0.0))
    length = float(d.get("length", 0.0))
    cap = float(d.get("unit_shear_capacity", 0.0))
    if width <= 0 or cap <= 0:
      hard_failures.append(f"{did}: invalid diaphragm width/capacity")
      continue
    unit_shear = shear / width
    if unit_shear > cap:
      hard_failures.append(
          f"{did}: unit shear {unit_shear:.2f} exceeds capacity {cap:.2f}"
      )
    max_aspect = float(d.get("max_aspect_ratio", 4.0))
    if length > 0 and max(length / width, width / length) > max_aspect:
      hard_failures.append(
          f"{did}: aspect ratio {max(length/width, width/length):.2f} exceeds {max_aspect:.2f}"
      )

  if dcrs:
    metrics["max_dcr"] = max(dcrs)
  return hard_failures, warnings, metrics


def _check_civil(data: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any]]:
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}
  min_fs = math.inf

  for idx, pad in enumerate(data.get("foundations") or []):
    pid = str(pad.get("id") or f"pad_{idx + 1}")
    q_app = float(pad.get("q_applied", 0.0))
    q_ult = float(pad.get("q_ult", 0.0))
    fs_req = float(pad.get("fs_required", 3.0))
    if q_app <= 0:
      hard_failures.append(f"{pid}: q_applied must be > 0")
    else:
      fs = q_ult / q_app
      min_fs = min(min_fs, fs)
      if fs < fs_req:
        hard_failures.append(
            f"{pid}: bearing FS={fs:.2f} < required {fs_req:.2f}"
        )
    if "settlement" in pad and "max_settlement" in pad:
      sett = float(pad["settlement"])
      max_s = float(pad["max_settlement"])
      if sett > max_s:
        hard_failures.append(
            f"{pid}: settlement {sett:.3f} exceeds allowable {max_s:.3f}"
        )

  for idx, ch in enumerate(data.get("spillways") or []):
    cid = str(ch.get("id") or f"spillway_{idx + 1}")
    b = float(ch.get("bottom_width", 0.0))
    y = float(ch.get("flow_depth", 0.0))
    z = float(ch.get("side_slope", 0.0))
    s = float(ch.get("slope", 0.0))
    n = float(ch.get("manning_n", 0.0))
    q_des = float(ch.get("design_flow", 0.0))
    si = str(ch.get("units", "us")).lower() == "si"
    k_manning = 1.0 if si else 1.486
    if b <= 0 or y <= 0 or s <= 0 or n <= 0:
      hard_failures.append(f"{cid}: invalid Manning channel geometry/roughness")
      continue
    area = (b + z * y) * y
    wetted = b + 2.0 * y * math.sqrt(1.0 + z * z)
    rh = area / wetted
    q_cap = (k_manning / n) * area * (rh ** (2.0 / 3.0)) * math.sqrt(s)
    metrics[f"{cid}_manning_q_cap"] = round(q_cap, 3)
    if q_cap < q_des:
      hard_failures.append(
          f"{cid}: Manning capacity {q_cap:.2f} < design flow {q_des:.2f}"
      )
    if "crest_elevation" in ch and "water_surface_elevation" in ch:
      fb = float(ch["crest_elevation"]) - float(ch["water_surface_elevation"])
      min_fb = float(ch.get("min_freeboard", 1.0))
      if fb < min_fb:
        hard_failures.append(
            f"{cid}: freeboard {fb:.2f} < required minimum {min_fb:.2f}"
        )

  for idx, sh in enumerate(data.get("shoring") or []):
    sid = str(sh.get("id") or f"shoring_{idx + 1}")
    driving = float(sh.get("driving_force", 0.0))
    resisting = float(sh.get("resisting_force", 0.0))
    fs_req = float(sh.get("fs_required", 1.5))
    if driving <= 0:
      hard_failures.append(f"{sid}: driving_force must be > 0")
      continue
    fs = resisting / driving
    min_fs = min(min_fs, fs)
    if fs < fs_req:
      hard_failures.append(f"{sid}: shoring FS={fs:.2f} < required {fs_req:.2f}")

  if min_fs < math.inf:
    metrics["min_factor_of_safety"] = round(min_fs, 3)
  return hard_failures, warnings, metrics


def _check_electrical(data: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any]]:
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}
  max_vd_seen = 0.0

  for idx, c in enumerate(data.get("circuits") or []):
    cid = str(c.get("id") or f"circuit_{idx + 1}")
    phases = int(c.get("phases", 3))
    v_ll = float(c.get("voltage_ll", 480.0))
    pf = float(c.get("power_factor", 0.9))
    if v_ll <= 0 or pf <= 0 or pf > 1.0:
      hard_failures.append(f"{cid}: invalid voltage ({v_ll}) or PF ({pf})")
      continue
    if "current_a" in c:
      i_load = float(c["current_a"])
    elif "kva" in c:
      i_load = (float(c["kva"]) * 1000.0) / (
          (math.sqrt(3.0) if phases == 3 else 1.0) * v_ll
      )
    else:
      p_kw = float(c.get("power_kw", 0.0))
      i_load = (p_kw * 1000.0) / (
          (math.sqrt(3.0) if phases == 3 else 1.0) * v_ll * pf
      )
    metrics[f"{cid}_computed_current_a"] = round(i_load, 2)

    base_amp = float(c.get("base_ampacity", 0.0))
    temp_f = float(c.get("temp_correction", 1.0))
    fill_f = float(c.get("fill_derating", 1.0))
    par = int(c.get("parallel_sets", 1))
    derated = base_amp * temp_f * fill_f * par
    continuous = bool(c.get("continuous", True))
    req_amp = 1.25 * i_load if continuous else i_load
    if base_amp > 0 and derated < req_amp:
      hard_failures.append(
          f"{cid}: derated ampacity {derated:.1f} A < required {req_amp:.1f} A"
      )

    if "length_ft" in c and "r_ohm_per_kft" in c:
      length = float(c["length_ft"])
      r = float(c["r_ohm_per_kft"])
      x = float(c.get("x_ohm_per_kft", 0.0))
      sin_phi = math.sqrt(max(0.0, 1.0 - pf * pf))
      mult = math.sqrt(3.0) if phases == 3 else 2.0
      dv = mult * (i_load / max(par, 1)) * (length / 1000.0) * (r * pf + x * sin_phi)
      vd_pct = 100.0 * dv / v_ll
      max_vd_seen = max(max_vd_seen, vd_pct)
      metrics[f"{cid}_vd_pct"] = round(vd_pct, 3)
      limit_vd = float(c.get("max_vd_pct", 3.0))
      if vd_pct > limit_vd:
        hard_failures.append(
            f"{cid}: voltage drop {vd_pct:.2f}% exceeds limit {limit_vd:.2f}%"
        )
      elif vd_pct > 0.9 * limit_vd:
        warnings.append(f"{cid}: voltage drop {vd_pct:.2f}% near limit {limit_vd:.2f}%")

    if "available_scc_ka" in c and "aic_rating_ka" in c:
      scc = float(c["available_scc_ka"])
      aic = float(c["aic_rating_ka"])
      if aic < scc:
        hard_failures.append(
            f"{cid}: AIC rating {aic:.1f} kA < available SCC {scc:.1f} kA"
        )

  metrics["max_voltage_drop_pct"] = round(max_vd_seen, 3)
  return hard_failures, warnings, metrics


def _aabb_overlap(
    a: dict[str, Any], b: dict[str, Any], default_clearance: float
) -> tuple[bool, list[float]]:
  """Checks whether two 3D axis-aligned boxes collide or violate clearance."""
  clr = max(
      float(a.get("clearance", default_clearance)),
      float(b.get("clearance", default_clearance)),
  )
  amin, amax = a["min_xyz"], a["max_xyz"]
  bmin, bmax = b["min_xyz"], b["max_xyz"]
  overlaps = [
      min(amax[i], bmax[i]) - max(amin[i], bmin[i]) + clr
      for i in range(3)
  ]
  return all(ov > 1e-6 for ov in overlaps), [round(ov, 4) for ov in overlaps]


def _check_mechanical(data: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any]]:
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}

  for idx, loop in enumerate(data.get("thermal_loops") or []):
    lid = str(loop.get("id") or f"loop_{idx + 1}")
    flow = float(loop.get("flow_rate", 0.0))
    unit = str(loop.get("flow_unit", "GPM"))
    dt = float(loop.get("delta_t", 0.0))
    q_rep = float(loop.get("heat_load_reported", 0.0))
    q_unit = str(loop.get("heat_unit", "BTU/h"))
    if flow <= 0 or dt <= 0:
      hard_failures.append(f"{lid}: non-positive flow_rate ({flow}) or delta_t ({dt})")
      continue
    if unit == "GPM":
      q_calc_btuh = 500.0 * flow * dt
      q_calc = q_calc_btuh / 12000.0 if q_unit.startswith("ton") else (
          q_calc_btuh * 0.000293071 if q_unit == "kW" else q_calc_btuh
      )
    elif unit == "CFM":
      q_calc_btuh = 1.08 * flow * dt
      q_calc = q_calc_btuh * 0.000293071 if q_unit == "kW" else q_calc_btuh
    else:  # kg/s and K/degC
      cp = float(loop.get("cp_kj_kgk", 4.184))
      q_calc = flow * cp * dt  # kW
    rel_err = abs(q_calc - q_rep) / max(abs(q_calc), 1e-9)
    metrics[f"{lid}_heat_calc"] = round(q_calc, 3)
    if rel_err > float(loop.get("rel_tol", 0.05)):
      hard_failures.append(
          f"{lid}: heat balance mismatch (reported={q_rep:.3g} {q_unit}, "
          f"calculated={q_calc:.3g} {q_unit}, err={rel_err:.1%})"
      )
    if "velocity" in loop and "max_velocity" in loop:
      if float(loop["velocity"]) > float(loop["max_velocity"]):
        hard_failures.append(
            f"{lid}: velocity {loop['velocity']} exceeds max {loop['max_velocity']}"
        )

  elements = data.get("mep_elements") or []
  if elements:
    default_clr = float(data.get("default_clearance", 0.0))
    allowed_pairs = {
        tuple(sorted(map(str, p))) for p in (data.get("allowed_pairs") or [])
    }
    clashes: list[dict[str, Any]] = []
    for i in range(len(elements)):
      for j in range(i + 1, len(elements)):
        a, b = elements[i], elements[j]
        aid, bid = str(a.get("id", i)), str(b.get("id", j))
        if tuple(sorted((aid, bid))) in allowed_pairs:
          continue
        hit, ov = _aabb_overlap(a, b, default_clr)
        if hit:
          clashes.append({"a": aid, "b": bid, "overlap_xyz": ov})
          hard_failures.append(
              f"3D clash/clearance violation between {aid} and {bid}: overlap {ov}"
          )
    metrics["mep_clash_count"] = len(clashes)

  for idx, cfd in enumerate(data.get("fire_cfd") or []):
    fid = str(cfd.get("id") or f"fire_{idx + 1}")
    q_kw = float(cfd.get("q_kw", 0.0))
    dx = float(cfd.get("dx_m", 0.0))
    rho = float(cfd.get("ambient_rho", 1.204))
    cp = float(cfd.get("ambient_cp", 1.005))
    t_inf = float(cfd.get("ambient_t_k", 293.15))
    g = float(cfd.get("g", 9.81))
    if q_kw <= 0 or dx <= 0:
      hard_failures.append(f"{fid}: invalid heat release q_kw or cell size dx_m")
      continue
    d_star = (q_kw / (rho * cp * t_inf * math.sqrt(g))) ** 0.4
    ratio = d_star / dx
    metrics[f"{fid}_dstar_over_dx"] = round(ratio, 2)
    r_min = float(cfd.get("target_dstar_dx_min", 4.0))
    r_max = float(cfd.get("target_dstar_dx_max", 16.0))
    if ratio < r_min:
      hard_failures.append(
          f"{fid}: LES mesh too coarse (D*/dx={ratio:.2f} < {r_min:.1f})"
      )
    elif ratio > r_max:
      warnings.append(
          f"{fid}: LES mesh unusually fine (D*/dx={ratio:.2f} > {r_max:.1f}, high compute cost)"
      )
    if "dt_s" in cfd and "u_max_ms" in cfd:
      cfl = float(cfd["u_max_ms"]) * float(cfd["dt_s"]) / dx
      metrics[f"{fid}_cfl"] = round(cfl, 3)
      max_cfl = float(cfd.get("max_cfl", 1.0))
      if cfl > max_cfl:
        hard_failures.append(f"{fid}: CFL={cfl:.3f} > max {max_cfl:.2f}")

  return hard_failures, warnings, metrics


_DOMAIN_DISPATCH = {
    "structural": _check_structural,
    "civil": _check_civil,
    "electrical": _check_electrical,
    "mechanical": _check_mechanical,
}


def verify_engineering_checks(payload: dict[str, Any]) -> dict[str, Any]:
  """Runs deterministic hard-constraint checks for `structural|civil|electrical|mechanical`.

  Computes the benchmark-aligned hard-constraint gate `G` (`1` if no hard safety/
  feasibility constraint is violated, else `0`) alongside `hard_failures`,
  `warnings`, and diagnostic `metrics`.
  """
  discipline = str(payload.get("discipline", "")).strip().lower()
  checker = _DOMAIN_DISPATCH.get(discipline)
  if checker is None:
    return {
        "passed": False,
        "G": 0,
        "error": (
            f"unknown discipline {discipline!r}; expected one of"
            f" {', '.join(sorted(_DOMAIN_DISPATCH))}"
        ),
    }
  hard_failures, warnings, metrics = checker(payload)
  return {
      "discipline": discipline,
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "hard_failures": hard_failures,
      "warnings": warnings,
      "metrics": metrics,
  }


def inspect_deliverable_bytes(path: str, data: bytes) -> dict[str, Any]:
  """Validates a deliverable's structure, format magic bytes, and completeness."""
  low = path.lower()
  issues: list[str] = []
  info: dict[str, Any] = {"path": path, "size": len(data), "ok": True}

  if not data:
    return {**info, "ok": False, "issues": ["file is empty (0 bytes)"]}

  if low.endswith(".zip"):
    if not data.startswith(b"PK\x03\x04") and not data.startswith(b"PK\x05\x06"):
      issues.append("missing ZIP magic signature")
    else:
      try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
          bad = zf.testzip()
          names = zf.namelist()
          info["zip_entries"] = len(names)
          if bad is not None:
            issues.append(f"corrupt ZIP member: {bad}")
          if not names:
            issues.append("ZIP archive contains zero entries")
      except zipfile.BadZipFile as exc:
        issues.append(f"invalid ZIP archive: {exc}")
  elif low.endswith((".docx", ".xlsx", ".pptx")):
    if not data.startswith(b"PK\x03\x04"):
      issues.append("Office Open XML file is not a valid ZIP container (wrote plain text?)")
    else:
      try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
          names = set(zf.namelist())
          if "[Content_Types].xml" not in names:
            issues.append("missing [Content_Types].xml in Office archive")
      except zipfile.BadZipFile as exc:
        issues.append(f"corrupt Office archive: {exc}")
  elif low.endswith(".pdf"):
    if not data.lstrip().startswith(b"%PDF-"):
      issues.append("missing %PDF- signature (wrote text instead of PDF?)")
  elif low.endswith(".ifc"):
    head = data[:256].decode("utf-8", "replace")
    if "ISO-10303-21;" not in head:
      issues.append("missing ISO-10303-21; STEP/IFC header")
  else:
    text = data.decode("utf-8", "replace")
    if low.endswith(".json"):
      try:
        json.loads(text)
      except ValueError as exc:
        issues.append(f"invalid JSON: {exc}")
    elif low.endswith(".py"):
      try:
        ast.parse(text)
      except SyntaxError as exc:
        issues.append(f"Python syntax error at line {exc.lineno}: {exc.msg}")
    elif low.endswith(".csv"):
      rows = list(csv.reader(io.StringIO(text)))
      info["csv_rows"] = len(rows)
      if len(rows) < 2:
        issues.append("CSV has fewer than 2 rows")
    if low.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".html")):
      if m := _PLACEHOLDER_RE.search(text):
        issues.append(f"contains unresolved placeholder token {m.group(0)!r}")
      if m := _BAD_FLOAT_RE.search(text):
        issues.append(f"contains non-finite numeric token {m.group(0)!r}")

  info["issues"] = issues
  info["ok"] = not issues
  return info


def build_container_probe_script(paths: list[str]) -> str:
  """Builds a self-contained Python command inspecting container deliverable paths."""
  quoted = json.dumps(paths)
  script = f"""import ast, csv, io, json, os, re, zipfile
paths = {quoted}
out = []
for p in paths:
    if not os.path.exists(p):
        out.append({{"path": p, "exists": False, "ok": False, "issues": ["missing"]}})
        continue
    if os.path.isdir(p):
        files = []
        for root, _, fns in os.walk(p):
            for fn in fns:
                files.append(os.path.join(root, fn))
        out.append({{"path": p, "exists": True, "is_dir": True, "file_count": len(files), "sample": sorted(files)[:20], "ok": len(files) > 0}})
        continue
    size = os.path.getsize(p)
    issues = []
    if size == 0:
        issues.append("empty")
    low = p.lower()
    with open(p, "rb") as fh:
        head = fh.read(16)
        data = head + fh.read(min(size, 2 * 1024 * 1024))
    if low.endswith((".zip", ".docx", ".xlsx", ".pptx")):
        try:
            with zipfile.ZipFile(p, "r") as zf:
                bad = zf.testzip()
                if bad:
                    issues.append(f"corrupt zip member {{bad}}")
                if not zf.namelist():
                    issues.append("empty archive")
        except Exception as e:
            issues.append(f"zip error: {{e}}")
    elif low.endswith(".pdf") and not head.lstrip().startswith(b"%PDF-"):
        issues.append("missing %PDF- header")
    elif low.endswith(".ifc") and b"ISO-10303-21;" not in data[:256]:
        issues.append("missing ISO-10303-21; header")
    elif low.endswith(".py"):
        try:
            ast.parse(open(p, "r", encoding="utf-8", errors="replace").read())
        except SyntaxError as e:
            issues.append(f"syntax error line {{e.lineno}}: {{e.msg}}")
    elif low.endswith(".json"):
        try:
            json.load(open(p, "r", encoding="utf-8"))
        except Exception as e:
            issues.append(f"json error: {{e}}")
    out.append({{"path": p, "exists": True, "size": size, "ok": not issues, "issues": issues}})
print(json.dumps(out))
"""
  return f"python3 -c {shlex.quote(script)}"
