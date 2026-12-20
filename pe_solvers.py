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

"""Deterministic numerical physical-engineering solvers for PLE v2.0.

Provides five first-principles SciPy/NumPy physics verification solvers usable
both as agent tools and by the clean-context Critic:
  1. `solve_structural_fea`: 2D/3D Direct-Stiffness FEA truss & Euler-Bernoulli
     frame/beam solver with equilibrium residual, Euler buckling, AISC 360-22
     H1-1 axial-flexural interaction, deflection, and modal frequency checks.
  2. `solve_circuit_mna`: DC & AC complex-phasor Modified Nodal Analysis (MNA)
     multi-bus circuit/power-flow solver with KCL conservation, voltage drop,
     ampacity, and Thevenin bolted short-circuit fault current (AIC vs SCC).
  3. `solve_fluid_thermal`: Exact Colebrook-White Darcy-Weisbach friction,
     coupled Newton-Raphson multi-loop pipe network solver (mass & loop energy
     conservation), heat-exchanger LMTD / epsilon-NTU 1st+2nd Law verifier, and
     compressible isentropic flow checks.
  4. `solve_geotech_hydro`: Meyerhof/Vesic bearing capacity, Rankine/Coulomb
     retaining-wall overturning/sliding/kern stability, Bishop simplified
     method of slices circular slope stability, and Manning normal/critical
     depth open-channel solver.
  5. `verify_cad_tolerances`: Exact 3D Separating-Axis-Theorem (SAT) Oriented
     Bounding Box (OBB) clash/clearance detector and GD&T worst-case / RSS /
     6-sigma Cpk / MMC true-position tolerance stackup validator.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import linalg, optimize


def _as_float(val: Any, default: float = 0.0) -> float:
  if val is None:
    return default
  return float(val)


# ---------------------------------------------------------------------------
# 1. STRUCTURAL 2D/3D DIRECT-STIFFNESS FEA TRUSS & EULER-BERNOULLI FRAME SOLVER
# ---------------------------------------------------------------------------

def _frame2d_local_stiffness(e_mod: float, area: float, inertia: float, length: float) -> np.ndarray:
  ea_l = e_mod * area / length
  ei = e_mod * inertia
  l2 = length * length
  l3 = l2 * length
  k1 = 12.0 * ei / l3
  k2 = 6.0 * ei / l2
  k3 = 4.0 * ei / length
  k4 = 2.0 * ei / length
  return np.array([
      [ea_l, 0.0, 0.0, -ea_l, 0.0, 0.0],
      [0.0, k1, k2, 0.0, -k1, k2],
      [0.0, k2, k3, 0.0, -k2, k4],
      [-ea_l, 0.0, 0.0, ea_l, 0.0, 0.0],
      [0.0, -k1, -k2, 0.0, k1, -k2],
      [0.0, k2, k4, 0.0, -k2, k3],
  ], dtype=np.float64)


def _frame2d_transform(cos_t: float, sin_t: float) -> np.ndarray:
  t = np.zeros((6, 6), dtype=np.float64)
  r = np.array([
      [cos_t, sin_t, 0.0],
      [-sin_t, cos_t, 0.0],
      [0.0, 0.0, 1.0],
  ], dtype=np.float64)
  t[:3, :3] = r
  t[3:, 3:] = r
  return t


def solve_structural_fea(payload: dict[str, Any]) -> dict[str, Any]:
  """Solves 2D/3D pin-jointed trusses or 2D Euler-Bernoulli frames/beams.

  Payload schema:
    mode: "truss2d" | "truss3d" | "frame2d" (default "frame2d")
    nodes: [{"id": "N1", "x": 0.0, "y": 0.0, "z"?: 0.0,
             "fix"?: [ux, uy, rz] (bools), "load"?: [fx, fy, mz], "mass"?: float}]
    elements: [{"id": "E1", "n1": "N1", "n2": "N2", "E": ..., "A": ...,
                "I"?: ..., "K"?: 1.0, "w_transverse"?: 0.0,
                "fy_stress"?: ..., "Pc"?: ..., "Mc"?: ..., "Vc"?: ...,
                "max_dcr"?: 1.0, "buckling_fs_req"?: 1.67,
                "deflection_limit_ratio"?: 240.0}]
    min_natural_freq_hz?: float
    max_nodal_disp?: float
  """
  hard_failures: list[str] = []
  warnings: list[str] = []
  mode = str(payload.get("mode", "frame2d")).strip().lower()
  if mode not in ("truss2d", "truss3d", "frame2d"):
    return {"passed": False, "G": 0, "error": f"unsupported FEA mode {mode!r}"}

  nodes = payload.get("nodes") or []
  elements = payload.get("elements") or []
  if len(nodes) < 2 or not elements:
    return {"passed": False, "G": 0, "error": "FEA requires >= 2 nodes and >= 1 element"}

  dof_per_node = 2 if mode == "truss2d" else 3
  n_nodes = len(nodes)
  n_dof = n_nodes * dof_per_node
  node_idx = {str(n["id"]): i for i, n in enumerate(nodes)}
  coords = np.zeros((n_nodes, 3), dtype=np.float64)
  f_ext = np.zeros(n_dof, dtype=np.float64)
  fixed_mask = np.zeros(n_dof, dtype=bool)
  m_diag = np.zeros(n_dof, dtype=np.float64)

  for i, n in enumerate(nodes):
    coords[i, 0] = _as_float(n.get("x", 0.0))
    coords[i, 1] = _as_float(n.get("y", 0.0))
    coords[i, 2] = _as_float(n.get("z", 0.0))
    fix = n.get("fix") or []
    load = n.get("load") or []
    mass = _as_float(n.get("mass", 0.0))
    for d in range(dof_per_node):
      if d < len(fix) and bool(fix[d]):
        fixed_mask[i * dof_per_node + d] = True
      if d < len(load):
        f_ext[i * dof_per_node + d] += _as_float(load[d])
      if mass > 0.0 and (mode != "frame2d" or d < 2):
        m_diag[i * dof_per_node + d] += mass

  k_glob = np.zeros((n_dof, n_dof), dtype=np.float64)
  f_equiv = np.zeros(n_dof, dtype=np.float64)
  elem_cache: list[dict[str, Any]] = []

  for idx_e, el in enumerate(elements):
    eid = str(el.get("id") or f"E{idx_e + 1}")
    n1, n2 = str(el["n1"]), str(el["n2"])
    if n1 not in node_idx or n2 not in node_idx:
      hard_failures.append(f"{eid}: unknown node reference ({n1}, {n2})")
      continue
    i1, i2 = node_idx[n1], node_idx[n2]
    dv = coords[i2] - coords[i1]
    if mode in ("truss2d", "frame2d"):
      dv = np.array([dv[0], dv[1], 0.0], dtype=np.float64)
    length = float(np.linalg.norm(dv))
    e_mod = _as_float(el.get("E", 0.0))
    area = _as_float(el.get("A", 0.0))
    inertia = _as_float(el.get("I", 0.0))
    if length <= 1e-12 or e_mod <= 0.0 or area <= 0.0:
      hard_failures.append(f"{eid}: invalid geometry/material (L={length}, E={e_mod}, A={area})")
      continue
    if mode == "frame2d" and inertia <= 0.0:
      hard_failures.append(f"{eid}: frame2d requires I > 0")
      continue

    dofs = (
        list(range(i1 * dof_per_node, (i1 + 1) * dof_per_node))
        + list(range(i2 * dof_per_node, (i2 + 1) * dof_per_node))
    )

    if mode in ("truss2d", "truss3d"):
      dvec = dv[:dof_per_node] / length
      tt = np.outer(dvec, dvec)
      k_sub = (e_mod * area / length) * np.block([[tt, -tt], [-tt, tt]])
      k_glob[np.ix_(dofs, dofs)] += k_sub
      f_fix_loc = np.zeros(2 * dof_per_node, dtype=np.float64)
      t_mat = None
    else:
      c, s = float(dv[0] / length), float(dv[1] / length)
      k_loc = _frame2d_local_stiffness(e_mod, area, inertia, length)
      t_mat = _frame2d_transform(c, s)
      k_el_g = t_mat.T @ k_loc @ t_mat
      k_glob[np.ix_(dofs, dofs)] += k_el_g
      # Transverse uniform distributed load w (positive along local +y)
      w = _as_float(el.get("w_transverse", 0.0))
      # Fixed-end reaction vector in local coords: [0, -wL/2, -wL^2/12, 0, -wL/2, +wL^2/12]
      # Equivalent nodal load in local coords is -f_fix_loc:
      f_fix_loc = np.array([
          0.0,
          -0.5 * w * length,
          -w * length * length / 12.0,
          0.0,
          -0.5 * w * length,
          w * length * length / 12.0,
      ], dtype=np.float64)
      if abs(w) > 0.0:
        f_equiv[dofs] += t_mat.T @ (-f_fix_loc)

    # Optional distributed element mass for modal frequency
    rho_l = _as_float(el.get("mass_per_length", 0.0))
    if rho_l > 0.0:
      half_m = 0.5 * rho_l * length
      for node_i in (i1, i2):
        for d in range(2 if mode == "frame2d" else dof_per_node):
          m_diag[node_i * dof_per_node + d] += half_m

    elem_cache.append({
        "id": eid,
        "spec": el,
        "i1": i1,
        "i2": i2,
        "dofs": dofs,
        "length": length,
        "dv": dv,
        "E": e_mod,
        "A": area,
        "I": inertia,
        "T": t_mat,
        "f_fix_loc": f_fix_loc,
    })

  if hard_failures:
    return {
        "passed": False,
        "G": 0,
        "mode": mode,
        "hard_failures": hard_failures,
        "warnings": warnings,
    }

  free_dofs = np.where(~fixed_mask)[0]
  if free_dofs.size == 0:
    return {"passed": False, "G": 0, "hard_failures": ["all DOFs are fixed; no free DOFs"]}

  k_ff = k_glob[np.ix_(free_dofs, free_dofs)]
  rhs_f = (f_ext + f_equiv)[free_dofs]

  try:
    cond_num = float(np.linalg.cond(k_ff))
    if not math.isfinite(cond_num) or cond_num > 1e13:
      hard_failures.append(
          f"stiffness matrix nearly singular / unstable mechanism (cond={cond_num:.3e})"
      )
      return {
          "passed": False,
          "G": 0,
          "mode": mode,
          "condition_number": cond_num,
          "hard_failures": hard_failures,
          "warnings": warnings,
      }
    u_f = linalg.solve(k_ff, rhs_f, assume_a="sym")
  except Exception as exc:
    hard_failures.append(f"singular global stiffness matrix (mechanism): {exc}")
    return {"passed": False, "G": 0, "mode": mode, "hard_failures": hard_failures}

  u_glob = np.zeros(n_dof, dtype=np.float64)
  u_glob[free_dofs] = u_f
  # Support reactions R = K u - (f_ext + f_equiv)
  reactions = k_glob @ u_glob - (f_ext + f_equiv)
  # Check global equilibrium residual on free DOFs
  free_res = float(np.linalg.norm(reactions[free_dofs], ord=np.inf))
  load_scale = max(float(np.linalg.norm(f_ext + f_equiv, ord=np.inf)), 1.0)
  rel_eq_res = free_res / load_scale
  if rel_eq_res > 1e-6:
    hard_failures.append(f"equilibrium residual {rel_eq_res:.3e} exceeds 1e-6")

  # Global static sum of forces check (F_ext + F_equiv_total + Reactions == 0)
  sum_fx = float(np.sum(f_ext[0::dof_per_node] + f_equiv[0::dof_per_node] + reactions[0::dof_per_node]))
  sum_fy = float(np.sum(f_ext[1::dof_per_node] + f_equiv[1::dof_per_node] + reactions[1::dof_per_node]))
  if abs(sum_fx) / load_scale > 1e-6 or abs(sum_fy) / load_scale > 1e-6:
    hard_failures.append(f"global force balance violated: sum_Fx={sum_fx:.3e}, sum_Fy={sum_fy:.3e}")

  # Element forces, buckling, AISC H1-1 interaction, deflection
  elem_results: list[dict[str, Any]] = []
  max_dcr = 0.0
  min_buckling_fs = math.inf
  max_disp_mag = 0.0

  for i in range(n_nodes):
    ux = u_glob[i * dof_per_node]
    uy = u_glob[i * dof_per_node + 1]
    uz = u_glob[i * dof_per_node + 2] if mode == "truss3d" else 0.0
    max_disp_mag = max(max_disp_mag, math.sqrt(ux * ux + uy * uy + uz * uz))

  if "max_nodal_disp" in payload:
    lim_u = _as_float(payload["max_nodal_disp"])
    if max_disp_mag > lim_u:
      hard_failures.append(f"max nodal displacement {max_disp_mag:.5g} > limit {lim_u:.5g}")

  for ec in elem_cache:
    eid = ec["id"]
    el = ec["spec"]
    L = ec["length"]
    dofs = ec["dofs"]
    u_el = u_glob[dofs]
    if mode in ("truss2d", "truss3d"):
      dvec = ec["dv"][:dof_per_node] / L
      delta_axial = float(np.dot(u_el[dof_per_node:] - u_el[:dof_per_node], dvec))
      axial_force = (ec["E"] * ec["A"] / L) * delta_axial  # + tension, - compression
      max_shear = 0.0
      max_moment = 0.0
      mid_defl = 0.0
    else:
      u_loc = ec["T"] @ u_el
      k_loc = _frame2d_local_stiffness(ec["E"], ec["A"], ec["I"], L)
      f_loc = k_loc @ u_loc + ec["f_fix_loc"]
      # Axial tension positive: f_loc[3] == -f_loc[0]
      axial_force = float(f_loc[3])
      v1, m1 = float(f_loc[1]), float(-f_loc[2])
      v2, m2 = float(-f_loc[4]), float(f_loc[5])
      w = _as_float(el.get("w_transverse", 0.0))
      max_shear = max(abs(v1), abs(v2))
      # Exact maximum moment along span (endpoints + interior zero-shear point)
      cand_m = [abs(m1), abs(m2)]
      if abs(w) > 1e-12:
        x_star = -v1 / w
        if 0.0 < x_star < L:
          m_star = m1 + v1 * x_star + 0.5 * w * x_star * x_star
          cand_m.append(abs(m_star))
      max_moment = max(cand_m)
      # Transverse deflection at midspan using Hermite shape functions + fixed-end particular deflection
      v_n1, th1, v_n2, th2 = u_loc[1], u_loc[2], u_loc[4], u_loc[5]
      v_mid_hom = 0.5 * (v_n1 + v_n2) + (L / 8.0) * (th1 - th2)
      v_mid_part = (w * (L ** 4)) / (384.0 * ec["E"] * ec["I"])
      mid_defl = abs(v_mid_hom + v_mid_part)

    axial_stress = axial_force / ec["A"]
    k_eff = _as_float(el.get("K", 1.0))
    p_cr = None
    buckling_fs = None
    if ec["I"] > 0.0 and axial_force < -1e-12:
      p_cr = (math.pi ** 2) * ec["E"] * ec["I"] / ((k_eff * L) ** 2)
      buckling_fs = p_cr / abs(axial_force)
      min_buckling_fs = min(min_buckling_fs, buckling_fs)
      req_bfs = _as_float(el.get("buckling_fs_req", 1.67))
      if buckling_fs < req_bfs:
        hard_failures.append(
            f"{eid}: Euler buckling FS={buckling_fs:.3f} < required {req_bfs:.2f} "
            f"(P={abs(axial_force):.4g}, Pcr={p_cr:.4g})"
        )

    # AISC 360-22 H1-1 interaction check if Pc/Mc or fy_stress provided
    dcr = 0.0
    if "Pc" in el or "Mc" in el:
      pc = _as_float(el.get("Pc", math.inf))
      mc = _as_float(el.get("Mc", math.inf))
      pr_ratio = abs(axial_force) / pc if pc > 0 and math.isfinite(pc) else 0.0
      mr_ratio = max_moment / mc if mc > 0 and math.isfinite(mc) else 0.0
      if pr_ratio >= 0.2:
        dcr = pr_ratio + (8.0 / 9.0) * mr_ratio
      else:
        dcr = 0.5 * pr_ratio + mr_ratio
    elif "fy_stress" in el:
      fy_s = _as_float(el["fy_stress"])
      if fy_s <= 0.0:
        hard_failures.append(f"{eid}: invalid fy_stress {fy_s}")
      else:
        s_sec = _as_float(el.get("S", 0.0))
        sigma_comb = abs(axial_stress) + (max_moment / s_sec if s_sec > 0.0 else 0.0)
        dcr = sigma_comb / fy_s

    max_dcr = max(max_dcr, dcr)
    dcr_lim = _as_float(el.get("max_dcr", 1.0))
    if dcr > dcr_lim:
      hard_failures.append(f"{eid}: AISC/stress DCR={dcr:.4f} > limit {dcr_lim:.3f}")
    elif dcr > 0.95 * dcr_lim:
      warnings.append(f"{eid}: high DCR={dcr:.4f}")

    if "Vc" in el:
      vc = _as_float(el["Vc"])
      if vc > 0.0 and max_shear > vc:
        hard_failures.append(f"{eid}: shear {max_shear:.4g} > Vc {vc:.4g}")

    if mode == "frame2d" and "deflection_limit_ratio" in el:
      ratio = _as_float(el["deflection_limit_ratio"], 240.0)
      allow_d = L / ratio
      if mid_defl > allow_d:
        hard_failures.append(
            f"{eid}: midspan deflection {mid_defl:.5g} > L/{ratio:.0f} ({allow_d:.5g})"
        )

    elem_results.append({
        "id": eid,
        "length": round(L, 8),
        "axial_force": round(axial_force, 8),
        "axial_stress": round(axial_stress, 8),
        "max_shear": round(max_shear, 8),
        "max_moment": round(max_moment, 8),
        "midspan_deflection": round(mid_defl, 9),
        "dcr": round(dcr, 6),
        "euler_pcr": round(p_cr, 6) if p_cr is not None else None,
        "buckling_fs": round(buckling_fs, 6) if buckling_fs is not None else None,
    })

  # Optional lowest natural frequency via generalized eigenvalue problem on massed DOFs
  f1_hz = None
  mass_free = np.where((~fixed_mask) & (m_diag > 0.0))[0]
  if mass_free.size > 0:
    # Static condensation of massless free DOFs if present
    other_free = np.where((~fixed_mask) & (m_diag <= 0.0))[0]
    k_mm = k_glob[np.ix_(mass_free, mass_free)]
    if other_free.size > 0:
      k_mo = k_glob[np.ix_(mass_free, other_free)]
      k_oo = k_glob[np.ix_(other_free, other_free)]
      k_cond = k_mm - k_mo @ linalg.solve(k_oo, k_mo.T, assume_a="sym")
    else:
      k_cond = k_mm
    m_mat = np.diag(m_diag[mass_free])
    eigvals = linalg.eigvalsh(k_cond, m_mat)
    pos_eigs = eigvals[eigvals > 0.0]
    if pos_eigs.size > 0:
      f1_hz = float(math.sqrt(float(pos_eigs[0])) / (2.0 * math.pi))
      if "min_natural_freq_hz" in payload:
        f_req = _as_float(payload["min_natural_freq_hz"])
        if f1_hz < f_req:
          hard_failures.append(f"fundamental frequency {f1_hz:.3f} Hz < required {f_req:.3f} Hz")

  return {
      "discipline": "structural",
      "solver": "direct_stiffness_fea",
      "mode": mode,
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "condition_number": cond_num,
      "equilibrium_residual": rel_eq_res,
      "max_nodal_displacement": round(max_disp_mag, 7),
      "max_dcr": round(max_dcr, 5),
      "min_buckling_fs": round(min_buckling_fs, 4) if math.isfinite(min_buckling_fs) else None,
      "fundamental_freq_hz": round(f1_hz, 4) if f1_hz is not None else None,
      "displacements": {
          str(nodes[i]["id"]): [round(float(u_glob[i * dof_per_node + d]), 8) for d in range(dof_per_node)]
          for i in range(n_nodes)
      },
      "reactions": {
          str(nodes[i]["id"]): [round(float(reactions[i * dof_per_node + d]), 6) for d in range(dof_per_node)]
          for i in range(n_nodes)
          if any(fixed_mask[i * dof_per_node : (i + 1) * dof_per_node])
      },
      "elements": elem_results,
      "hard_failures": hard_failures,
      "warnings": warnings,
  }


# ---------------------------------------------------------------------------
# 2. ELECTRICAL DC / AC COMPLEX-PHASOR MNA & SHORT-CIRCUIT SOLVER
# ---------------------------------------------------------------------------

def solve_circuit_mna(payload: dict[str, Any]) -> dict[str, Any]:
  """Solves linear DC or steady-state AC phasor circuits via Modified Nodal Analysis.

  Ground node must be named "0" or "GND" (reference 0 V).
  Payload schema:
    freq_hz?: float (0.0 for DC, 60.0 for AC)
    components: [
      {"id": "R1", "type": "R"|"L"|"C"|"Z"|"V"|"I", "n1": "bus1", "n2": "0",
       "value"?: float, "r"?: float, "x"?: float, "phase_deg"?: 0.0,
       "i_rated_a"?: float, "p_rated_w"?: float}
    ]
    bus_checks?: [{"bus": "bus2", "v_nom": 480.0, "max_vd_pct": 3.0,
                   "aic_rating_ka"?: float, "phases"?: 1}]
  """
  hard_failures: list[str] = []
  warnings: list[str] = []
  freq_hz = _as_float(payload.get("freq_hz", 0.0))
  omega = 2.0 * math.pi * freq_hz
  comps = payload.get("components") or []
  if not comps:
    return {"passed": False, "G": 0, "error": "circuit requires >= 1 component"}

  gnd_names = {"0", "gnd", "ground"}

  def norm_node(name: Any) -> str:
    s = str(name).strip()
    return "0" if s.lower() in gnd_names else s

  node_set: set[str] = set()
  v_sources: list[dict[str, Any]] = []
  for c in comps:
    n1, n2 = norm_node(c["n1"]), norm_node(c["n2"])
    if n1 != "0":
      node_set.add(n1)
    if n2 != "0":
      node_set.add(n2)
    if str(c["type"]).upper() == "V":
      v_sources.append(c)

  nodes = sorted(node_set)
  n_map = {name: i for i, name in enumerate(nodes)}
  n_nodes = len(nodes)
  n_vs = len(v_sources)
  dim = n_nodes + n_vs
  if dim == 0:
    return {"passed": False, "G": 0, "hard_failures": ["circuit has no non-ground nodes"]}

  def build_mna(active_sources: bool = True) -> tuple[np.ndarray, np.ndarray, list[tuple[dict[str, Any], complex]]]:
    a_mat = np.zeros((dim, dim), dtype=np.complex128)
    z_vec = np.zeros(dim, dtype=np.complex128)
    branch_impedances: list[tuple[dict[str, Any], complex]] = []
    vs_idx = 0
    for c in comps:
      ctype = str(c["type"]).upper()
      n1, n2 = norm_node(c["n1"]), norm_node(c["n2"])
      i1 = n_map.get(n1, -1)
      i2 = n_map.get(n2, -1)
      if ctype in ("R", "L", "C", "Z"):
        if ctype == "R":
          r_val = _as_float(c.get("value", c.get("r", 0.0)))
          if r_val <= 0.0:
            raise ValueError(f"{c.get('id')}: resistance must be > 0")
          z_imp = complex(r_val, 0.0)
        elif ctype == "L":
          l_val = _as_float(c.get("value", 0.0))
          z_imp = complex(1e-9, omega * l_val) if omega > 0 else complex(1e-9, 0.0)
        elif ctype == "C":
          c_val = _as_float(c.get("value", 0.0))
          if omega <= 0.0:
            z_imp = complex(1e12, 0.0)  # DC open circuit
          else:
            z_imp = complex(0.0, -1.0 / (omega * c_val))
        else:
          r_val = _as_float(c.get("r", 0.0))
          x_val = _as_float(c.get("x", 0.0))
          z_imp = complex(r_val, x_val)
          if abs(z_imp) <= 1e-15:
            raise ValueError(f"{c.get('id')}: impedance magnitude must be > 0")
        y_adm = 1.0 / z_imp
        if i1 >= 0:
          a_mat[i1, i1] += y_adm
        if i2 >= 0:
          a_mat[i2, i2] += y_adm
        if i1 >= 0 and i2 >= 0:
          a_mat[i1, i2] -= y_adm
          a_mat[i2, i1] -= y_adm
        branch_impedances.append((c, z_imp))
      elif ctype == "I":
        if active_sources:
          mag = _as_float(c.get("value", 0.0))
          ph = math.radians(_as_float(c.get("phase_deg", 0.0)))
          i_ph = mag * complex(math.cos(ph), math.sin(ph))
          # Current flows from n1 to n2
          if i1 >= 0:
            z_vec[i1] -= i_ph
          if i2 >= 0:
            z_vec[i2] += i_ph
      elif ctype == "V":
        row = n_nodes + vs_idx
        if i1 >= 0:
          a_mat[i1, row] += 1.0
          a_mat[row, i1] += 1.0
        if i2 >= 0:
          a_mat[i2, row] -= 1.0
          a_mat[row, i2] -= 1.0
        if active_sources:
          mag = _as_float(c.get("value", 0.0))
          ph = math.radians(_as_float(c.get("phase_deg", 0.0)))
          z_vec[row] = mag * complex(math.cos(ph), math.sin(ph))
        vs_idx += 1
      else:
        raise ValueError(f"unsupported component type {ctype!r}")
    return a_mat, z_vec, branch_impedances

  try:
    a_mat, z_vec, branch_impedances = build_mna(active_sources=True)
    cond_mna = float(np.linalg.cond(a_mat))
    if not math.isfinite(cond_mna) or cond_mna > 1e13:
      hard_failures.append(f"singular/floating circuit topology (cond={cond_mna:.3e})")
      return {"passed": False, "G": 0, "hard_failures": hard_failures}
    sol = linalg.solve(a_mat, z_vec)
  except Exception as exc:
    hard_failures.append(f"MNA solve failed: {exc}")
    return {"passed": False, "G": 0, "hard_failures": hard_failures}

  v_nodes = {name: sol[i] for name, i in n_map.items()}
  v_nodes["0"] = 0.0 + 0.0j
  vs_currents = {str(v_sources[k].get("id", f"V{k+1}")): sol[n_nodes + k] for k in range(n_vs)}

  # Verify KCL residual directly from matrix residual
  kcl_res = float(np.linalg.norm(a_mat @ sol - z_vec, ord=np.inf))
  scale = max(float(np.linalg.norm(z_vec, ord=np.inf)), 1.0)
  if kcl_res / scale > 1e-8:
    hard_failures.append(f"KCL conservation residual {kcl_res/scale:.3e} > 1e-8")

  branches_out: list[dict[str, Any]] = []
  total_real_power = 0.0
  total_reactive_power = 0.0
  for c, z_imp in branch_impedances:
    cid = str(c.get("id", "branch"))
    n1, n2 = norm_node(c["n1"]), norm_node(c["n2"])
    v_diff = v_nodes[n1] - v_nodes[n2]
    i_br = v_diff / z_imp
    s_cplx = v_diff * np.conj(i_br)
    p_w = float(s_cplx.real)
    q_var = float(s_cplx.imag)
    total_real_power += p_w
    total_reactive_power += q_var
    i_mag = float(abs(i_br))
    if "i_rated_a" in c:
      ir = _as_float(c["i_rated_a"])
      if i_mag > ir:
        hard_failures.append(f"{cid}: branch current {i_mag:.3f} A > rated {ir:.3f} A")
    if "p_rated_w" in c:
      pr = _as_float(c["p_rated_w"])
      if p_w > pr:
        hard_failures.append(f"{cid}: real power {p_w:.3f} W > rated {pr:.3f} W")
    branches_out.append({
        "id": cid,
        "i_mag_a": round(i_mag, 6),
        "i_phase_deg": round(math.degrees(math.atan2(i_br.imag, i_br.real)), 4),
        "p_watts": round(p_w, 6),
        "q_var": round(q_var, 6),
    })

  # Bus voltage regulation & Thevenin bolted short-circuit checks
  bus_reports: list[dict[str, Any]] = []
  a_zero, _, _ = build_mna(active_sources=False)
  for bc in payload.get("bus_checks") or []:
    bus = norm_node(bc["bus"])
    if bus not in n_map:
      hard_failures.append(f"bus check unknown node {bus!r}")
      continue
    v_mag = float(abs(v_nodes[bus]))
    rep: dict[str, Any] = {
        "bus": bus,
        "v_mag": round(v_mag, 6),
        "v_phase_deg": round(math.degrees(math.atan2(v_nodes[bus].imag, v_nodes[bus].real)), 4),
    }
    if "v_nom" in bc:
      v_nom = _as_float(bc["v_nom"])
      vd_pct = 100.0 * abs(v_nom - v_mag) / max(v_nom, 1e-12)
      rep["vd_pct"] = round(vd_pct, 4)
      lim_vd = _as_float(bc.get("max_vd_pct", 3.0))
      if vd_pct > lim_vd:
        hard_failures.append(f"bus {bus}: voltage deviation {vd_pct:.3f}% > limit {lim_vd:.2f}%")
    if "aic_rating_ka" in bc:
      # Inject 1 A test current into bus with independent sources zeroed -> Z_th = V_test / 1 A
      e_inj = np.zeros(dim, dtype=np.complex128)
      e_inj[n_map[bus]] = 1.0 + 0.0j
      v_test = linalg.solve(a_zero, e_inj)
      z_th = v_test[n_map[bus]]
      if abs(z_th) <= 1e-12:
        i_sc_ka = math.inf
      else:
        i_sc_ka = float(abs(v_nodes[bus] / z_th)) / 1000.0
      rep["z_th_ohm"] = [round(float(z_th.real), 6), round(float(z_th.imag), 6)]
      rep["bolted_scc_ka"] = round(i_sc_ka, 4) if math.isfinite(i_sc_ka) else None
      aic = _as_float(bc["aic_rating_ka"])
      if i_sc_ka > aic:
        hard_failures.append(f"bus {bus}: bolted SCC {i_sc_ka:.3f} kA > AIC rating {aic:.2f} kA")
    bus_reports.append(rep)

  return {
      "discipline": "electrical",
      "solver": "modified_nodal_analysis",
      "freq_hz": freq_hz,
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "kcl_residual": kcl_res / scale,
      "node_voltages": {
          k: {
              "mag": round(float(abs(v)), 6),
              "phase_deg": round(math.degrees(math.atan2(v.imag, v.real)), 4),
          }
          for k, v in v_nodes.items()
          if k != "0"
      },
      "voltage_source_currents_a": {
          k: round(float(abs(v)), 6) for k, v in vs_currents.items()
      },
      "branches": branches_out,
      "bus_checks": bus_reports,
      "total_real_power_w": round(total_real_power, 6),
      "total_reactive_power_var": round(total_reactive_power, 6),
      "hard_failures": hard_failures,
      "warnings": warnings,
  }


# ---------------------------------------------------------------------------
# 3. FLUID MECHANICS, PIPE NETWORK (COLEBROOK / NEWTON) & THERMODYNAMICS
# ---------------------------------------------------------------------------

def colebrook_friction(reynolds: float, rel_roughness: float) -> float:
  """Exact Darcy-Weisbach friction factor via laminar / Colebrook-White Brent solve."""
  if reynolds <= 0.0:
    return 0.0
  if reynolds < 2300.0:
    return 64.0 / reynolds
  eps_d = max(rel_roughness, 0.0)

  def _turb(re_val: float) -> float:
    def f_eq(inv_sqrt_f: float) -> float:
      return inv_sqrt_f + 2.0 * math.log10(eps_d / 3.7 + 2.51 * inv_sqrt_f / re_val)
    inv_root = optimize.brentq(f_eq, 0.5, 50.0, xtol=1e-12)
    return 1.0 / (inv_root * inv_root)

  if reynolds >= 4000.0:
    return _turb(reynolds)
  # Smooth cubic blend in transition zone [2300, 4000]
  f_lam = 64.0 / 2300.0
  f_turb = _turb(4000.0)
  t = (reynolds - 2300.0) / 1700.0
  w = t * t * (3.0 - 2.0 * t)
  return (1.0 - w) * f_lam + w * f_turb


def solve_fluid_thermal(payload: dict[str, Any]) -> dict[str, Any]:
  """Verifies pipe networks (mass + Colebrook head-loss), heat exchangers, and gas flow.

  Optional sections in `payload`:
    pipe_network: {
      rho_kg_m3?: 998.2, mu_pa_s?: 1.002e-3, g?: 9.80665,
      nodes: [{"id": "R1", "fixed_head_m"?: 30.0, "demand_m3s"?: 0.0,
               "elevation_m"?: 0.0, "min_pressure_kpa"?: 100.0}],
      pipes: [{"id": "P1", "n1": "R1", "n2": "J1", "length_m": 100.0,
               "diameter_m": 0.15, "roughness_m"?: 4.5e-5, "k_minor"?: 0.0,
               "max_velocity_ms"?: 3.0}]
    }
    heat_exchangers: [{
      id?: "HX1", config: "counterflow"|"parallel",
      m_hot_kgs, cp_hot_jk, t_hot_in_c, t_hot_out_c,
      m_cold_kgs, cp_cold_jk, t_cold_in_c, t_cold_out_c,
      ua_w_k?: float, rel_tol?: 0.02
    }]
    compressible: [{
      id?: "Nozzle1", gamma?: 1.4, R_j_kgk?: 287.05,
      T_static_k, P_static_pa, velocity_ms,
      T0_reported_k?: float, P0_reported_pa?: float, max_mach?: float
    }]
  """
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}

  net = payload.get("pipe_network")
  if isinstance(net, dict):
    rho = _as_float(net.get("rho_kg_m3", 998.2))
    mu = _as_float(net.get("mu_pa_s", 1.002e-3))
    g = _as_float(net.get("g", 9.80665))
    nodes = net.get("nodes") or []
    pipes = net.get("pipes") or []
    n_idx = {str(n["id"]): i for i, n in enumerate(nodes)}
    fixed_heads: dict[int, float] = {}
    free_nodes: list[int] = []
    demands = np.zeros(len(nodes), dtype=np.float64)
    for i, n in enumerate(nodes):
      if "fixed_head_m" in n and n["fixed_head_m"] is not None:
        fixed_heads[i] = _as_float(n["fixed_head_m"])
      else:
        free_nodes.append(i)
      demands[i] = _as_float(n.get("demand_m3s", 0.0))

    if not fixed_heads:
      hard_failures.append("pipe_network requires at least one fixed-head reservoir node")
    elif free_nodes:
      free_pos = {ni: k for k, ni in enumerate(free_nodes)}
      mean_h = float(np.mean(list(fixed_heads.values())))
      h_free = np.full(len(free_nodes), mean_h - 1.0, dtype=np.float64)

      def pipe_flow_and_deriv(dh: float, p: dict[str, Any]) -> tuple[float, float, float, float]:
        L = _as_float(p["length_m"])
        D = _as_float(p["diameter_m"])
        eps = _as_float(p.get("roughness_m", 4.5e-5))
        km = _as_float(p.get("k_minor", 0.0))
        area = 0.25 * math.pi * D * D
        abs_dh = abs(dh)
        # Exact Hagen-Poiseuille linear slope for laminar / near-zero head difference
        k_lam = (128.0 * mu * L) / (math.pi * rho * g * (D ** 4))
        q_lam = abs_dh / max(k_lam, 1e-15)
        re_lam = rho * (q_lam / area) * D / mu
        if abs_dh < 1e-10 or re_lam <= 2100.0:
          q_signed = math.copysign(q_lam, dh)
          dq_ddh = 1.0 / max(k_lam, 1e-15)
          f_lam = 64.0 / max(re_lam, 1.0)
          return q_signed, dq_ddh, f_lam, q_lam / area

        # Exact implicit solve for Q satisfying (f(Re(Q)) L/D + km) Q^2 / (2 g A^2) = |dh|
        def head_err(q_val: float) -> float:
          vel = q_val / area
          re = rho * vel * D / mu
          f_val = colebrook_friction(re, eps / D)
          return (f_val * (L / D) + km) * (vel * vel) / (2.0 * g) - abs_dh

        # Bracket strictly: lower bound q_lo -> head_err < 0, upper bound q_hi -> head_err > 0
        q_est = math.sqrt(abs_dh / max((0.02 * (L / D) + km) / (2.0 * g * area * area), 1e-18))
        q_lo = min(q_lam * 0.2, q_est * 0.1)
        q_hi = max(q_lam * 2.0, q_est * 4.0)
        while head_err(q_lo) > 0.0 and q_lo > 1e-14:
          q_lo *= 0.25
        while head_err(q_hi) < 0.0:
          q_hi *= 2.0
        q_mag = float(optimize.brentq(head_err, q_lo, q_hi, xtol=1e-13, rtol=1e-12))
        vel = q_mag / area
        re = rho * vel * D / mu
        f_val = colebrook_friction(re, eps / D)
        # Smooth numerical secant/exact derivative dQ/d(dh)
        eps_dh = max(1e-7 * abs_dh, 1e-10)
        dq_ddh = 0.5 * q_mag / max(abs_dh, 1e-12)
        if re < 4200.0:
          # Finite-difference local slope across laminar-turbulent transition for exact Newton step
          q_hi_d = float(optimize.brentq(
              lambda qv: head_err(qv) - eps_dh, q_mag * 0.5, q_hi * 1.5, xtol=1e-13
          ))
          dq_ddh = max((q_hi_d - q_mag) / eps_dh, 1e-12)
        return math.copysign(q_mag, dh), dq_ddh, f_val, vel

      def eval_network(h_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        heads = np.zeros(len(nodes), dtype=np.float64)
        for ni, hv in fixed_heads.items():
          heads[ni] = hv
        for k, ni in enumerate(free_nodes):
          heads[ni] = h_vec[k]
        res = np.array([demands[ni] for ni in free_nodes], dtype=np.float64)
        jac = np.zeros((len(free_nodes), len(free_nodes)), dtype=np.float64)
        for p in pipes:
          i1, i2 = n_idx[str(p["n1"])], n_idx[str(p["n2"])]
          q_12, dq, _, _ = pipe_flow_and_deriv(heads[i1] - heads[i2], p)
          if i1 in free_pos:
            k1 = free_pos[i1]
            res[k1] += q_12
            jac[k1, k1] += dq
            if i2 in free_pos:
              jac[k1, free_pos[i2]] -= dq
          if i2 in free_pos:
            k2 = free_pos[i2]
            res[k2] -= q_12
            jac[k2, k2] += dq
            if i1 in free_pos:
              jac[k2, free_pos[i1]] -= dq
        return res, jac

      # Damped Newton-Raphson with Armijo backtracking line search on ||res||_2
      converged = False
      max_mass_err = math.inf
      for _ in range(80):
        res, jac = eval_network(h_free)
        max_mass_err = float(np.linalg.norm(res, ord=np.inf))
        if max_mass_err < 1e-10:
          converged = True
          break
        norm_cur = float(np.linalg.norm(res))
        try:
          step = linalg.solve(jac + 1e-12 * np.eye(len(free_nodes)), -res)
        except Exception:
          break
        step_norm = float(np.linalg.norm(step, ord=np.inf))
        alpha = 1.0 if step_norm <= 20.0 else 20.0 / step_norm
        accepted = False
        for _ls in range(12):
          cand = h_free + alpha * step
          res_c, _ = eval_network(cand)
          if float(np.linalg.norm(res_c)) < norm_cur * (1.0 - 1e-4 * alpha) or float(np.linalg.norm(res_c, ord=np.inf)) < 1e-10:
            h_free = cand
            accepted = True
            break
          alpha *= 0.5
        if not accepted:
          h_free = h_free + alpha * step

      if not converged:
        hard_failures.append(f"pipe_network Newton-Raphson failed to converge (mass_err={max_mass_err:.3e})")
      else:
        heads = np.zeros(len(nodes), dtype=np.float64)
        for ni, hv in fixed_heads.items():
          heads[ni] = hv
        for k, ni in enumerate(free_nodes):
          heads[ni] = h_free[k]
        pipe_out = []
        for p in pipes:
          pid = str(p.get("id", "pipe"))
          i1, i2 = n_idx[str(p["n1"])], n_idx[str(p["n2"])]
          dh = float(heads[i1] - heads[i2])
          q_12, _, f_val, vel = pipe_flow_and_deriv(dh, p)
          if "max_velocity_ms" in p and vel > _as_float(p["max_velocity_ms"]):
            hard_failures.append(
                f"{pid}: velocity {vel:.3f} m/s > max {_as_float(p['max_velocity_ms']):.3f} m/s"
            )
          pipe_out.append({
              "id": pid,
              "flow_m3s": round(q_12, 7),
              "velocity_ms": round(vel, 4),
              "friction_f": round(f_val, 6),
              "head_loss_m": round(abs(dh), 5),
          })
        node_out = {}
        for i, n in enumerate(nodes):
          nid = str(n["id"])
          elev = _as_float(n.get("elevation_m", 0.0))
          p_kpa = rho * g * (float(heads[i]) - elev) / 1000.0
          node_out[nid] = {"head_m": round(float(heads[i]), 5), "pressure_kpa": round(p_kpa, 3)}
          if "min_pressure_kpa" in n and p_kpa < _as_float(n["min_pressure_kpa"]):
            hard_failures.append(
                f"node {nid}: pressure {p_kpa:.2f} kPa < min {_as_float(n['min_pressure_kpa']):.2f} kPa"
            )
        metrics["pipe_network"] = {
            "mass_residual_m3s": max_mass_err,
            "nodes": node_out,
            "pipes": pipe_out,
        }

  # Heat exchangers (1st Law energy balance + 2nd Law temperature-cross + LMTD/UA)
  hx_reports = []
  for idx, hx in enumerate(payload.get("heat_exchangers") or []):
    hid = str(hx.get("id") or f"HX{idx+1}")
    cfg = str(hx.get("config", "counterflow")).lower()
    mh, cph = _as_float(hx["m_hot_kgs"]), _as_float(hx["cp_hot_jk"])
    mc, cpc = _as_float(hx["m_cold_kgs"]), _as_float(hx["cp_cold_jk"])
    thi, tho = _as_float(hx["t_hot_in_c"]), _as_float(hx["t_hot_out_c"])
    tci, tco = _as_float(hx["t_cold_in_c"]), _as_float(hx["t_cold_out_c"])
    q_hot = mh * cph * (thi - tho)
    q_cold = mc * cpc * (tco - tci)
    tol = _as_float(hx.get("rel_tol", 0.02))
    if q_hot <= 0.0 or q_cold <= 0.0:
      hard_failures.append(f"{hid}: non-physical heat transfer direction (Q_hot={q_hot:.2f}, Q_cold={q_cold:.2f})")
      continue
    rel_eb = abs(q_hot - q_cold) / max(abs(q_hot), abs(q_cold), 1e-9)
    if rel_eb > tol:
      hard_failures.append(f"{hid}: 1st-Law heat imbalance {rel_eb:.2%} > {tol:.2%}")
    if cfg == "counterflow":
      dt1, dt2 = thi - tco, tho - tci
    else:
      dt1, dt2 = thi - tci, tho - tco
    if dt1 <= 0.0 or dt2 <= 0.0:
      hard_failures.append(f"{hid}: 2nd-Law temperature-cross violation (dt1={dt1:.2f} K, dt2={dt2:.2f} K)")
      continue
    lmtd = dt1 if abs(dt1 - dt2) < 1e-9 else (dt1 - dt2) / math.log(dt1 / dt2)
    # Entropy generation rate: S_gen = C_h ln(T_ho/T_hi) + C_c ln(T_co/T_ci) >= 0
    s_gen = (
        mh * cph * math.log((tho + 273.15) / (thi + 273.15))
        + mc * cpc * math.log((tco + 273.15) / (tci + 273.15))
    )
    if s_gen < -1e-6:
      hard_failures.append(f"{hid}: 2nd-Law violation (S_gen={s_gen:.4f} W/K < 0)")
    ua_req = 0.5 * (q_hot + q_cold) / lmtd
    if "ua_w_k" in hx:
      ua_prov = _as_float(hx["ua_w_k"])
      if ua_prov < ua_req * (1.0 - tol):
        hard_failures.append(f"{hid}: provided UA={ua_prov:.2f} W/K < required {ua_req:.2f} W/K")
    c_min = min(mh * cph, mc * cpc)
    q_max = c_min * (thi - tci)
    eps_eff = 0.5 * (q_hot + q_cold) / max(q_max, 1e-12)
    if eps_eff > 1.0 + 1e-6:
      hard_failures.append(f"{hid}: effectiveness {eps_eff:.4f} > 1.0 (impossible)")
    hx_reports.append({
        "id": hid,
        "q_avg_w": round(0.5 * (q_hot + q_cold), 3),
        "lmtd_k": round(lmtd, 4),
        "ua_required_w_k": round(ua_req, 4),
        "effectiveness": round(eps_eff, 4),
        "s_gen_w_k": round(s_gen, 5),
    })
  if hx_reports:
    metrics["heat_exchangers"] = hx_reports

  # Compressible isentropic flow verification
  comp_reports = []
  for idx, cf in enumerate(payload.get("compressible") or []):
    cid = str(cf.get("id") or f"Gas{idx+1}")
    gam = _as_float(cf.get("gamma", 1.4))
    r_gas = _as_float(cf.get("R_j_kgk", 287.05))
    t_s = _as_float(cf["T_static_k"])
    p_s = _as_float(cf["P_static_pa"])
    vel = _as_float(cf["velocity_ms"])
    if t_s <= 0.0 or p_s <= 0.0:
      hard_failures.append(f"{cid}: non-positive static T or P")
      continue
    a_sound = math.sqrt(gam * r_gas * t_s)
    mach = abs(vel) / a_sound
    t0 = t_s * (1.0 + 0.5 * (gam - 1.0) * mach * mach)
    p0 = p_s * ((t0 / t_s) ** (gam / (gam - 1.0)))
    tol = _as_float(cf.get("rel_tol", 0.01))
    if "T0_reported_k" in cf:
      t0_rep = _as_float(cf["T0_reported_k"])
      if abs(t0_rep - t0) / t0 > tol:
        hard_failures.append(f"{cid}: T0 reported {t0_rep:.2f} K != isentropic {t0:.2f} K")
    if "P0_reported_pa" in cf:
      p0_rep = _as_float(cf["P0_reported_pa"])
      if abs(p0_rep - p0) / p0 > tol:
        hard_failures.append(f"{cid}: P0 reported {p0_rep:.1f} Pa != isentropic {p0:.1f} Pa")
    if "max_mach" in cf and mach > _as_float(cf["max_mach"]):
      hard_failures.append(f"{cid}: Mach {mach:.3f} > max {_as_float(cf['max_mach']):.3f}")
    comp_reports.append({
        "id": cid,
        "mach": round(mach, 5),
        "T0_k": round(t0, 3),
        "P0_pa": round(p0, 2),
    })
  if comp_reports:
    metrics["compressible"] = comp_reports

  return {
      "discipline": "mechanical",
      "solver": "fluid_thermal_conservation",
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "metrics": metrics,
      "hard_failures": hard_failures,
      "warnings": warnings,
  }


# ---------------------------------------------------------------------------
# 4. CIVIL / GEOTECHNICAL BEARING, RETAINING WALL, BISHOP SLOPE & MANNING DEPTH
# ---------------------------------------------------------------------------

def solve_geotech_hydro(payload: dict[str, Any]) -> dict[str, Any]:
  """Deterministic geotechnical & hydraulic engineering solver.

  Supports:
    bearing_footings: [{id, B, L, D_f, c, phi_deg, gamma, q_applied,
                        e_B?: 0.0, fs_required?: 3.0}]
    retaining_walls: [{id, H, B, gamma_backfill, phi_deg, mu_base,
                       W_wall, x_cg_from_toe, q_allow,
                       fs_overturning_req?: 2.0, fs_sliding_req?: 1.5}]
    bishop_slopes: [{id, slices: [{b, W, alpha_deg, c_eff, phi_deg, u?: 0.0}],
                     fs_required?: 1.5}]
    open_channels: [{id, Q_design, b, z, S, n, bank_depth, min_freeboard?: 0.3,
                     units?: "si"|"us"}]
  """
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}

  # A. Meyerhof / Vesic Bearing Capacity
  bearing_out = []
  for idx, f in enumerate(payload.get("bearing_footings") or []):
    fid = str(f.get("id") or f"F{idx+1}")
    B = _as_float(f["B"])
    L = _as_float(f.get("L", B))
    Df = _as_float(f.get("D_f", 0.0))
    c_coh = _as_float(f.get("c", 0.0))
    phi = math.radians(_as_float(f.get("phi_deg", 0.0)))
    gamma = _as_float(f["gamma"])
    q_app = _as_float(f["q_applied"])
    e_b = _as_float(f.get("e_B", 0.0))
    B_eff = B - 2.0 * abs(e_b)
    if B_eff <= 0.0 or q_app <= 0.0:
      hard_failures.append(f"{fid}: invalid effective width B'={B_eff:.3f} or q_applied")
      continue
    if phi < 1e-8:
      nq, nc, ng = 1.0, 2.0 + math.pi, 0.0
    else:
      nq = math.exp(math.pi * math.tan(phi)) * (math.tan(math.pi / 4.0 + 0.5 * phi) ** 2)
      nc = (nq - 1.0) / math.tan(phi)
      ng = 2.0 * (nq + 1.0) * math.tan(phi)  # Vesic
    sc = 1.0 + (B_eff / L) * (nq / max(nc, 1e-9))
    sq = 1.0 + (B_eff / L) * math.tan(phi)
    sg = max(0.6, 1.0 - 0.4 * (B_eff / L))
    q_over = gamma * Df
    q_ult = c_coh * nc * sc + q_over * nq * sq + 0.5 * gamma * B_eff * ng * sg
    fs = q_ult / q_app
    fs_req = _as_float(f.get("fs_required", 3.0))
    if fs < fs_req:
      hard_failures.append(f"{fid}: Vesic bearing FS={fs:.3f} < required {fs_req:.2f} (q_ult={q_ult:.2f})")
    bearing_out.append({"id": fid, "q_ult": round(q_ult, 4), "fs": round(fs, 4)})
  if bearing_out:
    metrics["bearing_footings"] = bearing_out

  # B. Rankine Retaining Wall Overturning / Sliding / Middle-Third Kern / Bearing
  wall_out = []
  for idx, w in enumerate(payload.get("retaining_walls") or []):
    wid = str(w.get("id") or f"Wall{idx+1}")
    H = _as_float(w["H"])
    B = _as_float(w["B"])
    gam = _as_float(w["gamma_backfill"])
    phi = math.radians(_as_float(w["phi_deg"]))
    mu = _as_float(w["mu_base"])
    W_tot = _as_float(w["W_wall"])
    x_cg = _as_float(w["x_cg_from_toe"])
    q_allow = _as_float(w["q_allow"])
    ka = math.tan(math.pi / 4.0 - 0.5 * phi) ** 2
    pa = 0.5 * ka * gam * H * H
    m_over = pa * (H / 3.0)
    m_res = W_tot * x_cg
    fs_ot = m_res / max(m_over, 1e-12)
    fs_sl = (mu * W_tot) / max(pa, 1e-12)
    x_res = (m_res - m_over) / max(W_tot, 1e-12)
    ecc = 0.5 * B - x_res
    q_toe = (W_tot / B) * (1.0 + 6.0 * ecc / B)
    if fs_ot < _as_float(w.get("fs_overturning_req", 2.0)):
      hard_failures.append(f"{wid}: overturning FS={fs_ot:.3f} < required")
    if fs_sl < _as_float(w.get("fs_sliding_req", 1.5)):
      hard_failures.append(f"{wid}: sliding FS={fs_sl:.3f} < required")
    if abs(ecc) > B / 6.0:
      hard_failures.append(f"{wid}: resultant outside middle-third kern (|e|={abs(ecc):.3f} > B/6={B/6.0:.3f})")
    if q_toe > q_allow:
      hard_failures.append(f"{wid}: toe bearing pressure {q_toe:.2f} > q_allow {q_allow:.2f}")
    wall_out.append({
        "id": wid, "Ka": round(ka, 4), "Pa": round(pa, 3),
        "fs_overturning": round(fs_ot, 4), "fs_sliding": round(fs_sl, 4),
        "eccentricity": round(ecc, 4), "q_toe": round(q_toe, 3),
    })
  if wall_out:
    metrics["retaining_walls"] = wall_out

  # C. Bishop Simplified Circular Slope Stability
  slope_out = []
  for idx, sl in enumerate(payload.get("bishop_slopes") or []):
    sid = str(sl.get("id") or f"Slope{idx+1}")
    slices = sl.get("slices") or []
    denom = sum(
        _as_float(s["W"]) * math.sin(math.radians(_as_float(s["alpha_deg"])))
        for s in slices
    )
    if denom <= 1e-12:
      hard_failures.append(f"{sid}: non-positive driving moment sum(W sin alpha)={denom:.4g}")
      continue

    def bishop_f(fs_val: float) -> float:
      num = 0.0
      for s in slices:
        b_i = _as_float(s["b"])
        w_i = _as_float(s["W"])
        al = math.radians(_as_float(s["alpha_deg"]))
        c_i = _as_float(s["c_eff"])
        tphi = math.tan(math.radians(_as_float(s["phi_deg"])))
        u_i = _as_float(s.get("u", 0.0))
        m_al = math.cos(al) + (math.sin(al) * tphi) / fs_val
        if m_al <= 0.05:
          m_al = 0.05
        num += (c_i * b_i + max(0.0, w_i - u_i * b_i) * tphi) / m_al
      return num / denom - fs_val

    try:
      fs_sol = float(optimize.brentq(bishop_f, 0.1, 20.0, xtol=1e-9))
    except ValueError:
      hard_failures.append(f"{sid}: Bishop FS bracket failed (unstable slope)")
      continue
    fs_req = _as_float(sl.get("fs_required", 1.5))
    if fs_sol < fs_req:
      hard_failures.append(f"{sid}: Bishop FS={fs_sol:.4f} < required {fs_req:.2f}")
    slope_out.append({"id": sid, "bishop_fs": round(fs_sol, 4)})
  if slope_out:
    metrics["bishop_slopes"] = slope_out

  # D. Manning Normal Depth & Critical Depth Open-Channel Solver
  ch_out = []
  for idx, ch in enumerate(payload.get("open_channels") or []):
    cid = str(ch.get("id") or f"CH{idx+1}")
    q_des = _as_float(ch["Q_design"])
    b = _as_float(ch["b"])
    z = _as_float(ch.get("z", 0.0))
    slope = _as_float(ch["S"])
    n_man = _as_float(ch["n"])
    bank_d = _as_float(ch["bank_depth"])
    si = str(ch.get("units", "si")).lower() == "si"
    k_m = 1.0 if si else 1.486
    g_acc = 9.80665 if si else 32.174

    def q_of_y(y: float) -> float:
      a = (b + z * y) * y
      p = b + 2.0 * y * math.sqrt(1.0 + z * z)
      return (k_m / n_man) * a * ((a / p) ** (2.0 / 3.0)) * math.sqrt(slope)

    def fr_sq_minus_1(y: float) -> float:
      a = (b + z * y) * y
      top_w = b + 2.0 * z * y
      return (q_des * q_des * top_w) / (g_acc * (a ** 3)) - 1.0

    try:
      y_norm = float(optimize.brentq(lambda y: q_of_y(y) - q_des, 1e-5, max(50.0, 10.0 * bank_d), xtol=1e-9))
      y_crit = float(optimize.brentq(fr_sq_minus_1, 1e-5, max(50.0, 10.0 * bank_d), xtol=1e-9))
    except ValueError as exc:
      hard_failures.append(f"{cid}: normal/critical depth solve failed ({exc})")
      continue
    a_n = (b + z * y_norm) * y_norm
    v_n = q_des / a_n
    top_n = b + 2.0 * z * y_norm
    froude = v_n / math.sqrt(g_acc * a_n / top_n)
    freeboard = bank_d - y_norm
    min_fb = _as_float(ch.get("min_freeboard", 0.3 if si else 1.0))
    if freeboard < min_fb:
      hard_failures.append(f"{cid}: freeboard {freeboard:.3f} < min {min_fb:.3f} (y_n={y_norm:.3f})")
    ch_out.append({
        "id": cid, "y_normal": round(y_norm, 4), "y_critical": round(y_crit, 4),
        "velocity": round(v_n, 4), "froude": round(froude, 4), "freeboard": round(freeboard, 4),
    })
  if ch_out:
    metrics["open_channels"] = ch_out

  return {
      "discipline": "civil",
      "solver": "geotech_hydro_physics",
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "metrics": metrics,
      "hard_failures": hard_failures,
      "warnings": warnings,
  }


# ---------------------------------------------------------------------------
# 5. CAD 3D ORIENTED BOUNDING BOX (SAT OBB) & GD&T TOLERANCE STACKUP VALIDATOR
# ---------------------------------------------------------------------------

def _euler_zyx_matrix(angles_deg: list[float]) -> np.ndarray:
  rx, ry, rz = [math.radians(float(a)) for a in angles_deg]
  cx, sx = math.cos(rx), math.sin(rx)
  cy, sy = math.cos(ry), math.sin(ry)
  cz, sz = math.cos(rz), math.sin(rz)
  r_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
  r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
  r_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
  return r_z @ r_y @ r_x


def _obb_sat_clearance(a: dict[str, Any], b: dict[str, Any], default_clr: float) -> tuple[bool, float]:
  """Exact 3D Separating Axis Theorem distance/clash test for two rotated OBBs.

  Returns `(violates_clearance, max_signed_separation)` where positive separation
  means disjoint along the best separating axis, and violation holds when
  `max_signed_separation < required_clearance - 1e-6`.
  """
  clr = max(_as_float(a.get("clearance"), default_clr), _as_float(b.get("clearance"), default_clr))
  ca = np.asarray(a["center"], dtype=np.float64)
  cb = np.asarray(b["center"], dtype=np.float64)
  ea = np.asarray(a["half_extents"], dtype=np.float64)
  eb = np.asarray(b["half_extents"], dtype=np.float64)
  ra = _euler_zyx_matrix(a.get("euler_deg") or [0.0, 0.0, 0.0])
  rb = _euler_zyx_matrix(b.get("euler_deg") or [0.0, 0.0, 0.0])

  axes_a = [ra[:, i] for i in range(3)]
  axes_b = [rb[:, i] for i in range(3)]
  t_vec = cb - ca

  candidates: list[np.ndarray] = list(axes_a) + list(axes_b)
  for ua in axes_a:
    for ub in axes_b:
      cr = np.cross(ua, ub)
      nrm = float(np.linalg.norm(cr))
      if nrm > 1e-9:
        candidates.append(cr / nrm)

  max_sep = -math.inf
  for axis in candidates:
    proj_dist = abs(float(np.dot(t_vec, axis)))
    rad_a = sum(ea[i] * abs(float(np.dot(axes_a[i], axis))) for i in range(3))
    rad_b = sum(eb[i] * abs(float(np.dot(axes_b[i], axis))) for i in range(3))
    sep = proj_dist - (rad_a + rad_b)
    if sep > max_sep:
      max_sep = sep

  violates = max_sep < (clr - 1e-6)
  return violates, float(max_sep)


def verify_cad_tolerances(payload: dict[str, Any]) -> dict[str, Any]:
  """Validates 3D rotated OBB clearances and GD&T worst-case/RSS/6-sigma stackups.

  Optional sections:
    obb_elements: [{"id": "Beam-1", "center": [x,y,z], "half_extents": [hx,hy,hz],
                    "euler_deg"?: [rx,ry,rz], "clearance"?: 0.05}]
    default_clearance?: float
    allowed_pairs?: [["id1", "id2"]]
    tolerance_stackups: [{
      id?: "Stack1",
      components: [{"name": "A", "nominal": 10.0, "tol": 0.05, "sign": 1.0, "cpk_input"?: 1.33}],
      lsl: float, usl: float,
      require_worst_case?: bool (default True),
      min_cpk?: float (default 1.33)
    }]
    true_positions: [{
      id?: "Hole1", dx: float, dy: float, base_tol: float,
      actual_size?: float, mmc_size?: float, feature_type?: "hole"|"shaft"
    }]
  """
  hard_failures: list[str] = []
  warnings: list[str] = []
  metrics: dict[str, Any] = {}

  obbs = payload.get("obb_elements") or []
  if obbs:
    default_clr = _as_float(payload.get("default_clearance", 0.0))
    allowed = {tuple(sorted(map(str, p))) for p in (payload.get("allowed_pairs") or [])}
    clashes = []
    min_sep_all = math.inf
    for i in range(len(obbs)):
      for j in range(i + 1, len(obbs)):
        aid, bid = str(obbs[i].get("id", i)), str(obbs[j].get("id", j))
        if tuple(sorted((aid, bid))) in allowed:
          continue
        hit, sep = _obb_sat_clearance(obbs[i], obbs[j], default_clr)
        min_sep_all = min(min_sep_all, sep)
        if hit:
          clashes.append({"a": aid, "b": bid, "separation": round(sep, 6)})
          hard_failures.append(f"3D OBB clash/clearance violation between {aid} and {bid}: sep={sep:.5f}")
    metrics["obb_clash_count"] = len(clashes)
    metrics["obb_min_separation"] = round(min_sep_all, 6) if math.isfinite(min_sep_all) else None

  stacks_out = []
  for idx, st in enumerate(payload.get("tolerance_stackups") or []):
    sid = str(st.get("id") or f"Stack{idx+1}")
    comps = st.get("components") or []
    lsl, usl = _as_float(st["lsl"]), _as_float(st["usl"])
    nom = sum(_as_float(c.get("sign", 1.0)) * _as_float(c["nominal"]) for c in comps)
    wc_tol = sum(abs(_as_float(c.get("sign", 1.0))) * abs(_as_float(c["tol"])) for c in comps)
    # Component sigma assuming 3*cpk_input*sigma = tol (default cpk_input=1.0 -> 3-sigma = tol)
    var_sum = 0.0
    for c in comps:
      s_i = abs(_as_float(c.get("sign", 1.0)))
      t_i = abs(_as_float(c["tol"]))
      cpk_in = _as_float(c.get("cpk_input", 1.0))
      sig_i = (s_i * t_i) / (3.0 * max(cpk_in, 1e-6))
      var_sum += sig_i * sig_i
    sigma_rss = math.sqrt(var_sum)
    rss_tol = 3.0 * sigma_rss
    cpk = min(usl - nom, nom - lsl) / max(3.0 * sigma_rss, 1e-12)
    wc_pass = (nom - wc_tol >= lsl - 1e-12) and (nom + wc_tol <= usl + 1e-12)
    min_cpk = _as_float(st.get("min_cpk", 1.33))
    if bool(st.get("require_worst_case", True)) and not wc_pass:
      hard_failures.append(
          f"{sid}: worst-case [{nom - wc_tol:.5g}, {nom + wc_tol:.5g}] violates [{lsl:.5g}, {usl:.5g}]"
      )
    if cpk < min_cpk:
      hard_failures.append(f"{sid}: RSS Cpk={cpk:.3f} < required {min_cpk:.2f}")
    stacks_out.append({
        "id": sid, "nominal": round(nom, 6), "wc_half_band": round(wc_tol, 6),
        "rss_3sigma": round(rss_tol, 6), "cpk": round(cpk, 4), "wc_pass": wc_pass,
    })
  if stacks_out:
    metrics["tolerance_stackups"] = stacks_out

  tp_out = []
  for idx, tp in enumerate(payload.get("true_positions") or []):
    tid = str(tp.get("id") or f"TP{idx+1}")
    dx, dy = _as_float(tp["dx"]), _as_float(tp["dy"])
    base_t = _as_float(tp["base_tol"])
    bonus = 0.0
    if "actual_size" in tp and "mmc_size" in tp:
      act, mmc = _as_float(tp["actual_size"]), _as_float(tp["mmc_size"])
      ftype = str(tp.get("feature_type", "hole")).lower()
      bonus = (act - mmc) if ftype == "hole" else (mmc - act)
      if bonus < -1e-9:
        hard_failures.append(f"{tid}: feature violates MMC size boundary (bonus={bonus:.5f})")
        bonus = 0.0
    diam_err = 2.0 * math.hypot(dx, dy)
    allow_zone = base_t + max(0.0, bonus)
    if diam_err > allow_zone + 1e-9:
      hard_failures.append(
          f"{tid}: true position error {diam_err:.5f} > allowable zone {allow_zone:.5f} (bonus={bonus:.5f})"
      )
    tp_out.append({
        "id": tid, "actual_zone": round(diam_err, 6),
        "bonus_tol": round(bonus, 6), "allowable_zone": round(allow_zone, 6),
    })
  if tp_out:
    metrics["true_positions"] = tp_out

  return {
      "discipline": "mechanical",
      "solver": "cad_obb_gdt_validator",
      "passed": not hard_failures,
      "G": 0 if hard_failures else 1,
      "metrics": metrics,
      "hard_failures": hard_failures,
      "warnings": warnings,
  }
