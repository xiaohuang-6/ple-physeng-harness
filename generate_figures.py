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

"""Generates publication-grade figures for the Kaggle Stage 1 PELE writeup.

Reads observed metrics directly from `offline_eval_results.json` (and optionally
official `runs/<run>/results.json` if supplied) to produce:
  1. `artifacts/fig1_architecture.png`      (Architecture Diagram)
  2. `artifacts/fig2_score_vs_cost.png`     (Score-vs-Cost Pareto & Ablations)
  3. `artifacts/fig3_failure_breakdown.png` (Failure Breakdown by Stage & Discipline)
  4. `artifacts/cover_pele_harness.png`     (Kaggle Writeup Media Gallery Cover)
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESULTS_FILE = REPO_ROOT / "offline_eval_results.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
) -> None:
  patch = patches.FancyBboxPatch(
      (x, y),
      w,
      h,
      boxstyle="round,pad=0.012,rounding_size=0.02",
      facecolor=fc,
      edgecolor=ec,
      linewidth=1.5,
  )
  ax.add_patch(patch)
  ax.text(
      x + w / 2,
      y + h * 0.72,
      title,
      ha="center",
      va="center",
      fontsize=9.5,
      fontweight="bold",
      color=title_color,
  )
  ax.text(
      x + w / 2,
      y + h * 0.34,
      body,
      ha="center",
      va="center",
      fontsize=7.8,
      color="#334155",
      linespacing=1.28,
  )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = "#475569",
    rad: float = 0.0,
) -> None:
  ax.annotate(
      "",
      xy=(x2, y2),
      xytext=(x1, y1),
      arrowprops={
          "arrowstyle": "-|>,head_width=0.35,head_length=0.55",
          "color": color,
          "lw": 1.4,
          "connectionstyle": f"arc3,rad={rad}",
      },
  )
  if label:
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    ax.text(
        mx,
        my + 0.018,
        label,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=color,
        bbox={"boxstyle": "round,pad=0.15", "fc": "#FFFFFF", "ec": "none", "alpha": 0.9},
    )


def build_architecture_diagram(out_path: pathlib.Path) -> None:
  fig, ax = plt.subplots(figsize=(12.5, 7.0), dpi=300)
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")

  ax.text(
      0.5,
      0.96,
      "Figure 1: Constraint-First Physical Engineering Agent Harness Architecture",
      ha="center",
      va="center",
      fontsize=13.5,
      fontweight="bold",
      color="#0F172A",
  )
  ax.text(
      0.5,
      0.922,
      "pele-physeng-harness (Apache-2.0) · Official taskbridge v1 WebSocket Protocol · Deterministic G=1 Gate",
      ha="center",
      va="center",
      fontsize=9.2,
      color="#475569",
  )

  # Left column: Task Container + Evaluator
  _box(
      ax,
      0.03,
      0.60,
      0.21,
      0.24,
      "Isolated Task Container",
      "No Internet Access\nProject CAD/IFC, Specs, CSV\nDeliverables (/app, /filesystem)\nLocal Streamable-HTTP MCP",
      fc="#F1F5F9",
      ec="#64748B",
  )
  _box(
      ax,
      0.03,
      0.28,
      0.21,
      0.20,
      "PLE Evaluator & taskbridge",
      "WebSocket Serve Protocol v1\nexec / read_file / write_file / http\nCancel Grace + Usage Telemetry\n6-Hour Per-Task Clock",
      fc="#EFF6FF",
      ec="#2563EB",
  )

  # Center: 4-Stage Harness
  outer = patches.FancyBboxPatch(
      (0.285, 0.21),
      0.44,
      0.66,
      boxstyle="round,pad=0.012,rounding_size=0.025",
      facecolor="#F8FAFC",
      edgecolor="#0F172A",
      linewidth=1.5,
      linestyle="--",
  )
  ax.add_patch(outer)
  ax.text(
      0.505,
      0.855,
      "Serve Container: PhysicalEngineeringHarness (harness.py)",
      ha="center",
      va="center",
      fontsize=9.5,
      fontweight="bold",
      color="#0F172A",
  )

  _box(
      ax,
      0.31,
      0.69,
      0.39,
      0.13,
      "Stage 1: Recon & Contract Extractor",
      "Identifies discipline, target paths, required formats (.zip/.docx/.ifc)\n& hard safety constraints (G=1) before execution",
      fc="#ECFEFF",
      ec="#0891B2",
  )
  _box(
      ax,
      0.31,
      0.50,
      0.39,
      0.14,
      "Stage 2: Budget-Aware Engineering Solver",
      "Adaptive reasoning_effort routing (low_cost / balanced / max_accuracy)\n2-stage compaction + prompt caching + MCP catalog indexing",
      fc="#EEF2FF",
      ec="#4F46E5",
  )
  _box(
      ax,
      0.31,
      0.33,
      0.39,
      0.13,
      "Stage 3: Deterministic PE Verification (pe_verify.py)",
      "Pint + SymPy dimensional checks · Structural/Civil/Elec/Mech G=1\n3D AABB MEP clash detector · Container ZIP/Office/PDF/AST probe",
      fc="#ECFDF5",
      ec="#059669",
  )
  _box(
      ax,
      0.31,
      0.225,
      0.39,
      0.085,
      "Stage 4: Independent Clean-Context Critic & Repair",
      "Audits deliverables + probe -> PASS or numbered gaps (<=2 repair rounds)",
      fc="#FFFBEB",
      ec="#D97706",
  )

  # Right column: Egress Proxy & Models
  _box(
      ax,
      0.765,
      0.54,
      0.205,
      0.26,
      "Egress Proxy & Model Adapter",
      "Strict SNI Allowlist\nClaude Cache Breakpoints\nGemini Thought Signatures\n400 Remedy + 429 Backoff\nResponses & Chat APIs",
      fc="#F5F3FF",
      ec="#7C3AED",
  )
  _box(
      ax,
      0.765,
      0.22,
      0.205,
      0.25,
      "11 Google-Sponsored Models",
      "google-cloud/claude-opus-5-5\ngemini-4-{argon,carbon,neon,H2}\ngemini-3.8-flash / 3.1-pro\ngpt-oss-120b / glm-5.2\ngemma-4-26b / llama-4-maverick",
      fc="#FFF1F2",
      ec="#E11D48",
  )

  # Bottom Banner: Scoring alignment
  _box(
      ax,
      0.03,
      0.04,
      0.94,
      0.11,
      "PLE Benchmark Objective Alignment:  s = 0.4 * p  +  0.6 * G * O'",
      "Hard feasibility gate G in {0, 1} dominates item score: a single unit error, unverified DCR > 1.0, voltage drop > 3%, or 3D MEP clash caps score at 0.40.\n"
      "Pre-finish deterministic verification (Stage 3) + independent critic repair (Stage 4) eliminates silent G=0 failures before final_message emission.",
      fc="#F8FAFC",
      ec="#94A3B8",
  )

  _arrow(ax, 0.135, 0.48, 0.135, 0.60, "Docker exec / MCP")
  _arrow(ax, 0.24, 0.38, 0.31, 0.56, "WebSocket", rad=0.05)
  _arrow(ax, 0.505, 0.69, 0.505, 0.64)
  _arrow(ax, 0.505, 0.50, 0.505, 0.46)
  _arrow(ax, 0.505, 0.33, 0.505, 0.31)
  _arrow(ax, 0.70, 0.265, 0.70, 0.54, "Repair gaps", color="#D97706", rad=-0.42)
  _arrow(ax, 0.70, 0.58, 0.765, 0.65, "HTTPS Stream")
  _arrow(ax, 0.867, 0.54, 0.867, 0.47)

  fig.tight_layout()
  fig.savefig(out_path, dpi=300, bbox_inches="tight")
  plt.close(fig)


def build_score_vs_cost_plot(results: dict[str, Any], out_path: pathlib.Path) -> None:
  runs = results["runs"]
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

  # Panel A: Score vs Sim Cost Pareto Frontier
  pareto_candidates = [
      r for r in runs if r["ablation"] == "full_harness" or r["ablation"] == "baseline"
  ]
  colors = {
      "baseline": "#94A3B8",
      "full_harness": "#2563EB",
  }
  markers = {
      "claude-opus-5-5": "o",
      "gemini-4-argon": "s",
      "gemini-3.8-flash": "^",
      "gpt-oss-120b": "D",
  }

  for r in pareto_candidates:
    x = r["mean_sim_cost_usd"] * 1000.0  # millidollars per simulated task (mUSD)
    y = r["mean_score"]
    c = "#DC2626" if r["ablation"] == "baseline" else (
        "#059669" if "gemini" in r["model_id"] else (
            "#7C3AED" if "gpt-oss" in r["model_id"] else colors[r["ablation"]]
        )
    )
    m = markers.get(r["model_id"], "o")
    ax1.scatter(x, y, s=95, color=c, marker=m, edgecolor="#0F172A", linewidth=0.8, zorder=4)
    short = r["label"].replace("Full Harness ", "").replace("(", "").replace(")", "")
    offsets = {
        "Gemini 3.8 Flash": (18, 12),
        "gpt-oss 120B": (22, -18),
        "Gemini 4 Argon": (6, 10),
        "Low Cost": (6, -18),
        "Balanced": (-10, -20),
        "Max Accuracy": (-48, 12),
        "Baseline Single-Loop": (8, 8),
    }
    ox, oy = offsets.get(short, (8, 8))
    ax1.annotate(
        short,
        (x, y),
        xytext=(ox, oy),
        textcoords="offset points",
        fontsize=8.0,
        color="#1E293B",
        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7} if abs(ox) > 15 or abs(oy) > 15 else None,
    )

  # Compute non-dominated frontier over all runs
  pts = sorted([(r["mean_sim_cost_usd"] * 1000.0, r["mean_score"]) for r in runs])
  frontier: list[tuple[float, float]] = []
  best_s = -1.0
  for cost_m, sc in pts:
    if sc > best_s:
      frontier.append((cost_m, sc))
      best_s = sc
  if len(frontier) >= 2:
    fx, fy = zip(*frontier)
    ax1.plot(fx, fy, linestyle="--", color="#0F172A", linewidth=1.3, label="Observed Pareto Frontier", zorder=3)
  else:
    ax1.axhline(frontier[0][1], linestyle="--", color="#0F172A", linewidth=1.1, alpha=0.7, label=f"Best Score Ceiling ({frontier[0][1]:.3f})")

  ax1.set_title("A. Score vs. Token Cost Frontier (12-Task Offline Suite)", fontsize=10.8, fontweight="bold")
  ax1.set_xlabel("Simulated API Cost per Task (mUSD, reference model pricing)", fontsize=9.2)
  ax1.set_ylabel("Mean Benchmark Score (s = 0.4p + 0.6GO')", fontsize=9.2)
  ax1.set_xlim(-5, 275)
  ax1.set_ylim(0.0, 1.08)
  ax1.grid(True, linestyle=":", alpha=0.55)
  ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

  # Panel B: Ablation progression on Claude Opus 5.5
  ablation_order = [
      "Baseline (Single-Loop)",
      "+Deliverable Gate",
      "+Physics/Unit Engine",
      "Full Harness (Low Cost)",
      "Full Harness (Balanced)",
      "Full Harness (Max Accuracy)",
  ]
  by_label = {r["label"]: r for r in runs}
  labels = [
      "Baseline\n(Single-Loop)",
      "+Deliverable\nGate",
      "+Physics /\nUnit Engine",
      "Full\n(Low Cost)",
      "Full\n(Balanced)",
      "Full\n(Max Acc.)",
  ]
  scores = [by_label[l]["mean_score"] for l in ablation_order]
  bar_colors = ["#94A3B8", "#38BDF8", "#10B981", "#60A5FA", "#2563EB", "#1E3A8A"]
  bars = ax2.bar(range(len(labels)), scores, color=bar_colors, edgecolor="#0F172A", linewidth=0.7, width=0.62)
  for bar, sc in zip(bars, scores):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        sc + 0.02,
        f"{sc:.3f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
    )

  ax2.set_title("B. Controlled Harness Component Ablations", fontsize=10.8, fontweight="bold")
  ax2.set_xticks(range(len(labels)))
  ax2.set_xticklabels(labels, fontsize=7.9)
  ax2.set_ylabel("Mean Score (12-Task Offline Suite)", fontsize=9.2)
  ax2.set_ylim(0.0, 1.08)
  ax2.grid(axis="y", linestyle=":", alpha=0.55)

  fig.suptitle(
      "Figure 2: Offline Controlled Simulation — Pareto Scaling & Component Ablations\n"
      "(Official 29-Task Dev Set Pending Kaggle Rules & HF Access; Paper Reference: Claude Code 0.506 @ $17.18/task)",
      fontsize=10.5,
      color="#334155",
      y=1.02,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300, bbox_inches="tight")
  plt.close(fig)


def build_failure_breakdown_plot(results: dict[str, Any], out_path: pathlib.Path) -> None:
  runs = results["runs"]
  by_label = {r["label"]: r for r in runs}
  stages = [
      "Baseline (Single-Loop)",
      "+Deliverable Gate",
      "+Physics/Unit Engine",
      "Full Harness (Balanced)",
  ]
  stage_short = ["Baseline\nSingle-Loop", "+Deliverable\nGate", "+Physics/Unit\nEngine", "Full PELE\nHarness"]
  outcomes = [
      ("passed", "Passed (G=1)", "#10B981"),
      ("unit_error", "Unit / Conv. Error", "#F59E0B"),
      ("constraint_g0", "Hard Constraint (G=0)", "#EF4444"),
      ("clash_3d", "3D MEP Clash", "#8B5CF6"),
      ("format_error", "Format / Deliverable Error", "#3B82F6"),
      ("no_deliverable", "No Deliverable", "#64748B"),
  ]

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

  # Panel A: Stacked outcome breakdown across ablations
  x = np.arange(len(stages))
  bottom = np.zeros(len(stages))
  for key, label, color in outcomes:
    vals = np.array([by_label[s]["outcome_counts"].get(key, 0) for s in stages], dtype=float)
    if vals.sum() == 0 and key == "no_deliverable":
      continue
    ax1.bar(x, vals, bottom=bottom, color=color, edgecolor="#FFFFFF", linewidth=0.8, width=0.58, label=label)
    for idx, v in enumerate(vals):
      if v >= 1:
        ax1.text(idx, bottom[idx] + v / 2, f"{int(v)}", ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    bottom += vals

  ax1.set_title("A. Offline Failure Mode Elimination Across Ablations", fontsize=10.8, fontweight="bold")
  ax1.set_xticks(x)
  ax1.set_xticklabels(stage_short, fontsize=8.5)
  ax1.set_ylabel("Task Count (out of 12 Offline Tasks)", fontsize=9.2)
  ax1.set_ylim(0, 16.0)
  ax1.legend(loc="upper center", fontsize=7.8, ncol=2, frameon=True)
  ax1.grid(axis="y", linestyle=":", alpha=0.5)

  # Panel B: Per-discipline score comparison
  disciplines = ["structural", "civil", "electrical", "mechanical"]
  disc_labels = ["Structural\n(3 tasks)", "Civil\n(3 tasks)", "Electrical\n(3 tasks)", "Mechanical\n(3 tasks)"]
  dx = np.arange(len(disciplines))
  width = 0.19
  stage_colors = ["#94A3B8", "#38BDF8", "#10B981", "#2563EB"]

  for i, (st, sc_label, col) in enumerate(zip(stages, stage_short, stage_colors)):
    tasks = by_label[st]["tasks"]
    means = [
        float(np.mean([t["score"] for t in tasks if t["discipline"] == d]))
        for d in disciplines
    ]
    offset = (i - 1.5) * width
    bars = ax2.bar(dx + offset, means, width=width, color=col, edgecolor="#0F172A", linewidth=0.6, label=sc_label.replace("\n", " "))
    for b, m in zip(bars, means):
      if m > 0.01:
        ax2.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

  ax2.set_title("B. Mean Score by Engineering Discipline", fontsize=10.8, fontweight="bold")
  ax2.set_xticks(dx)
  ax2.set_xticklabels(disc_labels, fontsize=8.8)
  ax2.set_ylabel("Mean Discipline Score", fontsize=9.2)
  ax2.set_ylim(0, 1.32)
  ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)
  ax2.grid(axis="y", linestyle=":", alpha=0.5)

  fig.suptitle(
      "Figure 3: Failure Mode Breakdown & Per-Discipline Gains (Offline 12-Task Simulation Suite)\n"
      "Targets arXiv:2610.30537 Zero-Score Causes (70.4% Failed Verification · 25.3% No Deliverable · 4.3% Limits)",
      fontsize=10.4,
      color="#334155",
      y=1.02,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300, bbox_inches="tight")
  plt.close(fig)


def build_cover_banner(results: dict[str, Any], out_path: pathlib.Path) -> None:
  fig, ax = plt.subplots(figsize=(12.0, 6.3), dpi=150)
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")

  bg = patches.Rectangle((0, 0), 1, 1, facecolor="#0F172A")
  ax.add_patch(bg)
  accent = patches.Rectangle((0, 0.94), 1, 0.06, facecolor="#2563EB")
  ax.add_patch(accent)

  ax.text(
      0.06,
      0.81,
      "CONSTRAINT-FIRST AGENT HARNESS FOR PHYSICAL ENGINEERING",
      fontsize=10.5,
      fontweight="bold",
      color="#60A5FA",
  )
  ax.text(
      0.06,
      0.69,
      "pele-physeng-harness",
      fontsize=28,
      fontweight="bold",
      color="#FFFFFF",
  )
  ax.text(
      0.06,
      0.57,
      "Google · Agent Harness on Physical-Engineering's Last Exam (PLE)",
      fontsize=14,
      color="#CBD5E1",
  )

  by_label = {r["label"]: r for r in results["runs"]}
  base_s = by_label["Baseline (Single-Loop)"]["mean_score"]
  full_s = by_label["Full Harness (Balanced)"]["mean_score"]

  cards = [
      ("4-Stage Architecture", "Recon -> Solver ->\nPE Verify -> Critic"),
      ("Deterministic G=1 Gate", "Pint + SymPy + 3D AABB\n+ ZIP / Office / IFC Probe"),
      ("Offline Sim Uplift", f"{base_s:.3f} Baseline ->\n{full_s:.3f} Full Harness"),
      ("11 Cloud Models", "Adaptive Effort Routing\n& Prompt Cache Marks"),
  ]
  for idx, (title, sub) in enumerate(cards):
    cx = 0.055 + idx * 0.228
    card = patches.FancyBboxPatch(
        (cx, 0.22),
        0.202,
        0.25,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#1E293B",
        edgecolor="#3B82F6",
        linewidth=1.2,
    )
    ax.add_patch(card)
    ax.text(cx + 0.101, 0.40, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF")
    ax.text(cx + 0.101, 0.295, sub, ha="center", va="center", fontsize=8.1, color="#93C5FD", linespacing=1.35)

  ax.text(
      0.06,
      0.10,
      "Xiao Huang (@xiaohuang-6) · Department of Chemistry, Duke University · ORCID 0000-0002-8680-7029 · Apache-2.0",
      fontsize=9.2,
      color="#94A3B8",
  )
  fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.05)
  plt.close(fig)


def main() -> None:
  ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
  if not RESULTS_FILE.is_file():
    raise SystemExit(f"Missing {RESULTS_FILE}; run `python eval_offline.py` first.")
  results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
  build_architecture_diagram(ARTIFACTS_DIR / "fig1_architecture.png")
  build_score_vs_cost_plot(results, ARTIFACTS_DIR / "fig2_score_vs_cost.png")
  build_failure_breakdown_plot(results, ARTIFACTS_DIR / "fig3_failure_breakdown.png")
  build_cover_banner(results, ARTIFACTS_DIR / "cover_pele_harness.png")
  print("Generated all 4 PNG artifacts in", ARTIFACTS_DIR)


if __name__ == "__main__":
  main()
