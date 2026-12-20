# Physical-Engineering's Last Exam (PLE) — Constraint-First Agent Harness

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-2EA44F.svg)](LICENSE)

**Author:** Xiao Huang (`@xiaohuang-6`) · Department of Chemistry, Duke University · ORCID: [`0000-0002-8680-7029`](https://orcid.org/0000-0002-8680-7029) · Contact: `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`

---

## Overview

`pele-physeng-harness` is an open-source, Apache-2.0 autonomous engineering agent harness designed for **Google — Agent Harness on Physical-Engineering's Last Exam (`physical-engineerings-last-exam`)**.

Across real-world structural, civil, electrical, and mechanical engineering deliverables, PLE evaluates items under the scoring function $s = 0.4 p + 0.6 G O'$, where violating **any** hard safety or feasibility constraint sets $G = 0$ (capping item score at `0.40`). Furthermore, baseline analyses in Han et al. (2026, [arXiv:2610.30537](https://arxiv.org/abs/2610.30537)) show that among zero-score agent runs, **70.4%** fail engineering verification despite producing files, **25.3%** fail to deliver gradable files at all, and **4.3%** hit execution limits.

To target these exact bottlenecks, `pele-physeng-harness` implements a **4-stage Constraint-First Verification Architecture**:
1. **Recon & Deliverable Contract Extraction (`ReconStage`)**: Inspects workspace inputs and extracts target deliverable paths, required formats (`.zip`, `.ifc`, `.docx`, `.xlsx`, `.pdf`, `.py`, `.json`), engineering discipline, and hard constraints ($G$).
2. **Budget-Aware Engineering Solver (`PhysicalEngineeringHarness` + `ModelConversation`)**: Supports all 11 official `google-cloud/<id>` foundation models with automatic prompt-cache breakpoints, Gemini thought-signature preservation, Chat/Responses API fallback, 400 error remediation, two-stage context compaction, and dynamic phase/wall-clock effort routing (`low_cost`, `balanced`, `max_accuracy`).
3. **Deterministic Physical-Engineering Verification & First-Principles Solver Engine (`pe_verify.py` + `pe_solvers.py`)**:
   - `verify_units_and_equations`: Pint + SymPy dimensional homogeneity & unit conversion verification (`kip`, `ksi`, `psf`, `ton_ref`, `CFM`, `GPM`, `kVA`, `degF`/`degC`/`K`).
   - `verify_engineering_checks`: Domain hard-constraint gate ($G=1$ vs $G=0$) for **structural** (DCR $\le 1.0$, deflection $L/r$, diaphragm shear/aspect), **civil** (bearing/shoring FS, settlement, Manning spillway capacity & freeboard), **electrical** (3-phase/1-phase AC current, NEC derated ampacity, voltage drop $\le 3\%$, AIC vs SCC), and **mechanical** (sensible thermal balance, 3D AABB MEP clash/clearance detection, FDS/LES fire mesh $D^*/\Delta x$ & CFL checks).
   - `solve_structural_fea`: 2D/3D Direct-Stiffness FEA truss & Euler-Bernoulli frame/beam solver (`scipy.linalg.solve`), certifying equilibrium residuals ($<10^{-6}$), support reactions, Euler buckling ($P_{cr}=\pi^2 EI/(KL)^2$), AISC 360-22 H1-1 axial-flexural interaction, midspan deflection, and static-condensation fundamental frequency.
   - `solve_circuit_mna`: DC & AC complex-phasor Modified Nodal Analysis (MNA) multi-bus circuit/power-flow solver ($R, L, C, Z, V, I$), certifying KCL conservation ($<10^{-8}$), bus voltage regulation, branch ampacity/power ratings, and Thevenin-impedance bolted short-circuit current ($I_{sc} = |V_{th}/Z_{th}| \le \text{AIC}$).
   - `solve_fluid_thermal`: Exact Colebrook-White Darcy-Weisbach friction (`brentq`), Armijo-damped Newton-Raphson multi-loop pipe network solver (mass residual $<10^{-10}$, velocity & pressure limits), Heat Exchanger 1st & 2nd Law verifier ($\dot{S}_{\text{gen}} \ge 0$, temperature-cross, LMTD/UA, $\varepsilon \le 1.0$), and compressible isentropic flow checks.
   - `solve_geotech_hydro`: Vesic/Meyerhof bearing capacity with eccentricity, Rankine retaining wall overturning/sliding/middle-third kern/toe pressure, Bishop simplified circular slope stability (`brentq`), and Manning normal/critical open-channel depth solver.
   - `verify_cad_tolerances`: Exact 15-axis 3D Separating-Axis-Theorem (SAT) Oriented Bounding Box (OBB) clash/clearance detector for arbitrarily rotated assemblies plus GD&T worst-case, RSS, $C_{pk}$, and MMC true-position stackup validator.
   - `verify_deliverables`: Container-side probe verifying existence, non-zero byte counts, ZIP/Office OpenXML/PDF/IFC headers, Python AST, JSON validity, and absence of unresolved `TODO`/`NaN` tokens.
4. **Batch Gate Alert + Independent Clean-Context Critic & Repair Loop (`CRITIC_PROMPT`)**: Tracks every deterministic verifier verdict across batched tool turns (injecting an explicit `[DETERMINISTIC GATE ALERT: G=0]` banner whenever any verifier fails in a batch) and feeds a structured `Deterministic Physics Gate Audit` to the clean-context Critic for up to `MAX_FIX_ROUNDS` repair cycles until `PASS` and $G=1$.

## Repository Layout

```text
.
├── LICENSE                  # Apache-2.0 License
├── README.md                # Documentation & reproduction instructions
├── submission.yaml          # Official google-research/ple submission manifest
├── requirements.txt         # Pinned Python dependencies
├── taskbridge.py            # Official PLE WebSocket serve protocol v1 client
├── models_config.py         # Capabilities & budget routing for all 11 google-cloud models
├── pe_verify.py             # Pint/SymPy unit engine, domain checkers & deliverable probe
├── pe_solvers.py            # First-principles FEA, AC MNA, Colebrook pipe-net, geotech & 3D OBB/GD&T solvers
├── harness.py               # Core 4-stage engineering harness, batch G=0 gate & streaming client
├── serve.py                 # WebSocket entrypoint invoked by submission.yaml
├── perlmutter_ple_suite.py  # 85-task physics certification & 11-model Pareto calibration (Perlmutter)
├── eval_offline.py          # Reproducible 12-task offline ablation & Pareto suite
├── generate_figures.py      # Generates 300 DPI writeup figures in artifacts/
├── writeup.md               # Draft Kaggle Stage 1 technical writeup (<= 2,000 words)
├── artifacts/               # Generated writeup PNG figures (+ official dev artifacts post-eval)
└── tests/                   # Unit, schema, and WebSocket E2E test suite
```

## Quick Start & Verification

### 1. Run Offline Unit, Schema, and WebSocket E2E Tests
```bash
pytest -v tests/
```

### 2. Run Offline 12-Task Ablation & Generate Writeup Figures
```bash
python eval_offline.py
python generate_figures.py
```

### 3. Official PLE Kit Validation & Dev-Set Evaluation (Requires Rules Acceptance + Docker + HF Access)
After accepting competition rules at `https://www.kaggle.com/competitions/physical-engineerings-last-exam/rules` and Hugging Face gated dataset terms (`google/physical-engineerings-last-exam`), run from a checkout of `google-research/ple`:
```bash
uv run python -m kit validate /path/to/physical-engineerings-last-exam
uv run python -m kit check /path/to/physical-engineerings-last-exam
uv run python eval/run.py /path/to/physical-engineerings-last-exam --env-file local.env
uv run python -m kit artifacts /path/to/physical-engineerings-last-exam
```

> Note: Before committing final official dev artifacts for Stage 1 submission, ensure `artifacts/` contains only the `eval/run.py` task folders and `manifest.json` (and upload writeup figures directly to the Kaggle Writeup Media Gallery) so `kit artifacts` reports zero stray-file warnings.
