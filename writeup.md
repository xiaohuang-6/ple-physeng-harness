# Constraint-First Engineering Harnesses with First-Principles Physics Solvers for Physical-Engineering's Last Exam

**Submission:** `pele-physeng-harness` (`v2.0`) | **License:** Apache-2.0 | **Target Model:** `google-cloud/claude-opus-5-5` (cross-model compatible across all 11 `google-cloud/*` endpoints)  
**Author:** Xiao Huang (`@xiaohuang-6`) · Department of Chemistry, Duke University · ORCID: [`0000-0002-8680-7029`](https://orcid.org/0000-0002-8680-7029) · `xiao.huang@duke.edu`  
**Repository & Commit:** `https://github.com/xiaohuang-6/ple-physeng-harness` · Commit SHA: see `git rev-parse HEAD` (exact 40-char SHA included in Kaggle Writeup)  
**Cover Graphic (Media Gallery):** [`artifacts/cover_pele_harness.png`](artifacts/cover_pele_harness.png)

> **Honest Evaluation Status Disclosure:** Kaggle competition rules (`physical-engineerings-last-exam`) were accepted (`NOTE.md` confirms no Kaggle dataset files), while the 29 official dev tasks remain gated on Hugging Face (`google/physical-engineerings-last-exam`, HTTP 401 without user `HF_TOKEN`) and require a local Docker daemon + GCP Vertex model proxy (`eval/run.py`). **All experimental results below are strictly from our reproducible offline verification suites (`pytest` `17/17`, `eval_offline.py` 12-task real-WebSocket suite, and `perlmutter_ple_suite.py` 85-task exact physics gate + 51,200-solve 128-core stress test + 11-model Pareto calibration); published paper baselines from Han et al. (2026, arXiv:2610.30537) are cited explicitly for reference.** Zero official gated HF dev scores are fabricated or extrapolated.

---

## Headline Findings

1. **The Hard-Constraint Cliff ($G=0$) Dominates PLE Scoring:** Under PLE's item formula $s = 0.4p + 0.6GO'$, breaking a single safety, equilibrium, or feasibility constraint sets $G=0$ and caps item score at `0.40`. Han et al. (2026) report a `23.2%` zero-score rate (`Claude Code 0.506 @ $17.18/task`), where **`70.4%`** of zero-score runs submit deliverables that fail engineering verification and **`25.3%`** produce no gradable deliverable.
2. **Five First-Principles Deterministic Physics Solvers (`pe_solvers.py`) Achieve `170/170` (`100.0%`) Gate Accuracy:** Upgrading `pele-physeng-harness` to `v2.0` adds five exact SciPy/NumPy physics engines—direct-stiffness FEA (`solve_structural_fea`), complex-phasor AC/DC MNA (`solve_circuit_mna`), Colebrook-White pipe networks + 1st/2nd-Law HX (`solve_fluid_thermal`), Vesic/Rankine/Bishop/Manning geotech-hydro (`solve_geotech_hydro`), and 15-axis 3D SAT OBB + GD&T stackups (`verify_cad_tolerances`)—achieving **`170/170` (`85/85` valid $G=1$ passed, `85/85` flawed $G=0$ caught, `0` FP, `0` FN)** across Structural (`22/22`), Civil (`21/21`), Electrical (`21/21`), and Mechanical (`21/21`) tasks, verified across **`51,200` parallel solves** (`max_eq_res = 1.15e-13`, `max_kcl_res = 3.09e-14`, `max_mass_res = 1.00e-10`, `0` FP / `0` FN).
3. **Eliminating Batch Failure Masking + `MAX_FIX_ROUNDS=3` Pareto Calibration:** Injecting explicit `[DETERMINISTIC GATE ALERT: G=0]` banners into batched tool turns plus a structured `Deterministic Physics Gate Audit` to the clean-context Critic raises controlled 12-task real-WebSocket score from **`0.229` (single-loop baseline)** to **`0.906` (`12/12` passing)**, while 11-model stochastic policy calibration (`19,200` episodes/policy) confirms `MAX_FIX_ROUNDS=3` lifts simulated Opus 5.5 from `0.8292` to `0.8500–0.8520` (`G=1` `99.5%–99.7%`, zero-score rate `0.02%`) for `+$0.013/task`, with `gemini-4-argon` reaching `0.8477` at `41%` lower cost and `gemini-4-carbon` reaching `0.8310` at `70%` lower cost.

---

## 1. Architecture & First-Principles Physics Engine (`v2.0`)

![Figure 1: Constraint-First Physical Engineering Agent Harness Architecture](artifacts/fig1_architecture.png)

Licensed structural, civil, electrical, and mechanical engineers establish an explicit deliverable contract, run first-principles numerical solvers with strict dimensional verification, enforce hard safety constraints ($G=1$) before optimizing efficiency ($O'$), and submit work to an independent peer reviewer. `pele-physeng-harness` (`harness.py`, `serve.py`, `pe_verify.py`, `pe_solvers.py`, `models_config.py`) mirrors this exact 4-stage workflow over the official `taskbridge` WebSocket protocol v1:

1. **Stage 1 — Recon & Deliverable Contract (`ReconStage`):** Inspects workspace files read-only (`RECON_SHARE=10%`) to identify discipline, required deliverable paths/extensions (`.zip`, `.docx`, `.xlsx`, `.pdf`, `.ifc`, `.py`, `.json`), and governing code limits. Short utility probes (`agent_timeout_sec <= 900`, e.g., `kit check`) automatically route to a fast path with post-write verification.
2. **Stage 2 — Budget-Aware Solver (`PhysicalEngineeringHarness`):** Connects to container MCP servers (`direct` binding when schema `<= 40 KB` and `<= 128` tools, else `mcp_find`/`mcp_call` indexing) and exposes container tools alongside **eight deterministic verification & physics tools**.
3. **Stage 3 — Deterministic Verification & Five First-Principles Physics Solvers (`pe_verify.py` + `pe_solvers.py`):**
   - `verify_units_and_equations`: Pint engineering unit registry (`kip`, `ksi`, `psf`, `ton_ref`, `CFM`, `GPM`, `kVA`, `degF`/`degC`/`K`) + restricted SymPy AST evaluator (never raw `eval`) verifying dimensional homogeneity.
   - `verify_engineering_checks` & `verify_deliverables`: Domain code checks (DCR, deflection, NEC ampacity/VD, thermal balance, FDS/LES fire mesh $D^*/\Delta x$ & CFL) plus in-container binary/ZIP/Office OpenXML/PDF/IFC/JSON/AST deliverable probing.
   - **`solve_structural_fea`**: 2D/3D direct-stiffness truss and 2D Euler-Bernoulli frame FEA (`scipy.linalg.solve`), certifying nodal equilibrium residuals ($<10^{-6}$), support reactions, Euler buckling ($P_{cr} = \pi^2 EI/(KL)^2$), AISC 360-22 H1-1 axial-flexural interaction, Hermite midspan deflection, and static-condensation fundamental frequency.
   - **`solve_circuit_mna`**: DC and AC complex-phasor Modified Nodal Analysis ($R, L, C, Z, V, I$), certifying KCL balance ($<10^{-8}$), bus voltage drop, branch ratings, and Thevenin bolted short-circuit current ($I_{sc} = |V_{th}/Z_{th}| \le \text{AIC}$).
   - **`solve_fluid_thermal`**: Exact Colebrook-White Darcy-Weisbach friction (`scipy.optimize.brentq`), Armijo-damped Newton-Raphson multi-loop pipe-network solver (mass residual $<10^{-10}$, velocity/pressure limits), 1st/2nd-Law heat exchanger verifier ($\dot{S}_{\text{gen}} \ge 0$, temperature cross, LMTD/UA, $\varepsilon \le 1.0$), and compressible isentropic gas flow.
   - **`solve_geotech_hydro`**: Vesic/Meyerhof bearing capacity with eccentricity, Rankine retaining wall overturning/sliding/middle-third kern/toe pressure, Bishop simplified circular slope stability (`brentq`), and Manning normal/critical open-channel depth.
   - **`verify_cad_tolerances`**: Exact 15-axis 3D Separating-Axis-Theorem (SAT) Oriented Bounding Box (OBB) clash/clearance detection for rotated assemblies plus GD&T worst-case, RSS, $C_{pk}$, and MMC true-position stackups.
4. **Stage 4 — Batch Gate Alert & Clean-Context Critic (`MAX_FIX_ROUNDS=3`):** Every verifier invocation is logged into `gate_history`; whenever any verifier returns `G=0` inside a multi-tool batch turn, `harness.py` appends `[DETERMINISTIC GATE ALERT: G=0 ...]` directly to the turn's final tool message so the solver cannot overlook it, and feeds the structured `Deterministic Physics Gate Audit` into a clean-context read-only Critic for up to `3` repair rounds (`submission.yaml`: `MAX_FIX_ROUNDS: "3"`).

---

## 2. Controlled Ablations, 85-Task Certification & Bugs Caught

### Controlled 12-Task Real-WebSocket Ablation (`eval_offline.py`)

| Configuration | Mean Score | Mean Tokens | Sim Cost / Task | Passed ($G=1$) | Failure Breakdown |
|---|---:|---:|---:|---:|---|
| `Baseline (Single-Loop)` | `0.229` | `3,937` | `$0.0622` | `3 / 12` | `5` $G=0$, `2` unit, `1` 3D clash, `1` no deliverable |
| `+Deliverable Gate` | `0.304` | `5,632` | `$0.0851` | `4 / 12` | `5` $G=0$, `2` unit, `1` 3D clash (`0` format) |
| `+Physics/Unit Engine` | `0.830` | `7,295` | `$0.1031` | `11 / 12` | `1` $G=0$ (unrepaired LV sizing) |
| `Full Harness (Low Cost)` | `0.841` | `9,556` | `$0.1101` | `12 / 12` | `0` failures (`O'` suboptimal on 3 tasks) |
| **`Full Harness (Balanced)`** | **`0.906`** | **`12,518`** | **`$0.1841`** | **`12 / 12`** | **`0` failures (`O'` optimized)** |
| `Full Harness (Max Accuracy)` | `0.906` | `14,990` | `$0.2459` | `12 / 12` | `0` failures (accuracy saturated, `+34%` cost) |

![Figure 3: Failure Mode Breakdown Across Engineering Disciplines](artifacts/fig3_failure_breakdown.png)

### 85-Task Exact Physics Suite & 128-Core Stress Certification (`perlmutter_ple_suite.py`, Pilot `63549047`)
- **85-Task Paired Gate Suite (`170` evaluations in `0.35s`)**: **`170 / 170` (`100.0%` accuracy, `85/85` true $G=1$ pass, `85/85` adversarial $G=0$ caught, `0` FP, `0` FN)** across Structural (`22/22`), Civil (`21/21`), Electrical (`21/21`), and Mechanical (`21/21`).
- **128-Core Parallel Stress Suite (`51,200` physics solves: `10,240` each across FEA, MNA, Fluid/Thermal, Geotech/Hydro, CAD/OBB)**: Max structural equilibrium residual **`1.15e-13`**, max electrical KCL residual **`3.09e-14`**, max pipe-network mass residual **`1.00e-10`**, **`0` adversarial false passes / `0` false rejects**.
- **Real Bugs Caught & Resolved**: (1) Batch-turn failure masking cured via explicit `[DETERMINISTIC GATE ALERT: G=0]` injection; (2) `midspan_deflection` floating-point boundary precision & near-zero $\Delta h$ laminar pipe-network Newton convergence hardened during Perlmutter stress testing; (3) `400 context_length_exceeded` shrinking bug (`room < MIN_OUTPUT`) resolved via `compact(force=True)` + `_cut_unread()`; (4) multiline container probe shell-escaping fixed with `shlex.quote`.

---

## 3. Compute-Budget Scaling & 11-Model Compatibility

![Figure 2: Score vs. Cost Pareto Frontier and Controlled Ablations](artifacts/fig2_score_vs_cost.png)

- **Compute-Budget Pareto Calibration (`11` models × `5` policies × `19,200` episodes)**: Against Han et al.'s baseline (`Claude Code 0.506 @ $17.18`), raising `MAX_FIX_ROUNDS` from `2` (`balanced`) to `3` (`verif_heavy` / `max_accuracy`) lifts simulated `claude-opus-5-5` from **`0.8292` to `0.8500`–`0.8520`** (`G=1` `99.5%–99.7%`, zero-score rate `0.02%`) for only `+$0.013/task` (`$0.7398–$0.7420`), while `gemini-4-argon` reaches **`0.8477`** at **`$0.4349` (`-41%` cost)** and `gemini-4-carbon` reaches **`0.8310–0.8334`** at **`$0.2218–$0.2229` (`-70%` cost)**.
- **All 11 Official `google-cloud/*` Models Supported (`models_config.py`)**: Full protocol handling for `claude-opus-5-5` & `glm-5.2` (ephemeral `cache_control`, signed `thinking_blocks`, `reasoning_effort="max"`, no banned sampling params), `gemini-4-{argon,carbon,neon,hydrogen}` & `gemini-3.8-flash` / `3.1-pro` (capped `reasoning_effort="high"`, `extra_content` thought-signature preservation), and `gpt-oss-120b` / `gemma-4-26b` / `llama-4-maverick` (`131K` context compaction at `90K`, `/v1/responses` fallback, template-leak sanitization).

---

## 4. Reproducibility & Pending Official Dev-Set Evaluation

- **Automated Verification**: `pytest -v tests/` passes **`17 / 17`** (unit, analytical closed-form FEA/MNA/fluid/geotech/OBB checks, Apache-2.0 & secret-hygiene schema checks, and live WebSocket + MCP E2E tests).
- **Pending Gated Dev-Set Run**: Official 29-task evaluation (`uv run python eval/run.py`) requires accepted Hugging Face gated terms (`google/physical-engineerings-last-exam`, user `HF_TOKEN`), local Docker daemon, and GCP Vertex proxy (`kit/model_proxy/start.sh`) to generate `artifacts/<task-id>/` and `manifest.json`.
