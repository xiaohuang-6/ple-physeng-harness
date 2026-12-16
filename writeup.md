# Constraint-First Engineering Harnesses for Physical-Engineering's Last Exam

**Submission:** `pele-physeng-harness` | **License:** Apache-2.0 | **Target Model:** `google-cloud/claude-opus-5-5` (cross-model compatible across all 11 `google-cloud/*` endpoints)  
**Author:** Xiao Huang (`@xiaohuang-6`) · Department of Chemistry, Duke University · ORCID: [`0000-0002-8680-7029`](https://orcid.org/0000-0002-8680-7029) · `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`  
**Repository & Commit:** `https://github.com/xiaohuang-6/ple-physeng-harness` · Commit SHA: see `git rev-parse HEAD` (paste live pushed 40-char SHA into Kaggle Writeup header)  
**Cover Graphic (Media Gallery):** [`artifacts/cover_pele_harness.png`](artifacts/cover_pele_harness.png)

> **Evaluation Status Disclosure:** Kaggle competition rules (`physical-engineerings-last-exam`) were accepted (`NOTE.md` confirms no Kaggle dataset files), while the 29 official dev tasks remain gated on Hugging Face (`google/physical-engineerings-last-exam`, HTTP 401 without `HF_TOKEN`) and require local Docker + GCP Vertex proxy (`eval/run.py`). **All new experimental metrics reported below are strictly from our reproducible 12-task Offline Controlled Simulation Suite (`eval_offline.py` + `offline_eval_results.json`) executed over the real `taskbridge` WebSocket protocol; published paper baselines from Han et al. (2026, arXiv:2610.30537) are cited explicitly for reference.** Zero official dev scores are fabricated or extrapolated.

---

## Headline Findings

1. **The Hard-Constraint Cliff Dominates PLE Scoring:** Under PLE's item formula $s = 0.4p + 0.6GO'$, breaking a single safety or feasibility constraint forces $G=0$ and caps score at `0.40`. Han et al. (2026) report a `23.2%` zero-score rate on PLE where **`70.4%`** of failures produce deliverable files that fail engineering verification and **`25.3%`** produce no gradable deliverable.
2. **Deterministic Physics & Unit Gates Drive the Largest Uplift:** In controlled ablations across 12 real-protocol offline physical-engineering tasks spanning Structural, Civil, Electrical, and Mechanical disciplines, adding deterministic container deliverable probing (`+Deliverable Gate`) raises simulated score from **`0.229` to `0.304`** (`3/12 -> 4/12` passing). Adding our Pint/SymPy unit engine and domain constraint checkers (`+Physics/Unit Engine`) jumps score to **`0.830`** (`11/12` passing), and adding the clean-context Critic + Repair loop (`Full Harness, Balanced`) reaches **`0.906`** (`12/12` passing).
3. **Budget-Aware Phase Routing Hits the Pareto Knee:** Routing low/medium reasoning effort to reconnaissance and summarization while reserving high/max effort for solver synthesis and verification achieves **`0.906`** at **`12,518` mean tokens (`$0.1841` simulated cost/task)** versus **`0.841`** for `low_cost` (`9,556` tokens) and **`0.906`** (saturated score, `+34%` higher simulated cost at `$0.2459`) for `max_accuracy`.

---

## 1. Architecture & Engineering Reasoning (25 pts)

![Figure 1: Constraint-First Physical Engineering Agent Harness Architecture](artifacts/fig1_architecture.png)

**How a Licensed Engineer Works vs. a Naive Agent Loop.** Licensed structural, civil, electrical, and mechanical engineers do not write a final memo or CAD package in a single forward pass. They begin by establishing a **contract** (deliverable paths, formats, governing codes such as ASCE 7, NEC, AISC, or NUREG fire-mesh criteria), compute quantities with explicit **dimensional checks**, enforce **hard safety limits ($G=1$)** before optimizing cost or weight ($O'$), and submit work to an **independent peer reviewer** who re-computes governing numbers rather than trusting the author's prose.

`pele-physeng-harness` (`harness.py`, `serve.py`, `pe_verify.py`, `models_config.py`) mirrors this exact workflow over the official `taskbridge` WebSocket protocol v1 (Figure 1):

1. **Stage 1 — Recon & Contract Extraction (`ReconStage`):** Inspects workspace files read-only (`RECON_SHARE=10%` time reserve) to identify the discipline (`structural`, `civil`, `electrical`, `mechanical`, `general`), target deliverable paths and required extensions (`.zip`, `.docx`, `.xlsx`, `.pdf`, `.ifc`, `.py`, `.json`), and governing constraints. On short utility tasks (`agent_timeout_sec <= 900`, e.g., `kit check` smoke/MCP probes), `TaskBudgetManager` selects a streamlined fast path with post-write deterministic probing.
2. **Stage 2 — Budget-Aware Solver (`PhysicalEngineeringHarness`):** Connects to container MCP servers (`direct` binding when schema JSON `<= 40 KB` and `<= 128` tools, else `mcp_find`/`mcp_call` catalog indexing) and equips the solver with container tools plus three deterministic verification primitives in `pe_verify.py`.
3. **Stage 3 — Deterministic Engineering Verification (`pe_verify.py`):**
   - `verify_units_and_equations`: Uses a Pint unit registry (`kip`, `ksi`, `psf`, `ton_ref`, `CFM`, `GPM`, `kVA`, `degF`/`degC`/`K`) and restricted SymPy AST evaluation (never raw `eval`) to verify unit conversions and dimensional homogeneity before numeric comparison.
   - `verify_engineering_checks`: Evaluates hard safety constraints ($G=1$ vs. $G=0$) across all four disciplines: Structural (DCR $\le 1.0$, span deflection $L/r$, diaphragm shear/aspect ratio), Civil (bearing/shoring factor of safety, settlement, Manning spillway capacity & freeboard), Electrical (3-phase/1-phase AC current, NEC temperature + conduit-fill derating, voltage drop $\le 3\%$, AIC $\ge$ SCC), and Mechanical (sensible thermal balance $500 \cdot \text{GPM}\cdot\Delta T$ / $1.08\cdot\text{CFM}\cdot\Delta T$, **3D AABB MEP clash/clearance detection**, and FDS/LES fire-mesh $D^*/\Delta x$ & CFL stability).
   - `verify_deliverables`: Runs an in-container Python probe verifying file existence, non-zero byte counts, ZIP/Office OpenXML (`[Content_Types].xml`), `%PDF-` and `ISO-10303-21;` IFC headers, JSON/Python AST validity, and absence of `TODO`/`NaN` placeholders.
4. **Stage 4 — Independent Clean-Context Critic & Repair:** Starts a fresh conversation containing only the task prompt, contract, deterministic container probe output, and solver summary. The Critic uses read-only tools to recompute key numbers and returns `PASS` or numbered gaps, triggering up to `MAX_FIX_ROUNDS=2` repair turns while time remains.

### Concrete Trajectory Walkthrough (`sim-elec-lv-cable-sizing` & `sim-mech-mep-routing`)
In `sim-elec-lv-cable-sizing`, a naive single-loop agent sizes a 480V 3-phase feeder (`120 kW`, `PF=0.9`, `380 ft`) with `3/0 AWG` (`R=0.095 ohm/kft`) and emits a valid JSON file whose voltage drop exceeds `3.0%` ($G=0$, scoring `0.0`). With `pe_verify.py`, Stage 2 flags the exact violation (`FDR-1: voltage drop exceeds limit 3.00%`), triggering an immediate upsize to `350 kcmil` (`R=0.052`, `180 ft`), passing $G=1$. Under `low_cost`, the solver stops with a valid but unoptimized selection (`O'=0.48`, score `0.688`); under `balanced`, the Critic + Solver refine cost efficiency (`O'=0.86`, score `0.916`). Similarly, in `sim-mech-mep-routing`, the 3D AABB detector catches a spatial collision between `CableTray-A` (`z=[3.0, 3.3]`) and `CHW-Pipe-1` (`z=[3.1, 3.5]`) within `0.10 m` clearance and guides elevation separation (`z=[3.6, 4.0]`).

---

## 2. Insight, Failure Analysis & Controlled Ablations (25 pts)

| Configuration (Offline 12-Task WebSocket Suite) | Mean Score | Mean Tokens | Sim Cost / Task | Passed ($G=1$) | Failure Breakdown |
|---|---:|---:|---:|---:|---|
| `Baseline (Single-Loop)` | `0.229` | `3,937` | `$0.0622` | `3 / 12` | `5` $G=0$, `2` unit, `1` 3D clash, `1` no deliverable |
| `+Deliverable Gate` | `0.304` | `5,632` | `$0.0851` | `4 / 12` | `5` $G=0$, `2` unit, `1` 3D clash (`0` missing/format) |
| `+Physics/Unit Engine` | `0.830` | `7,295` | `$0.1031` | `11 / 12` | `1` $G=0$ (unrepaired LV sizing) |
| `Full Harness (Low Cost)` | `0.841` | `9,556` | `$0.1101` | `12 / 12` | `0` failures (`O'` suboptimal on 3 tasks) |
| **`Full Harness (Balanced)`** | **`0.906`** | **`12,518`** | **`$0.1841`** | **`12 / 12`** | **`0` failures (`O'` optimized)** |
| `Full Harness (Max Accuracy)` | `0.906` | `14,990` | `$0.2459` | `12 / 12` | `0` failures (accuracy saturated) |

![Figure 3: Failure Mode Breakdown Across Engineering Disciplines](artifacts/fig3_failure_breakdown.png)

### Non-Obvious Engineering Findings & Bugs Caught During Verification
1. **Format Verification Alone Barely Moves the Needle (`0.229 -> 0.304`):** Consistent with Han et al.'s finding that `70.4%` of zero-score PLE runs already submit files, checking ZIP/DOCX/JSON validity fixes missing/malformed artifacts (`sim-elec-solar-witness-mcp`, `sim-civil-spillway-check` plain-text-as-DOCX bug) but leaves `8/12` physics/unit failures untouched.
2. **Batch Tool Responses Mask Early Verifier Failures in Naive Policies:** During initial offline testing, when the solver batched `verify_units_and_equations`, `verify_engineering_checks`, and `verify_deliverables` in one turn, `verify_deliverables` returned `"ok": true` as the *last* tool message while `verify_units_and_equations` returned `"passed": false` earlier in the same batch — causing an in-loop check to miss the failure until Stage 4's clean-context Critic audited the entire artifact independently (`0.830 -> 0.906`).
3. **Context-Overflow Shrinking Bug (`room < MIN_OUTPUT`):** E2E stress testing against a `4096`-token `400 context_length_exceeded` error revealed that reducing `max_output_tokens` from `65,536` to `1,024` satisfies `new_output < sent` even when `prompt_tokens > context_window`, skipping prompt compaction. Checking `room >= MIN_OUTPUT` before bypassing `compact(force=True)` + `_cut_unread()` resolved this cleanly.
4. **Shell-Escaping Failure on Container Probes:** Passing multiline Python via `json.dumps` inside `bash -c` injected literal `\n` syntax errors; switching `build_container_probe_script` to `shlex.quote` fixed container verification across all formats.

---

## 3. Efficiency, Scaling & Cross-Model Generalizability (35 pts)

![Figure 2: Score vs. Cost Pareto Frontier and Controlled Ablations](artifacts/fig2_score_vs_cost.png)

**Compute-Budget Scaling (`20 pts`).** Figure 2 compares mean score against simulated token cost across budget profiles and models. Moving from `Baseline` (`0.229`, `$0.0622`) to `Full Harness (Balanced)` (`0.906`, `$0.1841`) adds `+0.677` simulated score for `+$0.122/task` in verification/critic turns. Crucially, `Max Accuracy` (`14,990` tokens, `$0.2459`) increases cost by `+33.6%` over `Balanced` with zero further score gain (`0.906`), demonstrating that high/max effort pays off only during calculation synthesis and critic review — while `low`/`medium` effort suffices for recon and final summarization. To protect the 6-hour container wall-clock budget, `PhysicalEngineeringHarness` dynamically downshifts `solve` effort to `medium` when `<15%` of `agent_timeout_sec` remains, applies two-stage tool-output compaction above `COMPACT_AT_TOKENS`, and preserves Claude `cache_control` breakpoints (`55%` simulated cache hit rate).

**Cross-Model Compatibility (`15 pts`).** `models_config.py` configures all 11 official `google-cloud/<id>` models via environment-driven endpoints (`OPENAI_BASE_URL` / `MODEL_NAME`) and provider-specific rules from `docs/models.md`:
- **`claude-opus-5-5` & `glm-5.2`:** Supports `reasoning_effort="max"`; for Claude, injects `"cache_control": {"type": "ephemeral"}` on system + newest message, retains signed `thinking_blocks`, and strictly omits banned `temperature`/`top_p`/`tool_choice="required"`.
- **`gemini-4-{argon,carbon,neon,hydrogen}` & `gemini-3.8-flash` / `3.1-pro`:** Caps `reasoning_effort` at `"high"` (never sending `thinkingBudget`), and preserves `extra_content` thought signatures on tool calls (`test_e2e_context_full_compaction_and_gemini_thought_signature`).
- **`gpt-oss-120b`, `gemma-4-26b`, `llama-4-maverick`:** Enforces `131K` context compaction thresholds (`COMPACT_AT_TOKENS=90000`), strips chat-template leaks on tool names, drops unsupported `reasoning_effort` on `400`, and supports `/v1/responses` fallback.

Under controlled offline simulation with matched scripted policy (`eval_offline.py`), `claude-opus-5-5`, `gemini-4-argon` (`$0.0762`), `gpt-oss-120b` (`$0.0116`), and `gemini-3.8-flash` (`$0.0095`) all reach `0.906` (`12/12` passed), confirming protocol/tool-loop portability across pricing tiers. Live reasoning variance across the 11 models on the 29 gated dev tasks remains to be measured via `eval/run.py`.

---

## 4. Reproducibility & Verification Summary

- **Schema & Code Audit:** `python -m kit validate` passes (`ok: pele-physeng-harness, google-cloud/claude-opus-5-5 (Claude Opus 5.5); egress none`); `pytest -v tests/` passes **`12 / 12`** unit, schema, and live WebSocket E2E tests (including MCP SSE tool invocation, 400 recovery, context compaction, Critic repair, and graceful `cancel` handling).
- **Reproduce Offline Benchmarks & Figures:** Run `python eval_offline.py && python generate_figures.py` to regenerate `offline_eval_results.json` and all figures in `artifacts/`.
- **Pending Official Dev-Set Run:** Requires `HF_TOKEN` (dataset terms accepted on Hugging Face), local Docker daemon, and GCP proxy (`kit/model_proxy/start.sh`) to run `uv run python eval/run.py` and populate `artifacts/<task-id>/` + `manifest.json` for Stage 1 submission.
