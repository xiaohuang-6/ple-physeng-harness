# Writeup Figures & Dev-Set Artifacts Directory

This directory currently holds the reproducible writeup PNG figures generated from
`offline_eval_results.json` via `python generate_figures.py`:

- `fig1_architecture.png` — Constraint-First PELE Harness architecture diagram
- `fig2_score_vs_cost.png` — Offline 12-task ablation & score-vs-cost Pareto plot
- `fig3_failure_breakdown.png` — Offline failure mode & per-discipline breakdown
- `cover_pele_harness.png` — Kaggle Writeup Media Gallery cover banner

## Official 29-Task Dev-Set Artifacts (Pending Rules & HF Access)

Per `google-research/ple` competition rules (`docs/artifacts.md` & `docs/rules.md`),
official dev-set task folders (`artifacts/<task-id>/`) and `artifacts/manifest.json`
MUST be produced exclusively by running `eval/run.py` against the gated Hugging Face
dataset (`google/physical-engineerings-last-exam`) using the declared `model_api`
in `submission.yaml`:

1. Accept competition rules at:
   `https://www.kaggle.com/competitions/physical-engineerings-last-exam/rules`
2. Accept dataset terms at:
   `https://huggingface.co/datasets/google/physical-engineerings-last-exam`
3. Export `HF_TOKEN`, start local GCP model proxy (`kit/model_proxy/start.sh`), and run:
   ```bash
   uv run python eval/run.py /home/xh121/kaggle_agent_sprint/physical-engineerings-last-exam
   uv run python -m kit artifacts /home/xh121/kaggle_agent_sprint/physical-engineerings-last-exam
   ```
4. Before final GitHub commit submission, upload the writeup PNGs to the Kaggle
   Writeup Media Gallery and keep `artifacts/` strictly to `eval/run.py` outputs.
