"""
run_pipeline.py — Master orchestrator for the full EDU pipeline.
Runs all 6 scripts in sequence with configurable options.

VLM backends  (--vlm-backend):
  all              Run every VLM backend below
  gemma4_31b       Gemma 4 31B IT
  gpt4o_mini       GPT-4o Mini
  grok4_3          Grok 4.3
  gemini2_5_flash  Gemini 2.5 Flash

Judge backends (--judge-backend):
  both             Claude 3 Haiku + GPT-5.1 Codex Mini consensus [default]
  claude3_haiku    Claude 3 Haiku
  gpt5_1_codex_mini GPT-5.1 Codex Mini

Required environment variable:
  export OPENROUTER_API_KEY=sk-or-...

Usage:
  python3 pipeline_modified/run_pipeline.py --mode full --image-zip image_data.zip
  python3 pipeline_modified/run_pipeline.py --mode full --image-zip image_data.zip --vlm-backend all
  python3 pipeline_modified/run_pipeline.py --mode image-only --vlm-backend gemini2_5_flash
  python3 pipeline_modified/run_pipeline.py --mode judge-only
"""

import os
import sys
import json
import argparse
import subprocess
import logging
from pathlib import Path
from datetime import datetime

Path("output").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PIPELINE] %(message)s",
    handlers=[
        logging.FileHandler("output/pipeline.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

SCRIPTS_DIR = Path(__file__).parent


def run_script(script_name: str, args: list) -> int:
    script_path = SCRIPTS_DIR / script_name
    cmd         = [sys.executable, str(script_path)] + args
    log.info(f"\n{'='*60}")
    log.info(f"Running: {script_name}")
    log.info(f"Command: {' '.join(cmd)}")
    log.info(f"{'='*60}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error(f"Script {script_name} failed with code {result.returncode}")
    return result.returncode


# ── VLM backends ──────────────────────────────────────────────────────────────
VLM_BACKENDS = [
    "gemma4_31b",
    "gpt4o_mini",
    "grok4_3",
    "gemini2_5_flash",
]
VLM_CHOICES = ["all"] + VLM_BACKENDS
DEFAULT_VLM = "gemini2_5_flash"

# ── Judge backends ────────────────────────────────────────────────────────────
JUDGE_BACKENDS = ["both", "claude3_haiku", "gpt5_1_codex_mini"]
DEFAULT_JUDGE  = "both"


def main():
    parser = argparse.ArgumentParser(
        description="EDU Pipeline Orchestrator — Telugu/Tamil/Kannada textbook QA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--mode", default="full",
        choices=["full", "image-only", "judge-only", "report-only"],
        help="Which stages to run"
    )
    parser.add_argument("--image-zip",  default="image_data.zip")
    parser.add_argument("--output-dir", default="output")

    parser.add_argument(
        "--vlm-backend",
        default=DEFAULT_VLM,
        choices=VLM_CHOICES,
        help="'all' or one VLM model for image analysis (all served via OpenRouter)"
    )
    parser.add_argument(
        "--judge-backend",
        default=DEFAULT_JUDGE,
        choices=JUDGE_BACKENDS,
        help="LLM judge model (all served via OpenRouter)"
    )

    parser.add_argument("--max-images", type=int,   default=None,  help="Limit images (testing)")
    parser.add_argument("--max-graphs", type=int,   default=None,  help="Limit graphs to judge")
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--vlm-delay",   type=float, default=2.0)
    parser.add_argument("--llm-delay",   type=float, default=1.5)
    parser.add_argument("--judge-delay", type=float, default=2.5)
    parser.add_argument("--skip-embed",  action="store_true", help="Skip embedding scoring in graph")
    args = parser.parse_args()

    # Verify API key before starting
    if not os.environ.get("OPENROUTER_API_KEY"):
        log.error("OPENROUTER_API_KEY is not set!")
        log.error("Run: export OPENROUTER_API_KEY=sk-or-...")
        sys.exit(1)

    out = Path(args.output_dir)
    selected_vlms = VLM_BACKENDS if args.vlm_backend == "all" else [args.vlm_backend]
    start_time = datetime.now()
    log.info(
        f"Pipeline started at {start_time} — mode: {args.mode} | "
        f"vlm: {args.vlm_backend} | judge: {args.judge_backend}"
    )

    errors = []
    completed_outputs = []

    for vlm_backend in selected_vlms:
        run_out = out / vlm_backend
        img_proc = str(run_out / "image_processed")
        qa_pairs = str(run_out / "qa_pairs")
        graph_out = str(run_out / "graph_analysis")
        image_qa_input = run_out / "qa_pairs" / "vlm_results.jsonl"

        if args.mode in ("judge-only", "report-only") and not image_qa_input.exists():
            legacy_image_qa = out / "qa_pairs" / "vlm_results.jsonl"
            if args.vlm_backend != "all" and legacy_image_qa.exists():
                log.info(f"[{vlm_backend}] Using legacy image QA input: {legacy_image_qa}")
                image_qa_input = legacy_image_qa
            elif args.mode == "judge-only":
                log.warning(f"[{vlm_backend}] Skipping: no QA input at {image_qa_input}")
                continue

        log.info(f"\n{'#'*60}")
        log.info(f"VLM RUN: {vlm_backend} → {run_out}")
        log.info(f"{'#'*60}")

        # ── Stage 1: Image Preprocessing ─────────────────────────────────────
        if args.mode in ("full", "image-only"):
            rc = run_script("01_image_preprocessor.py", [
                "--zip",    args.image_zip,
                "--output", img_proc
            ])
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 1 Image Preprocessing")

        # ── Stage 2: VLM Analysis (OpenRouter) ───────────────────────────────
        if args.mode in ("full", "image-only"):
            script_args = [
                "--image-dir", img_proc,
                "--output",    qa_pairs,
                "--backend",   vlm_backend,
                "--delay",     str(args.vlm_delay)
            ]
            if args.max_images:
                script_args += ["--max", str(args.max_images)]
            rc = run_script("02_vlm_image_analyser.py", script_args)
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 2 VLM Analysis")

        # ── Stage 3: Graph Building ──────────────────────────────────────────
        if args.mode in ("full", "image-only", "judge-only"):
            script_args = [
                "--image-qa", str(image_qa_input),
                "--output",   graph_out
            ]
            if args.skip_embed:
                script_args.append("--no-embed")
            rc = run_script("04_consistency_graph_builder.py", script_args)
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 3 Graph Building")

        # ── Stage 4: LLM-as-Judge (OpenRouter) ───────────────────────────────
        if args.mode in ("full", "image-only", "judge-only"):
            script_args = [
                "--graphs",  f"{graph_out}/consistency_graphs.jsonl",
                "--output",  graph_out,
                "--backend", args.judge_backend,
                "--delay",   str(args.judge_delay)
            ]
            if args.max_graphs:
                script_args += ["--max", str(args.max_graphs)]
            rc = run_script("05_llm_judge_cot.py", script_args)
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 4 LLM Judge")

        # ── Stage 5: Report Generation ───────────────────────────────────────
        if args.mode in ("full", "image-only", "judge-only", "report-only"):
            rc = run_script("06_report_generator.py", [
                "--judged",    f"{graph_out}/judged_graphs.jsonl",
                "--output",    graph_out,
                "--threshold", str(args.confidence_threshold)
            ])
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 5 Report")

        # ── Stage 6: Separate Statistical Analysis ───────────────────────────
        if args.mode in ("full", "image-only", "judge-only", "report-only"):
            stats_out = f"{graph_out}/statistical_analysis/language_statistics_report.txt"
            rc = run_script("generate_language_statistics.py", [
                "--judged", f"{graph_out}/judged_graphs.jsonl",
                "--output", stats_out
            ])
            if rc != 0:
                errors.append(f"{vlm_backend}: Stage 6 Statistical Analysis")

        completed_outputs.append({
            "vlm": vlm_backend,
            "run_out": run_out,
            "img_proc": img_proc,
            "qa_pairs": qa_pairs,
            "graph_out": graph_out
        })

    # ── Summary ────────────────────────────────────────────────────────────────
    elapsed = (datetime.now() - start_time).total_seconds()
    log.info(f"\n{'='*60}")
    log.info(f"PIPELINE COMPLETE — {elapsed:.1f}s elapsed")
    if errors:
        log.warning(f"Stages with errors: {errors}")
    else:
        log.info("All stages completed successfully ✓")
    log.info(f"\nOutputs:")
    for item in completed_outputs:
        graph_out = item["graph_out"]
        log.info(f"  [{item['vlm']}] Run folder:          {item['run_out']}/")
        log.info(f"  [{item['vlm']}] Processed images:   {item['img_proc']}/")
        log.info(f"  [{item['vlm']}] Image QA:           {item['qa_pairs']}/vlm_results.jsonl")
        log.info(f"  [{item['vlm']}] Consistency graphs: {graph_out}/consistency_graphs.jsonl")
        log.info(f"  [{item['vlm']}] Judged graphs:      {graph_out}/judged_graphs.jsonl")
        log.info(f"  [{item['vlm']}] Quality report:     {graph_out}/quality_report.html")
        log.info(f"  [{item['vlm']}] Statistics:         {graph_out}/statistical_analysis/")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
