# Educational QA Benchmark Pipeline

This folder contains an image-to-QA benchmark pipeline for scanned Indian textbook pages. It is designed for Telugu, Tamil, and Kannada educational content.

The pipeline reads textbook images, cleans them, asks a vision-language model to generate educational QA records, builds consistency graphs, judges the records with LLMs, and exports reports plus filtered high-quality data.

## Main Workflow

```text
image_data.zip
    |
    v
01_image_preprocessor.py
    |
    v
02_vlm_image_analyser.py
    |
    v
04_consistency_graph_builder.py
    |
    v
05_llm_judge_cot.py
    |
    v
06_report_generator.py
    |
    v
generate_language_statistics.py
```

For most use cases, run the full workflow through:

```text
run_pipeline.py
```

## Quick Start

Install dependencies:

```bash
pip install -r pipeline_modified/requirements.txt
```

Set your OpenRouter API key:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

Run the full pipeline:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip
```

Run a small test first:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip \
  --max-images 5 \
  --max-graphs 5
```

## Files In This Folder

### `run_pipeline.py`

Main orchestrator. This is the recommended entry point.

What it does:

- Runs all active pipeline stages in the correct order.
- Creates separate output folders for each selected VLM backend.
- Supports full runs, image-only runs, judge-only reruns, and report-only reruns.
- Passes limits, delays, thresholds, and backend choices to the stage scripts.

Common command:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip
```

Useful options:

| Option | Meaning |
| --- | --- |
| `--mode full` | Run the complete pipeline |
| `--mode image-only` | Run image preprocessing, VLM analysis, graph building, judging, reports, and statistics |
| `--mode judge-only` | Rebuild graphs, rerun judging, and regenerate reports from existing QA output |
| `--mode report-only` | Regenerate reports from existing judged graphs |
| `--vlm-backend gemini2_5_flash` | Run one VLM backend |
| `--vlm-backend all` | Run every configured VLM backend |
| `--judge-backend both` | Use the dual-judge consensus |
| `--max-images N` | Limit images for testing |
| `--max-graphs N` | Limit judged graphs for testing |
| `--confidence-threshold 0.6` | Minimum confidence for high-quality export |
| `--skip-embed` | Skip embedding-based graph edge scoring |

### `01_image_preprocessor.py`

Stage 1: image extraction and cleaning.

What it does:

- Reads the input ZIP file.
- Extracts textbook images.
- Detects watermark-like regions.
- Protects real printed text while removing watermark pixels.
- Improves readability using image enhancement.
- Writes cleaned images for the VLM stage.

Input:

```text
image_data.zip
```

Output:

```text
output/<vlm_backend>/image_processed/
```

Standalone example:

```bash
python3 pipeline_modified/01_image_preprocessor.py \
  --zip image_data.zip \
  --output output/gemini2_5_flash/image_processed
```

### `02_vlm_image_analyser.py`

Stage 2: vision-language model analysis.

What it does:

- Reads cleaned textbook images.
- Extracts visible text from each image.
- Identifies subject, language, grade level, and educational topic units.
- Generates grounded QA pairs.
- Generates one classroom activity for the same content.
- Filters weak or duplicate QA pairs.
- Saves one JSON record per image.

Input:

```text
output/<vlm_backend>/image_processed/
```

Output:

```text
output/<vlm_backend>/qa_pairs/vlm_results.jsonl
```

Supported VLM backends:

| Backend key | Model |
| --- | --- |
| `gemini2_5_flash` | Google Gemini 2.5 Flash |
| `gemma4_31b` | Google Gemma 4 31B IT |
| `gpt4o_mini` | OpenAI GPT-4o Mini |
| `grok4_3` | xAI Grok 4.3 |

Standalone example:

```bash
python3 pipeline_modified/02_vlm_image_analyser.py \
  --image-dir output/gemini2_5_flash/image_processed \
  --output output/gemini2_5_flash/qa_pairs \
  --backend gemini2_5_flash
```

### `04_consistency_graph_builder.py`

Stage 3: graph construction.

What it does:

- Converts each VLM image record into a consistency graph.
- Creates graph nodes for source, subject, topic units, summary, QA pairs, activity, and extracted text.
- Creates graph edges for relationships such as relevance, groundedness, faithfulness, activity alignment, and QA consistency.
- Optionally scores edges using embedding cosine similarity.

Input:

```text
output/<vlm_backend>/qa_pairs/vlm_results.jsonl
```

Output:

```text
output/<vlm_backend>/graph_analysis/consistency_graphs.jsonl
```

Standalone example:

```bash
python3 pipeline_modified/04_consistency_graph_builder.py \
  --image-qa output/gemini2_5_flash/qa_pairs/vlm_results.jsonl \
  --output output/gemini2_5_flash/graph_analysis
```

Use `--no-embed` if you want to skip embedding scoring.

### `05_llm_judge_cot.py`

Stage 4: LLM-as-judge evaluation.

What it does:

- Reads consistency graphs.
- Sends each graph to one or more judge LLMs.
- Scores coverage, groundedness, consistency, pedagogical quality, language fidelity, and activity alignment.
- Detects hallucinations or weak records.
- Saves structured JSON scores and readable Markdown analyses.

Input:

```text
output/<vlm_backend>/graph_analysis/consistency_graphs.jsonl
```

Outputs:

```text
output/<vlm_backend>/graph_analysis/judged_graphs.jsonl
output/<vlm_backend>/graph_analysis/analyses/
output/<vlm_backend>/graph_analysis/raw_judge_responses/
```

Judge backends:

| Backend key | Meaning |
| --- | --- |
| `both` | Claude 3 Haiku plus GPT-5.1 Codex Mini consensus |
| `claude3_haiku` | Claude 3 Haiku only |
| `gpt5_1_codex_mini` | GPT-5.1 Codex Mini only |

Standalone example:

```bash
python3 pipeline_modified/05_llm_judge_cot.py \
  --graphs output/gemini2_5_flash/graph_analysis/consistency_graphs.jsonl \
  --output output/gemini2_5_flash/graph_analysis \
  --backend both
```

### `06_report_generator.py`

Stage 5: report and filtered dataset generation.

What it does:

- Reads judged graphs.
- Builds an HTML quality report.
- Summarizes confidence scores, quality distribution, edge scores, and common flags.
- Exports high-quality records above the selected threshold.

Input:

```text
output/<vlm_backend>/graph_analysis/judged_graphs.jsonl
```

Outputs:

```text
output/<vlm_backend>/graph_analysis/quality_report.html
output/<vlm_backend>/graph_analysis/high_quality_records.jsonl
```

Standalone example:

```bash
python3 pipeline_modified/06_report_generator.py \
  --judged output/gemini2_5_flash/graph_analysis/judged_graphs.jsonl \
  --output output/gemini2_5_flash/graph_analysis \
  --threshold 0.6
```

### `generate_language_statistics.py`

Stage 6: language-wise statistics.

What it does:

- Reads judged graph records.
- Groups results by detected language.
- Computes confidence and score statistics.
- Writes a readable statistics report.
- Also writes a structured JSON version next to the report.

Input:

```text
output/<vlm_backend>/graph_analysis/judged_graphs.jsonl
```

Outputs:

```text
output/<vlm_backend>/graph_analysis/statistical_analysis/language_statistics_report.txt
output/<vlm_backend>/graph_analysis/statistical_analysis/language_statistics.json
```

Standalone example:

```bash
python3 pipeline_modified/generate_language_statistics.py \
  --judged output/gemini2_5_flash/graph_analysis/judged_graphs.jsonl \
  --output output/gemini2_5_flash/graph_analysis/statistical_analysis/language_statistics_report.txt
```

### `requirements.txt`

Python dependencies for the pipeline.

Important packages:

- `opencv-python` for image preprocessing.
- `Pillow` for image loading and encoding.
- `requests` for OpenRouter API calls.
- `sentence-transformers` and `torch` for embedding-based graph scores.
- `numpy` for image and graph score processing.
- `tqdm` for progress display.

### `README.md`

This documentation file.

## Removed Files

The old `view_judge_analysis.py` helper was removed because it was not used by `run_pipeline.py` or any active stage. The generated `__pycache__/` and `pipeline_modified/output/` artifacts were also removed from this folder.

If judge analysis browsing is needed later, the maintained report path is:

```text
output/<vlm_backend>/graph_analysis/quality_report.html
```

The raw readable judge analyses are saved in:

```text
output/<vlm_backend>/graph_analysis/analyses/
```

## Output Structure

After a normal run, outputs are written outside this folder under the selected output directory:

```text
output/
└── <vlm_backend>/
    ├── image_processed/
    │   ├── raw/
    │   └── manifest.json
    ├── qa_pairs/
    │   ├── vlm_results.jsonl
    │   └── summary.json
    └── graph_analysis/
        ├── consistency_graphs.jsonl
        ├── judged_graphs.jsonl
        ├── analyses/
        ├── raw_judge_responses/
        ├── quality_report.html
        ├── high_quality_records.jsonl
        └── statistical_analysis/
            ├── language_statistics_report.txt
            └── language_statistics.json
```

## Recommended Usage

Start with a small test:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip \
  --max-images 5 \
  --max-graphs 5
```

Check:

```text
output/gemini2_5_flash/qa_pairs/vlm_results.jsonl
output/gemini2_5_flash/graph_analysis/quality_report.html
```

Then run the full dataset:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip
```

## Environment Variables

Required:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

The VLM and judge calls are routed through OpenRouter.

## Troubleshooting

### `OPENROUTER_API_KEY is not set`

Set the key before running the pipeline:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

### `ModuleNotFoundError: No module named 'cv2'`

Install the requirements:

```bash
pip install -r pipeline_modified/requirements.txt
```

### A model backend fails

Model availability can change. First try the default backend:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip \
  --vlm-backend gemini2_5_flash
```

### The run is slow or rate-limited

Use limits for testing:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip \
  --max-images 5 \
  --max-graphs 5
```

Increase request delays if the API returns rate-limit errors:

```bash
python3 pipeline_modified/run_pipeline.py \
  --mode full \
  --image-zip image_data.zip \
  --vlm-delay 5 \
  --judge-delay 5
```
