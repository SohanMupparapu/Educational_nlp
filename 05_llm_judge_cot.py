"""
LLM-as-Judge Pipeline (Transparent Reasoning Edition)
=================================================================

Key Differences from Complex Version:
1. Transparent CoT Reasoning - LLM explains how it evaluated coverage, grounding, etc.
2. Readable Markdown Output - Analysis is human-readable, not just JSON metrics
3. LLM-Driven Scoring - Confidence scores come from LLM reasoning, not formulas
4. No Complex Formulas - Removes EMGES, deterministic confidence, penalty functions
5. Easier to Debug - You can read the analysis and understand exactly why a score was given

Environment Variable:
  export OPENROUTER_API_KEY=your_key_here

Example:
  python 05_llm_judge_cot.py --backend both
"""

import os
import re
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Optional
import requests


# ============================================================
# LOGGING
# ============================================================

Path("output").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("output/llm_judge.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ============================================================
# OPENROUTER JUDGE MODEL REGISTRY
# ============================================================

OPENROUTER_JUDGE_MODELS = {
    "claude3_haiku": {
        "model_id":    "anthropic/claude-3-haiku",
        "display_name":"Claude 3 Haiku",
        "max_tokens":  4000,
        "notes":       "Fast and efficient evaluation"
    },
    "gpt5_1_codex_mini": {
        "model_id":    "openai/gpt-5.1-codex-mini",
        "display_name":"GPT-5.1 Codex Mini",
        "max_tokens":  4000,
        "notes":       "OpenAI fast judge with code understanding"
    },
}

DEFAULT_JUDGE_BACKEND = "claude3_haiku"
SINGLE_JUDGE_BACKENDS = ["claude3_haiku", "gpt5_1_codex_mini"]
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


# ============================================================
# OPENROUTER JUDGE LLM
# ============================================================

class OpenRouterJudgeLLM:
    """Text-only LLM judge routed through OpenRouter."""

    def __init__(self, backend: str = DEFAULT_JUDGE_BACKEND):
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not set. "
                "Run: export OPENROUTER_API_KEY=sk-or-..."
            )
        if backend not in OPENROUTER_JUDGE_MODELS:
            raise ValueError(
                f"Unknown judge backend '{backend}'. "
                f"Choices: {', '.join(OPENROUTER_JUDGE_MODELS.keys())}"
            )
        self.backend_key  = backend
        self.config       = OPENROUTER_JUDGE_MODELS[backend]
        self.model_id     = self.config["model_id"]
        self.display_name = self.config["display_name"]
        self.max_tokens   = self.config["max_tokens"]
        self.name         = f"openrouter/{self.model_id}"
        log.info(f"Judge LLM — {self.display_name} ({self.model_id})")

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 3000
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model":       self.model_id,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": 0.2,  # Slightly higher for more explanatory reasoning
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://edu-pipeline.local",
            "X-Title":       "EDU-Pipeline-Judge-Simplified"
        }

        resp = requests.post(
            OPENROUTER_API_URL, headers=headers, json=payload, timeout=120
        )
        if resp.status_code != 200:
            log.error(f"OpenRouter {resp.status_code}: {resp.text[:400]}")
            resp.raise_for_status()

        data    = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"Empty choices: {data}")
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise ValueError(f"Empty content: {data}")

        return content


# ============================================================
# GRAPH FORMATTER
# ============================================================

def format_graph_for_prompt(graph: dict) -> str:
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])

    lines = [f"=== Graph: {graph['graph_id']} ===\n"]

    lines.append("NODES:")
    for nid, node in nodes.items():
        preview = node["content"][:300].replace("\n", " ")
        lines.append(f"\n[{node['type']}] {nid}\n{preview}")

    lines.append("\n\nEDGES (connections):")
    for edge in edges[:20]:  # Limit to first 20 to keep it readable
        src_type = nodes.get(edge["src"], {}).get("type", "?")
        dst_type = nodes.get(edge["dst"], {}).get("type", "?")
        lines.append(
            f"  {edge['src'][:20]} ({src_type}) "
            f"--[{edge['relation']}]--> "
            f"{edge['dst'][:20]} ({dst_type})"
        )

    return "\n".join(lines)


# ============================================================
# JUDGE SYSTEM PROMPT & EVALUATION PROMPT
# ============================================================

JUDGE_SYSTEM = """
You are an expert multilingual educational content evaluator for Indian
school textbook material.

Evaluate only the evidence present in the graph. Be especially strict about:
- Coverage: each educational topic unit (ETU) should be represented in the
  source/summary, tested by QA, and reinforced by the activity where possible.
- Groundedness: questions, answers, summaries, and activities must be traceable
  to the extracted image/text content. Penalize hallucinated facts.
- Pedagogical quality: QA and activities should fit the grade level, language,
  Bloom level, and classroom context.
- Consistency: subject, summary, ETUs, QA, extracted text, and activity should
  agree with each other.
- Language handling: do not reward generic labels such as "Tamil" or "Telugu"
  as learning objectives. Check whether Indic-script content is preserved,
  transliterated responsibly, and evaluated in the correct language context.

Return BOTH clear markdown analysis and strict structured JSON scores.
Use concise evidence-based reasoning, not hidden chain-of-thought.
"""


def build_judge_prompt(graph_text: str, graph: dict) -> str:
    return f"""
{graph_text}

===========================================================
EVALUATION TASK
===========================================================

Analyze this educational material using the evidence in the graph.

Assess these dimensions separately:

1. **Language & Source Fidelity**
   - Identify the primary language and whether the extracted text/script is usable.
   - Penalize unclear OCR, wrong language assumptions, or topic drift.

2. **Coverage of Educational Topic Units (ETUs)**
   - ETUs are granular learning goals, not subject/language labels.
   - For each ETU, judge whether it is covered by the source/summary, tested by QA,
     and reinforced by the activity.

3. **Groundedness**
   - Every question and answer must be supported by the source, summary, or extracted text.
   - Mark hallucination, unsupported inference, mistranslation, or answer mismatch.

4. **Pedagogical Suitability**
   - Check grade appropriateness, question type, Bloom level, cognitive demand,
     clarity, and usefulness for classroom learning.

5. **Consistency**
   - Check agreement among subject, ETUs, summary, QA, answer keys, activity,
     language, grade, and extracted text.

6. **Overall Quality**
   - Rate confidence (0-1) that this record is useful for a high-quality
     educational QA dataset.

===========================================================
RETURN: Markdown Analysis + JSON Structure
===========================================================

Please return BOTH:

## Markdown Analysis (human-readable):

# Educational Graph Analysis: {graph.get('graph_id', 'N/A')}

[Write your analysis here in markdown format]

### 1. Content Accuracy & Source Quality
**Score (0-1):** [your score]
[Mention source fidelity, OCR/text clarity, and language correctness]

### 2. Learning Objectives Coverage (ETU)
[List only granular ETUs, not broad language/subject labels]
- **ETU: [name]**
  - Covered in summary? Yes/No - [score 0-1]
  - Tested by QA? Yes/No - [score 0-1]
  - Reinforced by activity? Yes/No - [score 0-1]
  - Evidence: [short graph evidence]

### 3. Question & Answer Quality
[For each QA pair]:
- **Q{{index}}:** [brief question]
  - Grounded? [score 0-1]
  - Pedagogically suitable? [score 0-1]
  - Bloom level: [remember/understand/apply/etc]
  - Language fit: [correct/wrong/unclear]
  - Issues: [none / hallucination / unsupported answer / wrong language / unclear / etc]

### 4. Activity Analysis
**Coherence with Summary:** [score 0-1]
[Reasoning]

**Alignment with Learning Objectives:** [score 0-1]
[Reasoning]

### 5. Consistency & Dataset Usefulness
**Consistency:** [score 0-1]
**Overall Confidence in Quality:** [score 0-1]
**Key Strengths:** [bullet points]
**Areas for Improvement:** [bullet points]
**Flags:** [hallucination/topic_drift/none]

---

## JSON Structure:

```json
{{
    "graph_id": "{graph.get('graph_id', 'N/A')}",
    "overall_confidence": 0.75,
    "overall_confidence_explanation": "Why you gave this confidence score",
    
    "scores": {{
        "content_accuracy": 0.8,
        "summary_faithfulness": 0.75,
        "etu_coverage": 0.7,
        "qa_quality": 0.72,
        "qa_groundedness": 0.75,
        "activity_coherence": 0.68,
        "activity_alignment": 0.7,
        "consistency": 0.73,
        "language_fidelity": 0.8,
        "pedagogical_suitability": 0.72
    }},
    
    "etu_analysis": {{
        "identified_etus": ["ETU name 1", "ETU name 2"],
        "total_etus": 2,
        "covered_count": 2,
        "coverage_details": [
            {{"etu": "ETU name", "summary_covers": 0.8, "qa_tests": 0.75, "activity_reinforces": 0.7}}
        ]
    }},
    
    "qa_analysis": [
        {{"index": 0, "groundedness": 0.8, "pedagogical_suitability": 0.75, "bloom_level": "remember", "language_fit": "correct", "issues": null}}
    ],
    
    "language_analysis": {{
        "primary_language": "tamil/telugu/kannada/unknown",
        "script_quality": "good/fair/poor/unknown",
        "language_mismatch": false,
        "notes": "Brief evidence"
    }},
    
    "flags": [],
    "improvement_suggestions": ["Suggestion 1", "Suggestion 2"],
    "key_strengths": ["Strength 1", "Strength 2"]
}}
```
"""


# ============================================================
# PARSER
# ============================================================

def _balanced_json_candidates(text: str) -> list[str]:
    """Return balanced JSON object candidates from arbitrary model text."""
    candidates = []
    in_string = False
    escape = False
    depth = 0
    start = None

    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
                start = None

    return candidates


def _loads_json_candidate(text: str) -> dict:
    """Parse a JSON object, allowing a couple of common LLM formatting slips."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
    return json.loads(cleaned)


def parse_judge_response(raw: str) -> dict:
    """Extract markdown analysis and JSON from judge response."""
    md_start = raw.find("# Educational Graph Analysis")
    if md_start == -1:
        md_start = 0

    fenced_blocks = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        raw,
        flags=re.IGNORECASE | re.DOTALL
    )
    candidates = fenced_blocks + _balanced_json_candidates(raw)
    if not candidates:
        raise ValueError("Could not find JSON in judge response")

    last_error = None
    json_data = None
    json_start = len(raw)
    for candidate in sorted(candidates, key=len, reverse=True):
        try:
            json_data = _loads_json_candidate(candidate)
            json_start = raw.find(candidate)
            break
        except Exception as exc:
            last_error = exc

    if json_data is None:
        raise ValueError(f"Could not parse JSON in judge response: {last_error}")

    markdown_text = raw[md_start:json_start].strip() if json_start >= 0 else raw.strip()
    
    return {
        "analysis": markdown_text,
        "structured": json_data,
        "raw_response": raw
    }


def repair_judge_json(judge: OpenRouterJudgeLLM, raw_response: str, graph_id: str) -> str:
    """Ask the same judge to convert a malformed answer into schema-valid JSON."""
    repair_prompt = f"""
The previous response for graph {graph_id} did not contain parseable JSON.

Convert it into STRICT JSON ONLY. Do not include markdown, comments, or prose.
Use this exact top-level shape:
{{
  "graph_id": "{graph_id}",
  "overall_confidence": 0.0,
  "overall_confidence_explanation": "",
  "scores": {{
    "content_accuracy": 0.0,
    "summary_faithfulness": 0.0,
    "etu_coverage": 0.0,
    "qa_quality": 0.0,
    "qa_groundedness": 0.0,
    "activity_coherence": 0.0,
    "activity_alignment": 0.0,
    "consistency": 0.0,
    "language_fidelity": 0.0,
    "pedagogical_suitability": 0.0
  }},
  "etu_analysis": {{
    "identified_etus": [],
    "total_etus": 0,
    "covered_count": 0,
    "coverage_details": []
  }},
  "qa_analysis": [],
  "language_analysis": {{
    "primary_language": "unknown",
    "script_quality": "unknown",
    "language_mismatch": false,
    "notes": ""
  }},
  "flags": [],
  "improvement_suggestions": [],
  "key_strengths": []
}}

Previous response:
{raw_response[:12000]}
"""
    return judge.generate(
        repair_prompt,
        system="You repair malformed evaluator output into valid JSON only.",
        max_tokens=1800
    )


def _average_score_dict(results: list[dict]) -> dict:
    """Average numeric score fields across judge runs."""
    totals: dict[str, list[float]] = {}
    for result in results:
        for key, value in result.get("scores", {}).items():
            try:
                totals.setdefault(key, []).append(float(value))
            except (TypeError, ValueError):
                pass
    return {
        key: round(sum(values) / len(values), 4)
        for key, values in totals.items()
        if values
    }


def _combine_judge_outputs(output_dir: Path, backends: list[str]) -> None:
    """Combine per-judge JSONL outputs into the canonical judged_graphs.jsonl."""
    by_graph: dict[str, list[dict]] = {}
    for backend in backends:
        path = output_dir / f"judged_graphs_{backend}.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                by_graph.setdefault(record["graph_id"], []).append(record)

    combined_path = output_dir / "judged_graphs.jsonl"
    with open(combined_path, "w", encoding="utf-8") as out_f:
        for graph_id in sorted(by_graph):
            runs = by_graph[graph_id]
            base = runs[0].copy()
            confidences = [float(r.get("overall_confidence", 0.0)) for r in runs]
            avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
            avg_scores = _average_score_dict(runs)
            all_flags = sorted({flag for r in runs for flag in r.get("flags", [])})
            suggestions = []
            strengths = []
            for r in runs:
                suggestions.extend(r.get("improvement_suggestions", []))
                strengths.extend(r.get("key_strengths", []))

            base.update({
                "judge_model": "openrouter/consensus(claude3_haiku,gpt5_1_codex_mini)",
                "judge_backend": "both",
                "judge_runs": [
                    {
                        "backend": r.get("judge_backend"),
                        "judge_model": r.get("judge_model"),
                        "overall_confidence": r.get("overall_confidence"),
                        "scores": r.get("scores", {}),
                        "flags": r.get("flags", []),
                        "analysis_file": r.get("analysis_file")
                    }
                    for r in runs
                ],
                "overall_confidence": avg_conf,
                "confidence_score": avg_conf,
                "scores": avg_scores,
                "edge_scores": avg_scores,
                "flags": all_flags,
                "improvement_suggestions": list(dict.fromkeys(suggestions))[:8],
                "key_strengths": list(dict.fromkeys(strengths))[:8],
                "combined_at": time.strftime("%Y-%m-%dT%H:%M:%S")
            })
            out_f.write(json.dumps(base, ensure_ascii=False) + "\n")

    summary = {
        "judge_model": "openrouter/consensus(claude3_haiku,gpt5_1_codex_mini)",
        "backends": backends,
        "combined_records": len(by_graph),
        "combined_output": str(combined_path),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S")
    }
    with open(output_dir / "judge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Combined {len(by_graph)} graph judgments → {combined_path}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_llm_judge(
    graphs_path: str,
    output_dir: str,
    llm_backend: str = DEFAULT_JUDGE_BACKEND,
    max_graphs: Optional[int] = None,
    delay_seconds: float = 1.5,
    resume: bool = True,
    output_name: Optional[str] = None
):
    graphs_path = Path(graphs_path)
    output_dir  = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if llm_backend == "both":
        for backend in SINGLE_JUDGE_BACKENDS:
            run_llm_judge(
                graphs_path=str(graphs_path),
                output_dir=str(output_dir),
                llm_backend=backend,
                max_graphs=max_graphs,
                delay_seconds=delay_seconds,
                resume=resume,
                output_name=f"judged_graphs_{backend}.jsonl"
            )
        _combine_judge_outputs(output_dir, SINGLE_JUDGE_BACKENDS)
        return

    # Load graphs
    graphs = []
    with open(graphs_path) as f:
        for line in f:
            try:
                graphs.append(json.loads(line))
            except Exception:
                pass

    if max_graphs:
        graphs = graphs[:max_graphs]
    
    log.info(f"Loaded {len(graphs)} graphs")

    # Output files
    judged_path = output_dir / (output_name or "judged_graphs.jsonl")
    analysis_dir = output_dir / "analyses" / llm_backend
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    # Load already-judged IDs if resuming
    judged_ids = set()
    if resume and judged_path.exists():
        with open(judged_path) as f:
            for line in f:
                try:
                    judged_ids.add(json.loads(line)["graph_id"])
                except Exception:
                    pass

    judge = OpenRouterJudgeLLM(llm_backend)
    log.info(f"Judge model: {judge.name}")

    stats = {"success": 0, "error": 0, "high_confidence": 0, "low_confidence": 0}
    confidence_scores = []

    with open(judged_path, "a", encoding="utf-8") as out_f:

        for i, graph in enumerate(graphs):
            gid = graph["graph_id"]
            if gid in judged_ids:
                continue

            log.info(f"[{i+1}/{len(graphs)}] Judging {gid}")

            try:
                graph_text = format_graph_for_prompt(graph)
                judge_prompt = build_judge_prompt(graph_text, graph)

                # Get judge response
                raw_response = judge.generate(
                    judge_prompt, system=JUDGE_SYSTEM, max_tokens=3500
                )

                # Parse response. Some models occasionally return prose around
                # the JSON, so do one repair pass before marking the graph failed.
                try:
                    parsed = parse_judge_response(raw_response)
                except Exception as parse_error:
                    raw_dir = output_dir / "raw_judge_responses" / llm_backend
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    raw_file = raw_dir / f"{gid}_raw.txt"
                    with open(raw_file, "w", encoding="utf-8") as rf:
                        rf.write(raw_response)
                    log.warning(
                        f"  JSON parse failed ({parse_error}); saved raw response "
                        f"and requesting JSON repair"
                    )
                    repaired_response = repair_judge_json(judge, raw_response, gid)
                    with open(raw_dir / f"{gid}_repaired.txt", "w", encoding="utf-8") as rf:
                        rf.write(repaired_response)
                    parsed = parse_judge_response(repaired_response)

                structured = parsed["structured"]
                analysis = parsed["analysis"]

                # Extract overall confidence
                overall_conf = float(structured.get("overall_confidence", 0.5))
                confidence_scores.append(overall_conf)

                # Create result
                scores = structured.get("scores", {})

                result = {
                    "graph_id": gid,
                    "source_type": graph.get("source_type", "unknown"),
                    "judge_model": judge.name,
                    "judge_backend": llm_backend,
                    "overall_confidence": overall_conf,
                    "confidence_score": overall_conf,  # compatibility with report generator
                    "confidence_explanation": structured.get("overall_confidence_explanation", ""),
                    
                    # Transparent simplified scores
                    "scores": scores,
                    "edge_scores": scores,  # compatibility with old report charts
                    "etu_analysis": structured.get("etu_analysis", {}),
                    "qa_analysis": structured.get("qa_analysis", []),
                    "language_analysis": structured.get("language_analysis", {}),
                    
                    # Recommendations
                    "flags": structured.get("flags", []),
                    "improvement_suggestions": structured.get("improvement_suggestions", []),
                    "key_strengths": structured.get("key_strengths", []),
                    "analysis_file": str(analysis_dir / f"{gid}_analysis.md"),
                    
                    # Keep original graph so downstream report export can recover QA/activity text.
                    "graph_with_scores": graph,
                    "judged_at": time.strftime("%Y-%m-%dT%H:%M:%S")
                }

                # Save to JSONL
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

                # Also save markdown analysis separately for easy reading
                analysis_file = analysis_dir / f"{gid}_analysis.md"
                with open(analysis_file, "w", encoding="utf-8") as af:
                    af.write(analysis)
                    af.write("\n\n---\n## Structured Scores\n```json\n")
                    af.write(json.dumps(structured, indent=2, ensure_ascii=False))
                    af.write("\n```\n")

                stats["success"] += 1
                if overall_conf >= 0.7:
                    stats["high_confidence"] += 1
                else:
                    stats["low_confidence"] += 1

                log.info(f"  ✓ confidence: {overall_conf:.2f}")
                time.sleep(delay_seconds)

            except Exception as e:
                log.error(f"  ✗ Error: {e}")
                stats["error"] += 1
                time.sleep(delay_seconds)

    # Save summary
    if confidence_scores:
        stats["avg_confidence"] = round(sum(confidence_scores) / len(confidence_scores), 4)

    summary = {
        "judge_model": judge.name,
        "stats": stats,
        "analysis_directory": str(analysis_dir),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S")
    }
    
    summary_name = "judge_summary.json" if not output_name else f"judge_summary_{llm_backend}.json"
    with open(output_dir / summary_name, "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"\n{'='*60}")
    log.info(f"Judging Complete!")
    log.info(f"  Output: {judged_path}")
    log.info(f"  Analyses: {analysis_dir}")
    log.info(f"  Summary: {output_dir / summary_name}")
    log.info(f"  Stats: {stats}")
    log.info(f"{'='*60}")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-as-Judge - Transparent Reasoning Edition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Judge backends (--backend):
  both             Run Claude 3 Haiku and GPT-5.1 Codex Mini, then average into consensus
  claude3_haiku    Anthropic Claude 3 Haiku
  gpt5_1_codex_mini OpenAI GPT-5.1 Codex Mini

Environment:
  export OPENROUTER_API_KEY=sk-or-...

Output:
  - judged_graphs.jsonl: Scores in JSON format
  - analyses/: Markdown analysis for each graph (human-readable)
  - judge_summary.json: Overall statistics
"""
    )
    parser.add_argument("--graphs",  default="output/graph_analysis/consistency_graphs.jsonl")
    parser.add_argument("--output",  default="output/graph_analysis")
    parser.add_argument("--backend", default=DEFAULT_JUDGE_BACKEND,
                        choices=["both"] + list(OPENROUTER_JUDGE_MODELS.keys()))
    parser.add_argument("--max",     type=int,   default=None)
    parser.add_argument("--delay",   type=float, default=1.5)
    parser.add_argument("--no-resume", action="store_true")

    args = parser.parse_args()

    run_llm_judge(
        graphs_path=args.graphs,
        output_dir=args.output,
        llm_backend=args.backend,
        max_graphs=args.max,
        delay_seconds=args.delay,
        resume=not args.no_resume
    )
