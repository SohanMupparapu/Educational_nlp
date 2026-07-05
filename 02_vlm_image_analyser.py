"""
Advanced Indian-Language VLM Pipeline (OpenRouter Edition)
===========================================================

All VLM models are served via OpenRouter's vision API.

Supported VLM Models (--backend choices)
-----------------------------------------
  gemma4_31b        → google/gemma-4-31b-it
  gpt4o_mini        → openai/gpt-4o-mini
  grok4_3           → x-ai/grok-4.3
  gemini2_5_flash   → google/gemini-2.5-flash  [DEFAULT]

Environment Variable
--------------------
  export OPENROUTER_API_KEY=your_key_here

Example
-------
  python 02_vlm_image_analyser.py \\
      --backend gemini2_5_flash \\
      --image-dir output/image_processed
"""

import os, re, json, time, base64, logging, argparse, io
from pathlib import Path
from typing import Optional

import requests
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ============================================================
# OPENROUTER MODEL REGISTRY
# ============================================================

OPENROUTER_VLM_MODELS = {
   
    "gemma4_31b": {
        "model_id":    "google/gemma-4-31b-it",
        "display_name":"Gemma 4 31B IT",
        "max_tokens":  4096,
        "notes":       "Google Gemma 4 31B Instruct multimodal model"
    },
    "gpt4o_mini": {
        "model_id":    "openai/gpt-4o-mini",
        "display_name":"GPT-4o Mini",
        "max_tokens":  4096,
        "notes":       "OpenAI GPT-4o Mini multimodal model"
    },
    "grok4_3": {
        "model_id":    "x-ai/grok-4.3",
        "display_name":"Grok 4.3",
        "max_tokens":  4096,
        "notes":       "xAI Grok 4.3"
    },
    "gemini2_5_flash": {
        "model_id":    "google/gemini-2.5-flash",
        "display_name":"Gemini 2.5 Flash",
        "max_tokens":  8192,
        "notes":       "Google fastest Gemini with vision — recommended default"
    },
}

DEFAULT_VLM_BACKEND = "gemini2_5_flash"

# ============================================================
# OPENROUTER VLM CLIENT
# ============================================================

class OpenRouterVLM:
    OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, backend: str = DEFAULT_VLM_BACKEND):
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not set. "
                "Run: export OPENROUTER_API_KEY=sk-or-..."
            )
        if backend not in OPENROUTER_VLM_MODELS:
            raise ValueError(
                f"Unknown VLM backend '{backend}'. "
                f"Choices: {', '.join(OPENROUTER_VLM_MODELS.keys())}"
            )
        self.backend_key  = backend
        self.config       = OPENROUTER_VLM_MODELS[backend]
        self.model_id     = self.config["model_id"]
        self.display_name = self.config["display_name"]
        self.max_tokens   = self.config["max_tokens"]
        log.info(f"OpenRouter VLM — {self.display_name} ({self.model_id})")

    @staticmethod
    def _encode_image(image_path: str) -> str:
        img = Image.open(image_path).convert("RGB")
        max_dim = 1568
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def analyze(self, image_path: str, prompt: str) -> str:
        data_uri = self._encode_image(image_path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text",      "text": prompt}
            ]
        }]
        payload = {
            "model":      self.model_id,
            "messages":   messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.2,
        }
        if self.config.get("reasoning"):
            payload["reasoning"] = self.config["reasoning"]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://edu-pipeline.local",
            "X-Title":       "EDU-Pipeline-VLM"
        }
        resp = requests.post(
            self.OPENROUTER_API_URL, headers=headers, json=payload, timeout=120
        )
        if resp.status_code != 200:
            log.error(f"OpenRouter {resp.status_code}: {resp.text[:400]}")
            resp.raise_for_status()
        data    = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"Empty choices: {data}")
        choice = choices[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        if not content:
            finish_reason = choice.get("finish_reason") or choice.get("native_finish_reason")
            if finish_reason == "length" and message.get("reasoning"):
                raise ValueError(
                    "OpenRouter returned reasoning tokens but no final content "
                    f"for {self.model_id}; the model hit its output limit before "
                    "producing JSON. Try a larger max_tokens budget, reduce the "
                    "prompt/JSON size, or use --backend gemini2_5_flash."
                )
            raise ValueError(f"Empty content: {data}")
        usage = data.get("usage", {})
        if usage:
            log.debug(
                f"  Tokens — in:{usage.get('prompt_tokens','?')} "
                f"out:{usage.get('completion_tokens','?')}"
            )
        return content



def get_vlm_backend(backend: str):
    return OpenRouterVLM(backend=backend)


# ============================================================
# ANALYSIS PROMPT
# ============================================================

ANALYSIS_PROMPT = """
You are an expert educational VLM specialised in:
- Telugu, Tamil, Kannada and other Indic scripts
- Indian educational textbooks (grades 1-10)

TASK: Analyse the textbook image carefully.

1. Extract ALL visible text accurately (including Indic scripts).
2. Understand image content deeply.
3. Extract the ACTUAL EDUCATIONAL TOPIC UNITS (ETUs) — the specific learning objectives or skills.
   Do NOT return broad labels like "Tamil", "Vocabulary", or "Primary Education".
   Instead, extract granular learning units like:
   - "word completion"
   - "object-word association"
   - "pronunciation reinforcement"
   - "reading comprehension"
   - "fill-in-the-blank reasoning"
   These become the "educational_topic_units" list.
4. Generate educational QA pairs grounded in the image.
5. Suggest one classroom activity with a precise activity category.

QA RULES:
- Generate only grounded QA pairs supported by the image.
- Use questions that reflect textbook content, not the script or language name.
- STOP when evidence is weak, confidence drops below 0.70, or the content becomes repetitive.
- Each pair needs: question, answer, type, confidence (0-1), bloom_level, reasoning.

ACTIVITY RULES:
- Choose one of these top-level activity categories exactly:
  Grammar, Factual Knowledge, Author-related metadata question,
  General Factual Knowledge, Cultural & Historical Heritage,
  Vocabulary, Linguistic Forms, Figurative Language,
  Reasoning, Literature & Poetics, Creative Writing
- Also provide one Bloom's taxonomy level for the activity: remember, understand,
  apply, analyze, evaluate, or create.
- Describe how the activity uses thinking skills and why that Bloom level applies.

LANGUAGE RULE:
- Each image contains only one primary language. Use that single language context.
- Do not treat the script or language name as the lesson topic.

Return STRICT JSON ONLY — no markdown fences, no preamble.

{
  "image_text": "...",
  "image_content": "...",
  "subject": "...",
  "language": "...",
  "grade_level": "...",
  "educational_topic_units": [
    "word completion",
    "object-word association",
    "reading aloud practice"
  ],
  "qa_pairs": [
    {
      "question":"...",
      "answer":"...",
      "type":"...",
      "confidence":0.9,
      "bloom_level":"...",
      "reasoning":"..."
    }
  ],
  "activity": {
    "title":"...",
    "category":"...",
    "type":"...",
    "instructions":"...",
    "duration_minutes":30,
    "learning_objective":"...",
    "bloom_level":"..."
  }
}
"""


# ============================================================
# HELPERS
# ============================================================

def parse_vlm_response(raw: str):
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```", "", raw).strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1:
        raise ValueError("No JSON in VLM response")
    return json.loads(raw[start:end])


def remove_duplicate_questions(qa_pairs):
    seen, filtered = set(), []
    for qa in qa_pairs:
        q = qa.get("question", "").strip().lower()
        if q not in seen:
            seen.add(q)
            filtered.append(qa)
    return filtered


def detect_confidence_collapse(qa_pairs, collapse_ratio=0.7):
    if len(qa_pairs) <= 1:
        return qa_pairs
    filtered, prev_conf = [], None
    for qa in qa_pairs:
        conf = float(qa.get("confidence", 0) or 0)
        if prev_conf is not None and conf < prev_conf * collapse_ratio:
            log.info(f"Confidence collapse: {prev_conf:.2f} -> {conf:.2f} — stopping")
            break
        filtered.append(qa)
        prev_conf = conf
    return filtered


def filter_qa_pairs(parsed: dict, threshold: float = 0.5):
    cleaned = []
    for qa in parsed.get("qa_pairs", []):
        conf = float(qa.get("confidence", 0) or 0)
        if conf >= threshold:
            cleaned.append({
                "question":    qa.get("question"),
                "answer":      qa.get("answer"),
                "type":        qa.get("type"),
                "confidence":  conf,
                "bloom_level": qa.get("bloom_level"),
                "reasoning":   qa.get("reasoning"),
                "category":    qa.get("category")
            })
    cleaned = sorted(cleaned, key=lambda x: x["confidence"], reverse=True)
    cleaned = remove_duplicate_questions(cleaned)
    cleaned = detect_confidence_collapse(cleaned)
    parsed["qa_pairs"] = cleaned
    return parsed


# ============================================================
# MAIN PIPELINE
# ============================================================

def analyze_images(
    image_dir: str,
    output_dir: str,
    vlm_backend: str = DEFAULT_VLM_BACKEND,
    confidence_threshold: float = 0.5,
    max_images: Optional[int] = None,
    delay_seconds: float = 1.0,
    resume: bool = True
):
    image_dir  = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "vlm_results.jsonl"
    processed    = set()
    if resume and results_path.exists():
        with open(results_path) as f:
            for line in f:
                try:
                    processed.add(json.loads(line)["image_file"])
                except Exception:
                    pass

    vlm = get_vlm_backend(vlm_backend)

    image_files = sorted([
        p for p in image_dir.glob("*")
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ])
    if max_images:
        image_files = image_files[:max_images]

    log.info(
        f"{len(image_files)} images | "
        f"backend={vlm.display_name} ({vlm.model_id})"
    )

    stats = {"success": 0, "error": 0, "skipped": 0}

    with open(results_path, "a", encoding="utf-8") as out_f:
        for idx, img_path in enumerate(image_files):
            if img_path.name in processed:
                stats["skipped"] += 1
                continue

            log.info(f"[{idx+1}/{len(image_files)}] {img_path.name}")
            try:
                raw = vlm.analyze(str(img_path), ANALYSIS_PROMPT)
                parsed = parse_vlm_response(raw)
                parsed = filter_qa_pairs(parsed, confidence_threshold)
                record = {
                    "image_file":  img_path.name,
                    "image_path":  str(img_path),
                    "source_type": "image",
                    "vlm_model":   vlm.model_id,
                    "vlm_backend": vlm_backend,
                    "timestamp":   time.strftime("%Y-%m-%dT%H:%M:%S"),
                    **parsed
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                stats["success"] += 1
                log.info(f"  ✓ {len(parsed['qa_pairs'])} QA pairs")
            except Exception as e:
                stats["error"] += 1
                log.error(f"  ✗ {img_path.name}: {e}")
            time.sleep(delay_seconds)

    summary = {
        "backend": vlm_backend,
        "model_id": vlm.model_id,
        "stats": stats,
        "confidence_threshold": confidence_threshold,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S")
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"VLM analysis complete — {stats}")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Indian Language VLM Pipeline — OpenRouter Edition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {k:<18} {v['display_name']}"
            for k, v in OPENROUTER_VLM_MODELS.items()
        )
    )
    parser.add_argument("--image-dir",            default="output/image_processed")
    parser.add_argument("--output",               default="output/qa_pairs")
    parser.add_argument("--backend",              default=DEFAULT_VLM_BACKEND,
                        choices=list(OPENROUTER_VLM_MODELS.keys()))
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--max",                  type=int,   default=None)
    parser.add_argument("--delay",                type=float, default=1.0)
    parser.add_argument("--no-resume",            action="store_true")
    args = parser.parse_args()

    analyze_images(
        image_dir=args.image_dir,
        output_dir=args.output,
        vlm_backend=args.backend,
        confidence_threshold=args.confidence_threshold,
        max_images=args.max,
        delay_seconds=args.delay,
        resume=not args.no_resume
    )
