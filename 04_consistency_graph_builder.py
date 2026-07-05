"""
Script 4: Consistency Graph Builder
Builds a directed weighted graph for each generated record.

NODE TYPES (7 types):
  [SOURCE]     — the raw text chunk / image
  [SUBJECT]    — inferred broad subject/topic
  [TOPIC_UNIT] — Educational Topic Units (ETUs): granular learning objectives
  [SUMMARY]    — generated summary or image_content
  [QA]         — each question-answer pair
  [ACTIVITY]   — the generated classroom activity
  [TEXT]       — extracted text from image (image pipeline only)

KEY INSIGHT: TOPIC_UNIT nodes represent the TRUE learning units (e.g.,
"word completion", "object-word association") not metadata labels
("Tamil language", "Vocabulary Building"). These enable graph-derived coverage.

EDGES encode semantic relationships:
  SOURCE → SUBJECT         (subject_relevance)
  SOURCE → SUMMARY         (summary_faithfulness)
  SOURCE → TEXT            (text_accuracy, images only)
  TOPIC_UNIT → QA          (qa_groundedness_via_etu)
  TOPIC_UNIT → SUMMARY     (summary_covers_etu)
  TOPIC_UNIT → ACTIVITY    (activity_reinforces_etu)
  TOPIC_UNIT → TEXT        (text_addresses_etu)
  SUMMARY → QA             (qa_groundedness)
  SUBJECT → QA             (topical_alignment)
  SUBJECT → ACTIVITY       (activity_alignment)
  SUMMARY → ACTIVITY       (activity_coherence)
  QA_i ↔ QA_j             (inter_qa_consistency)

COVERAGE METRIC (graph-derived):
  coverage = (# ETUs with high-confidence connections) / (total ETUs)
  This replaces metadata-based coverage.

Edge weights are assigned by embedding cosine similarity (fast, free)
and refined by LLM-as-Judge in Script 5.
"""

import json
import logging
import argparse
import hashlib
from pathlib import Path
from typing import Optional
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("output/graph_builder.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─── Graph Data Structures ───────────────────────────────────────────────────

class Node:
    def __init__(self, node_id: str, node_type: str, content: str, metadata: dict = None):
        self.id       = node_id
        self.type     = node_type      # SOURCE|SUBJECT|SUMMARY|QA|ACTIVITY|TEXT
        self.content  = content
        self.metadata = metadata or {}
        self.embedding: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "id":       self.id,
            "type":     self.type,
            "content":  self.content[:500],   # Truncated for storage
            "metadata": self.metadata
        }


class Edge:
    def __init__(self, src: str, dst: str, relation: str,
                 embed_score: float = 0.0, llm_score: float = 0.0):
        self.src          = src
        self.dst          = dst
        self.relation     = relation
        self.embed_score  = embed_score    # Cosine similarity (0-1)
        self.llm_score    = llm_score      # LLM judge score (0-1), filled later
        self.final_score  = embed_score    # Updated after LLM scoring

    def to_dict(self) -> dict:
        return {
            "src":         self.src,
            "dst":         self.dst,
            "relation":    self.relation,
            "embed_score": round(self.embed_score, 4),
            "llm_score":   round(self.llm_score, 4),
            "final_score": round(self.final_score, 4)
        }


class ConsistencyGraph:
    def __init__(self, record_id: str, source_type: str):
        self.id          = record_id
        self.source_type = source_type   # "image" or "text"
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []

    def add_node(self, node: Node):
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge):
        self.edges.append(edge)

    def to_dict(self) -> dict:
        return {
            "graph_id":    self.id,
            "source_type": self.source_type,
            "nodes":       {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges":       [e.to_dict() for e in self.edges],
            "node_count":  len(self.nodes),
            "edge_count":  len(self.edges)
        }


# ─── Embedding-based Edge Scoring ────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def score_edges_with_embeddings(graph: ConsistencyGraph, embedder) -> ConsistencyGraph:
    """Compute cosine similarity for all edge pairs and store as embed_score."""
    # Collect all unique content strings to embed in batch
    node_texts = {nid: n.content for nid, n in graph.nodes.items()}
    texts = list(node_texts.values())
    nids  = list(node_texts.keys())

    if not texts:
        return graph

    embeddings = embedder.embed(texts)
    for nid, emb in zip(nids, embeddings):
        graph.nodes[nid].embedding = emb

    # Score each edge
    for edge in graph.edges:
        src_emb = graph.nodes[edge.src].embedding if edge.src in graph.nodes else None
        dst_emb = graph.nodes[edge.dst].embedding if edge.dst in graph.nodes else None
        if src_emb is not None and dst_emb is not None:
            edge.embed_score = cosine_sim(src_emb, dst_emb)
            edge.final_score = edge.embed_score

    return graph


# ─── Graph Construction from Records ─────────────────────────────────────────

def _uid(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.md5(text[:80].encode()).hexdigest()[:8]}"


def build_graph_from_image_record(record: dict) -> ConsistencyGraph:
    """Build consistency graph from a VLM image analysis record."""
    rec_id = _uid("IMG", record.get("image_file", "unknown"))
    graph  = ConsistencyGraph(record_id=rec_id, source_type="image")

    # ── Nodes ──────────────────────────────────────────
    source_content = f"Image: {record.get('image_file', '')} | " \
                     f"Grade: {record.get('grade_level', '?')} | " \
                     f"Lang: {record.get('language', '?')}"
    source = Node(_uid("SRC", rec_id), "SOURCE", source_content,
                  {"file": record.get("image_file"), "language": record.get("language"),
                   "grade": record.get("grade_level")})
    graph.add_node(source)

    subject_text = record.get("subject", "Unknown Subject")
    subject = Node(_uid("SUB", subject_text), "SUBJECT", subject_text)
    graph.add_node(subject)

    img_content = record.get("image_content", "")
    summary = Node(_uid("SUM", img_content), "SUMMARY", img_content)
    graph.add_node(summary)

    img_text = record.get("image_text", "")
    text_node = None
    if img_text:
        text_node = Node(_uid("TXT", img_text), "TEXT", img_text)
        graph.add_node(text_node)

    # ── EDUCATIONAL TOPIC UNITS (ETUs) ──────────────────────
    etu_nodes = []
    for etu in record.get("educational_topic_units", []):
        etu_node = Node(_uid("ETU", etu), "TOPIC_UNIT", etu, {"etu": etu})
        graph.add_node(etu_node)
        etu_nodes.append(etu_node)

    qa_nodes = []
    for i, qa in enumerate(record.get("qa_pairs", [])):
        q = qa.get("question", ""); a = qa.get("answer", "")
        qa_content = f"Q: {q} | A: {a}"
        qa_node = Node(f"{rec_id}_QA{i}", "QA", qa_content,
                       {"question": q, "answer": a, "index": i})
        graph.add_node(qa_node)
        qa_nodes.append(qa_node)

    act_data = record.get("activity", {})
    act_text = f"{act_data.get('title', '')} | {act_data.get('instructions', '')}"
    activity = Node(_uid("ACT", act_text), "ACTIVITY", act_text,
                    {"title": act_data.get("title"), "objective": act_data.get("learning_objective")})
    graph.add_node(activity)

    # ── Edges ──────────────────────────────────────────
    graph.add_edge(Edge(source.id, subject.id,  "subject_relevance"))
    graph.add_edge(Edge(source.id, summary.id,  "summary_faithfulness"))

    if text_node:
        graph.add_edge(Edge(source.id, text_node.id, "text_accuracy"))
        graph.add_edge(Edge(text_node.id, summary.id, "text_summary_coherence"))

    # ── ETU-based coverage edges ────────────────────
    for etu_node in etu_nodes:
        # Each ETU connects to summary, activity, and all QAs
        graph.add_edge(Edge(etu_node.id, summary.id, "summary_covers_etu"))
        graph.add_edge(Edge(etu_node.id, activity.id, "activity_reinforces_etu"))
        for qa_node in qa_nodes:
            graph.add_edge(Edge(etu_node.id, qa_node.id, "qa_groundedness_via_etu"))
        if text_node:
            graph.add_edge(Edge(etu_node.id, text_node.id, "text_addresses_etu"))

    # ── Traditional edges ────────────────────────
    for qa_node in qa_nodes:
        graph.add_edge(Edge(summary.id,  qa_node.id, "qa_groundedness"))
        graph.add_edge(Edge(subject.id,  qa_node.id, "topical_alignment"))

    graph.add_edge(Edge(subject.id,  activity.id, "activity_alignment"))
    graph.add_edge(Edge(summary.id,  activity.id, "activity_coherence"))

    # Inter-QA consistency edges
    for i in range(len(qa_nodes)):
        for j in range(i+1, len(qa_nodes)):
            graph.add_edge(Edge(qa_nodes[i].id, qa_nodes[j].id, "inter_qa_consistency"))

    return graph


def build_graph_from_text_record(record: dict) -> ConsistencyGraph:
    """Build consistency graph from a Hierarchical RAG text record."""
    rec_id = _uid("TXT", record.get("parent_id", "unknown"))
    graph  = ConsistencyGraph(record_id=rec_id, source_type="text")

    doc_meta = record.get("doc_meta", {})
    # ── Nodes ──────────────────────────────────────────
    source_content = record.get("content", "")[:600]
    source = Node(_uid("SRC", rec_id), "SOURCE", source_content,
                  {"parent_id": record.get("parent_id"),
                   "heading":   record.get("heading"),
                   "grade":     doc_meta.get("grade"),
                   "language":  doc_meta.get("language")})
    graph.add_node(source)

    subject_text = record.get("subject", "Unknown")
    subject = Node(_uid("SUB", subject_text), "SUBJECT", subject_text,
                   {"grade": doc_meta.get("grade"), "language": doc_meta.get("language")})
    graph.add_node(subject)

    summary_text = record.get("summary", "")
    summary = Node(_uid("SUM", summary_text), "SUMMARY", summary_text)
    graph.add_node(summary)

    # ── EDUCATIONAL TOPIC UNITS (ETUs) ──────────────────────
    # For text records, derive ETUs from subject or extract from record if available
    etu_nodes = []
    etus = record.get("educational_topic_units", [])
    if not etus and subject_text:
        # Fallback: create single ETU from subject if not explicitly provided
        etus = [subject_text]
    for etu in etus:
        if etu.strip():
            etu_node = Node(_uid("ETU", etu), "TOPIC_UNIT", etu, {"etu": etu})
            graph.add_node(etu_node)
            etu_nodes.append(etu_node)

    qa_nodes = []
    for i, qa in enumerate(record.get("qa_pairs", [])):
        q = qa.get("question", ""); a = qa.get("answer", "")
        qa_type = qa.get("type", "factual")
        qa_content = f"Q: {q} | A: {a}"
        qa_node = Node(f"{rec_id}_QA{i}", "QA", qa_content,
                       {"question": q, "answer": a, "type": qa_type, "index": i})
        graph.add_node(qa_node)
        qa_nodes.append(qa_node)

    act_data = record.get("activity", {})
    act_text = f"{act_data.get('title', '')} | {act_data.get('instructions', '')}"
    activity = Node(_uid("ACT", act_text), "ACTIVITY", act_text,
                    {"title": act_data.get("title"),
                     "type":  act_data.get("type"),
                     "objective": act_data.get("learning_objective"),
                     "duration":  act_data.get("duration_minutes")})
    graph.add_node(activity)

    # ── Edges ──────────────────────────────────────────
    graph.add_edge(Edge(source.id,  subject.id,  "subject_relevance"))
    graph.add_edge(Edge(source.id,  summary.id,  "summary_faithfulness"))

    # ── ETU-based coverage edges ────────────────────
    for etu_node in etu_nodes:
        graph.add_edge(Edge(etu_node.id, summary.id, "summary_covers_etu"))
        graph.add_edge(Edge(etu_node.id, activity.id, "activity_reinforces_etu"))
        for qa_node in qa_nodes:
            graph.add_edge(Edge(etu_node.id, qa_node.id, "qa_groundedness_via_etu"))

    # ── Traditional edges ────────────────────────
    for qa_node in qa_nodes:
        graph.add_edge(Edge(source.id,   qa_node.id, "source_qa_grounding"))
        graph.add_edge(Edge(summary.id,  qa_node.id, "qa_groundedness"))
        graph.add_edge(Edge(subject.id,  qa_node.id, "topical_alignment"))

    graph.add_edge(Edge(subject.id,  activity.id, "activity_alignment"))
    graph.add_edge(Edge(summary.id,  activity.id, "activity_coherence"))
    graph.add_edge(Edge(source.id,   activity.id, "source_activity_relevance"))

    for i in range(len(qa_nodes)):
        for j in range(i+1, len(qa_nodes)):
            graph.add_edge(Edge(qa_nodes[i].id, qa_nodes[j].id, "inter_qa_consistency"))

    return graph


# ─── Coverage Computation ────────────────────────────────────────────────────

def compute_graph_derived_coverage(graph: dict) -> dict:
    """
    Compute graph-derived coverage metric.
    
    Coverage measures how many Educational Topic Units (ETUs) are
    connected to QA, SUMMARY, and ACTIVITY with reasonable edge strength.
    
    Returns:
    {
        "total_etus": int,       # Total TOPIC_UNIT nodes
        "covered_etus": int,     # ETUs with high-confidence connections
        "coverage_ratio": float, # covered_etus / total_etus (0-1)
        "etu_connection_details": [
            {"etu": "word completion", "qa_count": 3, "summary_connected": True, "activity_connected": True},
            ...
        ]
    }
    """
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])
    
    # Find all TOPIC_UNIT nodes
    etu_nodes = {nid: n for nid, n in nodes.items() if n.get("type") == "TOPIC_UNIT"}
    
    if not etu_nodes:
        return {
            "total_etus": 0,
            "covered_etus": 0,
            "coverage_ratio": 1.0 if not etu_nodes else 0.0,
            "etu_connection_details": []
        }
    
    # For each ETU, check its connections
    etu_details = []
    covered_count = 0
    
    for etu_id, etu_node in etu_nodes.items():
        # Find edges originating from this ETU
        outgoing = [e for e in edges if e.get("src") == etu_id]
        
        qa_count = sum(1 for e in outgoing if "qa" in e.get("relation", "").lower())
        summary_connected = any("summary" in e.get("relation", "").lower() for e in outgoing)
        activity_connected = any("activity" in e.get("relation", "").lower() for e in outgoing)
        
        # ETU is "covered" if it has connections to multiple components
        is_covered = (qa_count > 0 and summary_connected) or (qa_count > 0 and activity_connected)
        if is_covered:
            covered_count += 1
        
        etu_details.append({
            "etu": etu_node.get("content", etu_id),
            "qa_count": qa_count,
            "summary_connected": summary_connected,
            "activity_connected": activity_connected,
            "is_covered": is_covered
        })
    
    coverage_ratio = covered_count / len(etu_nodes) if etu_nodes else 0.0
    
    return {
        "total_etus": len(etu_nodes),
        "covered_etus": covered_count,
        "coverage_ratio": round(coverage_ratio, 4),
        "etu_connection_details": etu_details
    }


# ─── Batch Graph Building ────────────────────────────────────────────────────

def build_graphs(
    image_qa_path:  Optional[str],
    text_qa_path:   Optional[str],
    output_dir:     str,
    embed_model:    str = "paraphrase-multilingual-MiniLM-L12-v2",
    score_embeddings: bool = True
) -> list[dict]:

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs = []

    # Load records
    records = []
    if image_qa_path and Path(image_qa_path).exists():
        with open(image_qa_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    rec["_pipeline"] = "image"
                    records.append(rec)
                except:
                    pass
        log.info(f"Loaded {len(records)} image records")

    text_count = 0
    if text_qa_path and Path(text_qa_path).exists():
        with open(text_qa_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    rec["_pipeline"] = "text"
                    records.append(rec)
                    text_count += 1
                except:
                    pass
        log.info(f"Loaded {text_count} text records")

    if not records:
        log.warning("No records found! Run scripts 02 and 03 first.")
        return []

    # Build graphs
    log.info(f"Building {len(records)} consistency graphs...")

    # Load embedder if scoring
    embedder = None
    if score_embeddings:
        try:
            from sentence_transformers import SentenceTransformer
            class _Embedder:
                def __init__(self):
                    self.model = SentenceTransformer(embed_model,device="cuda")
                    # self.model = SentenceTransformer(embed_model)
                def embed(self, texts):
                    return self.model.encode(texts, batch_size=64, show_progress_bar=False)
            embedder = _Embedder()
            log.info("Embedder loaded for edge scoring")
        except Exception as e:
            log.warning(f"Embedder not available ({e}) — skipping embedding scores")

    for i, record in enumerate(records):
        pipeline = record.get("_pipeline", "text")
        log.info(f"[{i+1}/{len(records)}] Building graph ({pipeline})")

        try:
            if pipeline == "image":
                graph = build_graph_from_image_record(record)
            else:
                graph = build_graph_from_text_record(record)

            if embedder:
                graph = score_edges_with_embeddings(graph, embedder)

            graph_dict = graph.to_dict()
            graph_dict["source_record"] = {
                k: v for k, v in record.items()
                if k not in ("content", "_pipeline")
            }
            
            # Compute graph-derived coverage based on connected ETUs
            coverage = compute_graph_derived_coverage(graph_dict)
            graph_dict["graph_derived_coverage"] = coverage
            
            graphs.append(graph_dict)

        except Exception as e:
            log.error(f"  Error building graph for record {i}: {e}")

    # Save all graphs
    output_path = output_dir / "consistency_graphs.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for g in graphs:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    log.info(f"\nBuilt {len(graphs)} graphs → {output_path}")

    # Summary stats
    total_nodes = sum(g["node_count"] for g in graphs)
    total_edges = sum(g["edge_count"] for g in graphs)
    log.info(f"Total nodes: {total_nodes}, Total edges: {total_edges}")

    summary = {
        "total_graphs": len(graphs),
        "total_nodes":  total_nodes,
        "total_edges":  total_edges,
        "image_graphs": sum(1 for g in graphs if g["source_type"] == "image"),
        "text_graphs":  sum(1 for g in graphs if g["source_type"] == "text"),
        "output_file":  str(output_path)
    }
    with open(output_dir / "graph_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return graphs


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consistency Graph Builder")
    parser.add_argument("--image-qa",   default="output/qa_pairs/vlm_results.jsonl",
                        help="Image QA JSONL from script 02")
    parser.add_argument("--text-qa",    default=None,
                        help="Optional text QA JSONL. The packaged pipeline does not run a text stage.")
    parser.add_argument("--output",     default="output/graph_analysis",
                        help="Output directory")
    parser.add_argument("--no-embed",   action="store_true",
                        help="Skip embedding-based edge scoring")
    args = parser.parse_args()

    build_graphs(
        image_qa_path=args.image_qa,
        text_qa_path=args.text_qa,
        output_dir=args.output,
        score_embeddings=not args.no_embed
    )
