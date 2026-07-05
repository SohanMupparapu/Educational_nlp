#!/usr/bin/env python3
"""
Language-wise Statistics Generator
===================================

Generates comprehensive statistics for Tamil and Telugu educational materials.

Usage:
    python generate_language_statistics.py
    python generate_language_statistics.py --judged /path/to/judged_graphs.jsonl
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev, median
from typing import Optional


def load_judged_graphs(jsonl_path: Path) -> list[dict]:
    """Load judged graphs from JSONL file."""
    graphs = []
    with open(jsonl_path) as f:
        for line in f:
            try:
                graphs.append(json.loads(line))
            except Exception:
                pass
    return graphs


def extract_language(graph: dict) -> str:
    """Extract language from graph metadata."""
    # Try multiple sources
    if "source_record" in graph:
        lang = graph["source_record"].get("language", "").strip()
        if lang:
            return lang.lower()
    
    if "language" in graph:
        return graph["language"].lower()

    graph_with_scores = graph.get("graph_with_scores", {})
    if isinstance(graph_with_scores, dict):
        for node in graph_with_scores.get("nodes", {}).values():
            metadata = node.get("metadata", {}) if isinstance(node, dict) else {}
            lang = str(metadata.get("language", "")).strip()
            if lang:
                return lang.lower()
            content = str(node.get("content", "")).lower() if isinstance(node, dict) else ""
            if content in {"tamil", "telugu", "kannada"}:
                return content
    
    # Try to infer from graph_id or other fields
    graph_id = graph.get("graph_id", "").lower()
    
    if "tamil" in graph_id:
        return "tamil"
    elif "telugu" in graph_id or "tel" in graph_id:
        return "telugu"
    elif "kannada" in graph_id or "kan" in graph_id:
        return "kannada"
    
    return "unknown"


def compute_statistics(graphs: list[dict]) -> dict:
    """Compute comprehensive statistics for graphs."""
    if not graphs:
        return {}
    
    confidences = [float(g.get("overall_confidence", 0)) for g in graphs]
    
    # Extract score metrics
    all_scores = defaultdict(list)
    for graph in graphs:
        scores = graph.get("scores", {})
        for key, val in scores.items():
            if val is not None:
                all_scores[key].append(float(val))
    
    # ETU statistics
    etu_stats = {
        "total_etus": [],
        "covered_etus": [],
        "coverage_ratio": []
    }
    
    for graph in graphs:
        etu_analysis = graph.get("etu_analysis", {})
        if etu_analysis:
            total = etu_analysis.get("total_etus", 0)
            covered = etu_analysis.get("covered_count", 0)
            if total > 0:
                etu_stats["total_etus"].append(total)
                etu_stats["covered_etus"].append(covered)
                etu_stats["coverage_ratio"].append(covered / total)
    
    # Flag statistics
    flag_counts = defaultdict(int)
    for graph in graphs:
        for flag in graph.get("flags", []):
            flag_counts[flag] += 1
    
    # Bloom level distribution
    bloom_dist = defaultdict(int)
    for graph in graphs:
        qa_analysis = graph.get("qa_analysis", [])
        for qa in qa_analysis:
            bloom = qa.get("bloom_level", "unknown")
            bloom_dist[bloom] += 1
    
    # Grade level distribution (if available)
    grade_dist = defaultdict(int)
    for graph in graphs:
        source_record = graph.get("source_record", {})
        if isinstance(source_record, dict):
            grade = source_record.get("grade_level", "unknown")
            if grade:
                grade_dist[grade] += 1
                continue
        graph_with_scores = graph.get("graph_with_scores", {})
        if isinstance(graph_with_scores, dict):
            found_grade = None
            for node in graph_with_scores.get("nodes", {}).values():
                metadata = node.get("metadata", {}) if isinstance(node, dict) else {}
                found_grade = metadata.get("grade_level") or metadata.get("grade")
                if found_grade:
                    break
            if found_grade:
                grade_dist[str(found_grade)] += 1
    
    # Compute aggregates
    stats = {
        "total_graphs": len(graphs),
        "confidence": {
            "mean": round(mean(confidences), 4),
            "median": round(median(confidences), 4),
            "stdev": round(stdev(confidences), 4) if len(confidences) > 1 else 0.0,
            "min": round(min(confidences), 4),
            "max": round(max(confidences), 4),
            "distribution": {
                "excellent_0.8_1.0": len([c for c in confidences if 0.8 <= c <= 1.0]),
                "good_0.7_0.8": len([c for c in confidences if 0.7 <= c < 0.8]),
                "fair_0.5_0.7": len([c for c in confidences if 0.5 <= c < 0.7]),
                "needs_work_0.0_0.5": len([c for c in confidences if c < 0.5])
            }
        },
        "scores": {},
        "etu_coverage": {
            "avg_total_etus": round(mean(etu_stats["total_etus"]), 2) if etu_stats["total_etus"] else 0,
            "avg_covered_etus": round(mean(etu_stats["covered_etus"]), 2) if etu_stats["covered_etus"] else 0,
            "avg_coverage_ratio": round(mean(etu_stats["coverage_ratio"]), 4) if etu_stats["coverage_ratio"] else 0
        },
        "flags": dict(flag_counts),
        "bloom_distribution": dict(bloom_dist),
        "grade_distribution": dict(grade_dist)
    }
    
    # Average scores by metric
    for key, values in all_scores.items():
        if values:
            stats["scores"][key] = {
                "mean": round(mean(values), 4),
                "median": round(median(values), 4),
                "stdev": round(stdev(values), 4) if len(values) > 1 else 0.0,
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "count": len(values)
            }
    
    return stats


def print_header(text: str, char: str = "=", width: int = 80):
    """Print formatted header."""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}\n")


def print_statistics(language: str, stats: dict):
    """Print formatted statistics."""
    if not stats:
        print(f"  No data for {language}")
        return
    
    print_header(f"{language.upper()} LANGUAGE STATISTICS", "=")
    
    # Overview
    print(f"Total Graphs Evaluated: {stats['total_graphs']}")
    
    # Confidence statistics
    print("\n📊 CONFIDENCE SCORES")
    conf = stats["confidence"]
    print(f"  Average Confidence:  {conf['mean']:.3f}")
    print(f"  Median Confidence:   {conf['median']:.3f}")
    print(f"  Standard Deviation:  {conf['stdev']:.3f}")
    print(f"  Range:               {conf['min']:.3f} - {conf['max']:.3f}")
    
    print("\n  Distribution:")
    dist = conf["distribution"]
    total = sum(dist.values())
    for level, count in dist.items():
        pct = (count / total * 100) if total > 0 else 0
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        level_name = {
            "excellent_0.8_1.0": "Excellent (0.8-1.0)",
            "good_0.7_0.8": "Good (0.7-0.8)",
            "fair_0.5_0.7": "Fair (0.5-0.7)",
            "needs_work_0.0_0.5": "Needs Work (0.0-0.5)"
        }.get(level, level)
        print(f"    {level_name:<25} {bar} {count:3d} ({pct:5.1f}%)")
    
    # Detailed scores
    print("\n📈 DETAILED SCORE METRICS")
    scores = stats["scores"]
    if scores:
        for metric, values in sorted(scores.items()):
            print(f"\n  {metric}:")
            print(f"    Mean:     {values['mean']:.3f}")
            print(f"    Median:   {values['median']:.3f}")
            print(f"    Std Dev:  {values['stdev']:.3f}")
            print(f"    Range:    {values['min']:.3f} - {values['max']:.3f}")
    
    # ETU Coverage
    print("\n🎯 EDUCATIONAL TOPIC UNIT (ETU) COVERAGE")
    etu = stats["etu_coverage"]
    print(f"  Average Total ETUs per Graph:   {etu['avg_total_etus']:.1f}")
    print(f"  Average Covered ETUs:           {etu['avg_covered_etus']:.1f}")
    print(f"  Average Coverage Ratio:         {etu['avg_coverage_ratio']:.1%}")
    
    # Flags
    print("\n⚠️  QUALITY FLAGS")
    flags = stats["flags"]
    if flags:
        total_flags = sum(flags.values())
        for flag, count in sorted(flags.items(), key=lambda x: x[1], reverse=True):
            pct = (count / stats["total_graphs"]) * 100
            print(f"  {flag:<30} {count:3d} ({pct:5.1f}%)")
    else:
        print("  No major issues detected ✓")
    
    # Bloom levels
    print("\n🧠 BLOOM'S TAXONOMY DISTRIBUTION")
    bloom = stats["bloom_distribution"]
    if bloom:
        total_questions = sum(bloom.values())
        for level, count in sorted(bloom.items(), key=lambda x: x[1], reverse=True):
            pct = (count / total_questions * 100) if total_questions > 0 else 0
            bar = "█" * int(pct / 2) + "░" * (40 - int(pct / 2))
            print(f"  {level:<15} {bar} {count:4d} ({pct:5.1f}%)")
    
    # Grade levels
    print("\n📚 GRADE LEVEL DISTRIBUTION")
    grades = stats["grade_distribution"]
    if grades:
        for grade, count in sorted(grades.items(), key=lambda x: x[1], reverse=True):
            pct = (count / stats["total_graphs"] * 100)
            print(f"  {grade:<30} {count:3d} ({pct:5.1f}%)")
    
    print()


def print_comparative_analysis(tamil_stats: dict, telugu_stats: dict):
    """Print comparative analysis between languages."""
    print_header("COMPARATIVE ANALYSIS: TAMIL vs TELUGU", "=")
    
    if not tamil_stats or not telugu_stats:
        print("Insufficient data for comparison\n")
        return
    
    print(f"{'Metric':<35} {'Tamil':<15} {'Telugu':<15} {'Difference':<10}")
    print("-" * 75)
    
    # Total graphs
    tamil_total = tamil_stats.get("total_graphs", 0)
    telugu_total = telugu_stats.get("total_graphs", 0)
    diff = tamil_total - telugu_total
    print(f"{'Total Graphs':<35} {tamil_total:<15} {telugu_total:<15} {diff:+d}")
    
    # Average confidence
    tamil_conf = tamil_stats.get("confidence", {}).get("mean", 0)
    telugu_conf = telugu_stats.get("confidence", {}).get("mean", 0)
    diff = tamil_conf - telugu_conf
    print(f"{'Avg Confidence':<35} {tamil_conf:<15.3f} {telugu_conf:<15.3f} {diff:+.3f}")
    
    # ETU Coverage
    tamil_cov = tamil_stats.get("etu_coverage", {}).get("avg_coverage_ratio", 0)
    telugu_cov = telugu_stats.get("etu_coverage", {}).get("avg_coverage_ratio", 0)
    diff = tamil_cov - telugu_cov
    print(f"{'ETU Coverage Ratio':<35} {tamil_cov:<15.1%} {telugu_cov:<15.1%} {diff:+.1%}")
    
    # Average content accuracy
    tamil_acc = tamil_stats.get("scores", {}).get("content_accuracy", {}).get("mean", 0)
    telugu_acc = telugu_stats.get("scores", {}).get("content_accuracy", {}).get("mean", 0)
    diff = tamil_acc - telugu_acc
    print(f"{'Content Accuracy':<35} {tamil_acc:<15.3f} {telugu_acc:<15.3f} {diff:+.3f}")
    
    # Average QA quality
    tamil_qa = tamil_stats.get("scores", {}).get("qa_quality", {}).get("mean", 0)
    telugu_qa = telugu_stats.get("scores", {}).get("qa_quality", {}).get("mean", 0)
    diff = tamil_qa - telugu_qa
    print(f"{'QA Quality':<35} {tamil_qa:<15.3f} {telugu_qa:<15.3f} {diff:+.3f}")
    
    # Average activity alignment
    tamil_act = tamil_stats.get("scores", {}).get("activity_alignment", {}).get("mean", 0)
    telugu_act = telugu_stats.get("scores", {}).get("activity_alignment", {}).get("mean", 0)
    diff = tamil_act - telugu_act
    print(f"{'Activity Alignment':<35} {tamil_act:<15.3f} {telugu_act:<15.3f} {diff:+.3f}")
    
    print()
    
    # Flag comparison
    print("\n⚠️  FLAG COMPARISON")
    tamil_flags = tamil_stats.get("flags", {})
    telugu_flags = telugu_stats.get("flags", {})
    
    all_flags = set(tamil_flags.keys()) | set(telugu_flags.keys())
    print(f"{'Flag':<30} {'Tamil':<15} {'Telugu':<15}")
    print("-" * 60)
    for flag in sorted(all_flags):
        tamil_count = tamil_flags.get(flag, 0)
        telugu_count = telugu_flags.get(flag, 0)
        tamil_pct = (tamil_count / tamil_total * 100) if tamil_total > 0 else 0
        telugu_pct = (telugu_count / telugu_total * 100) if telugu_total > 0 else 0
        print(f"{flag:<30} {tamil_count:3d} ({tamil_pct:5.1f}%)  {telugu_count:3d} ({telugu_pct:5.1f}%)")
    
    print()


def generate_summary_report(all_stats: dict) -> str:
    """Generate a summary report as string."""
    report = []
    report.append("\n" + "=" * 80)
    report.append("LANGUAGE-WISE EDUCATIONAL CONTENT EVALUATION REPORT")
    report.append("=" * 80 + "\n")
    
    report.append("EXECUTIVE SUMMARY\n")
    
    total_all = sum(s.get("total_graphs", 0) for s in all_stats.values())
    report.append(f"Total Educational Materials Evaluated: {total_all}\n")
    
    for lang, stats in all_stats.items():
        if stats:
            total = stats["total_graphs"]
            conf = stats["confidence"]["mean"]
            report.append(f"\n{lang.upper()}:")
            report.append(f"  • Materials: {total}")
            report.append(f"  • Avg Confidence: {conf:.3f}")
            report.append(f"  • ETU Coverage: {stats['etu_coverage']['avg_coverage_ratio']:.1%}")
    
    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(
        description="Generate language-wise statistics for educational content",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_language_statistics.py
  python generate_language_statistics.py --judged output/graph_analysis/judged_graphs.jsonl
  python generate_language_statistics.py --output stats.txt
        """
    )
    
    parser.add_argument(
        "--judged",
        default="output/graph_analysis/judged_graphs.jsonl",
        help="Path to judged graphs JSONL file"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Save report to file (optional)"
    )
    
    args = parser.parse_args()
    
    judged_path = Path(args.judged)
    if not judged_path.exists():
        print(f"❌ File not found: {judged_path}")
        return
    
    # Load graphs
    graphs = load_judged_graphs(judged_path)
    print(f"📊 Loaded {len(graphs)} evaluated graphs\n")
    
    # Group by language
    language_graphs = defaultdict(list)
    for graph in graphs:
        lang = extract_language(graph)
        language_graphs[lang].append(graph)
    
    print(f"📍 Languages found: {', '.join(sorted(language_graphs.keys()))}\n")
    
    # Compute statistics for each language
    all_stats = {}
    for lang in sorted(language_graphs.keys()):
        print(f"Computing statistics for {lang}...")
        all_stats[lang] = compute_statistics(language_graphs[lang])
    
    # Print statistics
    print("\n")
    for lang in sorted(all_stats.keys()):
        if lang != "unknown":
            print_statistics(lang, all_stats[lang])
    
    # Comparative analysis
    if "tamil" in all_stats and "telugu" in all_stats:
        print_comparative_analysis(all_stats["tamil"], all_stats["telugu"])
    
    # Generate and save report
    report = generate_summary_report({k: v for k, v in all_stats.items() if k != "unknown"})
    print(report)
    
    output_dir = Path("output/graph_analysis/statistical_analysis")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_dir = output_path.parent
        with open(output_path, "w") as f:
            f.write(report)
        print(f"\n✓ Report saved to {output_path}")
    
    # Save structured JSON
    output_json = output_dir / "language_statistics.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_json, "w") as f:
        json.dump(all_stats, f, indent=2)
    
    print(f"✓ Structured statistics saved to {output_json}")


if __name__ == "__main__":
    main()
