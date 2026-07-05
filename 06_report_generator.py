"""
Script 6: Report & Visualisation Generator
Reads judged graphs and produces:
  - HTML report with confidence distribution, edge score heatmaps,
    per-node coherence breakdown, and flag analysis
  - JSON summary of best/worst performing records
  - Filtered high-quality JSONL (confidence >= threshold)
"""

import json
import logging
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def load_judged_graphs(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except:
                pass
    return records


def compute_aggregate_stats(records: list[dict]) -> dict:
    """Compute aggregate statistics across all judged records."""
    if not records:
        return {}

    conf_scores   = [r["confidence_score"] for r in records]
    edge_rel_totals: dict[str, list] = defaultdict(list)

    for r in records:
        for rel, score in r.get("edge_scores", {}).items():
            edge_rel_totals[rel].append(score)

    flag_counts: dict[str, int] = defaultdict(int)
    for r in records:
        for flag in r.get("flags", []):
            # Normalise flag to first 5 words
            key = " ".join(flag.lower().split()[:5])
            flag_counts[key] += 1

    quality_counts = defaultdict(int)
    for r in records:
        q = r.get("coherence_report", {}).get("overall_quality", "UNKNOWN")
        quality_counts[q] += 1

    return {
        "total_records": len(records),
        "confidence": {
            "mean":   round(sum(conf_scores) / len(conf_scores), 4),
            "min":    round(min(conf_scores), 4),
            "max":    round(max(conf_scores), 4),
            "high":   sum(1 for s in conf_scores if s >= 0.7),
            "medium": sum(1 for s in conf_scores if 0.4 <= s < 0.7),
            "low":    sum(1 for s in conf_scores if s < 0.4)
        },
        "edge_scores_avg": {
            rel: round(sum(scores) / len(scores), 4)
            for rel, scores in edge_rel_totals.items()
        },
        "quality_distribution": dict(quality_counts),
        "top_flags": sorted(flag_counts.items(), key=lambda x: -x[1])[:10]
    }


def generate_html_report(records: list[dict], stats: dict, output_path: str):
    """Generate a self-contained HTML report."""
    # Build confidence histogram data
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist = [0] * (len(bins) - 1)
    for r in records:
        s = r["confidence_score"]
        for i in range(len(bins) - 1):
            if bins[i] <= s < bins[i+1]:
                hist[i] += 1
                break
    if records and records[-1]["confidence_score"] == 1.0:
        hist[-1] += 1

    hist_labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(hist))]
    hist_data   = json.dumps(hist)
    hist_labels_json = json.dumps(hist_labels)

    edge_rels   = list(stats.get("edge_scores_avg", {}).keys())
    edge_vals   = [stats["edge_scores_avg"][r] for r in edge_rels]

    # Top 5 best and worst records
    sorted_recs = sorted(records, key=lambda x: x["confidence_score"])
    worst5 = sorted_recs[:5]
    best5  = sorted_recs[-5:][::-1]

    def record_row(r):
        gid  = r["graph_id"]
        conf = r["confidence_score"]
        qual = r.get("coherence_report", {}).get("overall_quality", "?")
        flags = "; ".join(r.get("flags", [])[:2])
        color = "#2ecc71" if conf >= 0.7 else "#f39c12" if conf >= 0.4 else "#e74c3c"
        return (f'<tr><td>{gid[:24]}…</td>'
                f'<td style="color:{color};font-weight:bold">{conf:.3f}</td>'
                f'<td>{qual}</td>'
                f'<td style="font-size:11px">{flags[:80]}</td></tr>')

    best_rows  = "".join(record_row(r) for r in best5)
    worst_rows = "".join(record_row(r) for r in worst5)

    quality_dist = stats.get("quality_distribution", {})
    qual_labels  = json.dumps(list(quality_dist.keys()))
    qual_vals    = json.dumps(list(quality_dist.values()))

    flags_html = "".join(
        f'<li><code>{f}</code> — {c} occurrences</li>'
        for f, c in stats.get("top_flags", [])
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Educational Content Quality Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #222; margin: 0; padding: 20px; }}
  h1   {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
  h2   {{ color: #34495e; margin-top: 40px; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 15px; margin: 20px 0; }}
  .stat-card  {{ background: white; border-radius: 10px; padding: 20px; text-align: center;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .stat-val   {{ font-size: 2em; font-weight: bold; color: #3498db; }}
  .stat-lbl   {{ font-size: 0.85em; color: #7f8c8d; margin-top: 5px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0; }}
  .chart-box  {{ background: white; border-radius: 10px; padding: 20px;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  table       {{ width: 100%; border-collapse: collapse; background: white;
                 border-radius: 10px; overflow: hidden;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  th          {{ background: #3498db; color: white; padding: 12px; text-align: left; }}
  td          {{ padding: 10px 12px; border-bottom: 1px solid #eee; }}
  tr:hover td {{ background: #f8f9fa; }}
  ul.flags    {{ background: white; border-radius: 10px; padding: 20px 20px 20px 40px;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  ul.flags li {{ margin: 8px 0; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; }}
  .badge-high {{ background: #d5f5e3; color: #27ae60; }}
  .badge-med  {{ background: #fef9e7; color: #f39c12; }}
  .badge-low  {{ background: #fadbd8; color: #c0392b; }}
  .footer {{ text-align: center; color: #aaa; margin-top: 60px; font-size: 12px; }}
</style>
</head>
<body>

<h1>📚 Educational Content Quality Report</h1>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 
   Records evaluated: <strong>{stats['total_records']}</strong></p>

<div class="stats-grid">
  <div class="stat-card">
    <div class="stat-val">{stats['confidence']['mean']:.2f}</div>
    <div class="stat-lbl">Mean Confidence</div>
  </div>
  <div class="stat-card">
    <div class="stat-val" style="color:#27ae60">{stats['confidence']['high']}</div>
    <div class="stat-lbl">High Quality (≥0.7)</div>
  </div>
  <div class="stat-card">
    <div class="stat-val" style="color:#f39c12">{stats['confidence']['medium']}</div>
    <div class="stat-lbl">Medium (0.4-0.7)</div>
  </div>
  <div class="stat-card">
    <div class="stat-val" style="color:#e74c3c">{stats['confidence']['low']}</div>
    <div class="stat-lbl">Low (&lt;0.4)</div>
  </div>
  <div class="stat-card">
    <div class="stat-val">{stats['confidence']['max']:.2f}</div>
    <div class="stat-lbl">Best Score</div>
  </div>
  <div class="stat-card">
    <div class="stat-val">{stats['confidence']['min']:.2f}</div>
    <div class="stat-lbl">Worst Score</div>
  </div>
</div>

<div class="chart-grid">
  <div class="chart-box">
    <h3>Confidence Score Distribution</h3>
    <canvas id="histChart"></canvas>
  </div>
  <div class="chart-box">
    <h3>Quality Distribution</h3>
    <canvas id="qualChart"></canvas>
  </div>
  <div class="chart-box" style="grid-column: 1 / -1">
    <h3>Average Edge Scores by Relationship Type</h3>
    <canvas id="edgeChart"></canvas>
  </div>
</div>

<h2>🏆 Best Performing Records</h2>
<table>
  <tr><th>Graph ID</th><th>Confidence</th><th>Quality</th><th>Flags</th></tr>
  {best_rows}
</table>

<h2>⚠️ Records Needing Improvement</h2>
<table>
  <tr><th>Graph ID</th><th>Confidence</th><th>Quality</th><th>Flags</th></tr>
  {worst_rows}
</table>

<h2>🚩 Most Common Issues</h2>
<ul class="flags">{flags_html}</ul>

<div class="footer">
  Generated by EDU Pipeline — LLM-as-Judge with CoT Tree Reasoning
</div>

<script>
// Histogram
new Chart(document.getElementById('histChart'), {{
  type: 'bar',
  data: {{
    labels: {hist_labels_json},
    datasets: [{{ label: 'Count', data: {hist_data},
      backgroundColor: 'rgba(52,152,219,0.7)', borderColor: 'rgba(52,152,219,1)', borderWidth: 1 }}]
  }},
  options: {{ plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ beginAtZero: true }} }} }}
}});

// Quality pie
new Chart(document.getElementById('qualChart'), {{
  type: 'doughnut',
  data: {{
    labels: {qual_labels},
    datasets: [{{ data: {qual_vals},
      backgroundColor: ['#2ecc71','#f39c12','#e74c3c','#95a5a6'] }}]
  }}
}});

// Edge scores bar
new Chart(document.getElementById('edgeChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(edge_rels)},
    datasets: [{{ label: 'Avg LLM Score', data: {json.dumps(edge_vals)},
      backgroundColor: 'rgba(46,204,113,0.7)', borderColor: 'rgba(46,204,113,1)', borderWidth: 1 }}]
  }},
  options: {{
    indexAxis: 'y',
    plugins: {{ legend: {{ display: false }} }},
    scales: {{ x: {{ min: 0, max: 1, beginAtZero: true }} }}
  }}
}});
</script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"HTML report saved: {output_path}")


def export_filtered(records: list[dict], output_path: str, threshold: float = 0.6):
    """Export only high-confidence records for downstream use."""
    filtered = [r for r in records if r["confidence_score"] >= threshold]
    with open(output_path, "w", encoding="utf-8") as f:
        for r in filtered:
            # Export simplified record with QA, activity, subject, summary
            graph = r.get("graph_with_scores", {})
            nodes = graph.get("nodes", {})
            export = {
                "graph_id":        r["graph_id"],
                "source_type":     r["source_type"],
                "confidence_score":r["confidence_score"],
                "overall_quality": r.get("coherence_report", {}).get("overall_quality"),
                "subject":  next((n["content"] for n in nodes.values() if n["type"] == "SUBJECT"), ""),
                "summary":  next((n["content"] for n in nodes.values() if n["type"] == "SUMMARY"), ""),
                "qa_pairs": [{"q": n["metadata"].get("question"), "a": n["metadata"].get("answer"),
                              "type": n["metadata"].get("type")}
                             for n in nodes.values() if n["type"] == "QA"],
                "activity": next((n["metadata"] for n in nodes.values() if n["type"] == "ACTIVITY"), {}),
                "edge_scores":           r.get("edge_scores", {}),
                "improvement_suggestions": r.get("improvement_suggestions", [])
            }
            f.write(json.dumps(export, ensure_ascii=False) + "\n")

    log.info(f"Exported {len(filtered)}/{len(records)} records (threshold={threshold}) → {output_path}")
    return len(filtered)


def generate_reports(
    judged_path:  str,
    output_dir:   str,
    threshold:    float = 0.6
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_judged_graphs(judged_path)
    if not records:
        log.error("No judged records found!")
        return

    log.info(f"Generating report for {len(records)} records")
    stats = compute_aggregate_stats(records)

    # Save stats JSON
    with open(output_dir / "aggregate_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info(f"Stats: {stats['confidence']}")

    # HTML report
    generate_html_report(records, stats, str(output_dir / "quality_report.html"))

    # Filtered export
    n_exported = export_filtered(records, str(output_dir / "high_quality_records.jsonl"), threshold)
    log.info(f"High-quality export: {n_exported} records")

    print(f"\n{'='*60}")
    print(f"📊 REPORT SUMMARY")
    print(f"{'='*60}")
    print(f"Total records evaluated:  {stats['total_records']}")
    print(f"Mean confidence score:    {stats['confidence']['mean']:.3f}")
    print(f"High quality (≥0.7):      {stats['confidence']['high']}")
    print(f"Medium (0.4-0.7):         {stats['confidence']['medium']}")
    print(f"Low (<0.4):               {stats['confidence']['low']}")
    print(f"\nHTML Report:     {output_dir}/quality_report.html")
    print(f"High-quality QA: {output_dir}/high_quality_records.jsonl")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Report & Visualisation Generator")
    parser.add_argument("--judged",    default="output/graph_analysis/judged_graphs.jsonl")
    parser.add_argument("--output",    default="output/graph_analysis")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="Min confidence score for high-quality export")
    args = parser.parse_args()

    generate_reports(args.judged, args.output, args.threshold)
