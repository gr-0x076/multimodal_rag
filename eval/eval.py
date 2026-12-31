"""
ContextMesh — Modality-Aware Ablation Evaluation Harness.

Compares three configurations offline (no Groq API key required):
  (a) transcript_only : audio windows only (text-only RAG baseline)
  (b) hybrid_flat     : all modalities, BM25 + dense + RRF, no graph edges
  (c) hybrid_graph    : all modalities + re-scored 1-hop graph expansion

Optional: pass `--use-visual` to add a 4th arm `(d) hybrid_graph_visual`
that scores frames/diagrams with SigLIP.

Usage:
    python eval/eval.py
    python eval/eval.py --eval-set eval/eval_set.json --output eval/results.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from retrieval.search import ContextMeshRetriever

BASE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "transcript_only": {"use_graph": False, "modalities": {"audio"}, "use_visual": False},
    "hybrid_flat":     {"use_graph": False, "modalities": None,      "use_visual": False},
    "hybrid_graph":    {"use_graph": True,  "modalities": None,      "use_visual": False},
}


def run_ablation(
    eval_items: List[Dict[str, Any]],
    retriever: ContextMeshRetriever,
    top_k: int = 5,
    include_visual: bool = False,
) -> Dict[str, Dict[str, Any]]:
    configs = dict(BASE_CONFIGS)
    if include_visual:
        configs["hybrid_graph_visual"] = {
            "use_graph": True,
            "modalities": None,
            "use_visual": True,
        }

    summary: Dict[str, Dict[str, Any]] = {}

    for name, cfg in configs.items():
        cat_scores: Dict[str, List[tuple]] = defaultdict(list)
        unanswerable_total = 0
        unanswerable_abstained = 0

        for item in eval_items:
            question = item["question"]
            if not item.get("answerable", True):
                unanswerable_total += 1
                res = retriever.retrieve_with_scores(
                    question,
                    top_k=top_k,
                    use_graph=cfg["use_graph"],
                    modalities=cfg["modalities"],
                    use_visual=cfg["use_visual"],
                    enforce_abstention=True,
                )
                if res.abstained:
                    unanswerable_abstained += 1
                continue

            relevant = set(item["relevant_ids"])
            if not relevant:
                continue

            hits = retriever.retrieve_modality_filtered(
                question,
                top_k=top_k,
                use_graph=cfg["use_graph"],
                modalities=cfg["modalities"],
                use_visual=cfg["use_visual"],
                enforce_abstention=False,
            )
            found = [h.id for h in hits]
            recall_k = len(relevant & set(found[:top_k])) / len(relevant)
            rr = next((1.0 / (i + 1) for i, eid in enumerate(found) if eid in relevant), 0.0)
            cat_scores[item["category"]].append((recall_k, rr))

        categories_out: Dict[str, Dict[str, Any]] = {}
        all_scores: List[tuple] = []
        for cat, pairs in sorted(cat_scores.items()):
            n = len(pairs)
            all_scores.extend(pairs)
            categories_out[cat] = {
                "n": n,
                f"recall@{top_k}": round(sum(p[0] for p in pairs) / n, 3),
                f"mrr@{top_k}": round(sum(p[1] for p in pairs) / n, 3),
            }

        overall_n = len(all_scores)
        overall = {
            "n": overall_n,
            f"recall@{top_k}": round(sum(p[0] for p in all_scores) / overall_n, 3) if overall_n else 0.0,
            f"mrr@{top_k}": round(sum(p[1] for p in all_scores) / overall_n, 3) if overall_n else 0.0,
        }
        abstention_rate = (
            round(unanswerable_abstained / unanswerable_total, 3) if unanswerable_total else None
        )

        summary[name] = {
            "categories": categories_out,
            "overall": overall,
            "unanswerable_n": unanswerable_total,
            "unanswerable_abstained": unanswerable_abstained,
            "abstention_rate": abstention_rate,
        }

    return summary


def print_summary(summary: Dict[str, Dict[str, Any]], top_k: int = 5) -> None:
    r_key = f"recall@{top_k}"
    m_key = f"mrr@{top_k}"
    for name, data in summary.items():
        print(f"\n== {name} ==")
        print(f"{'category':<18} {'n':>3} {f'Recall@{top_k}':>9} {f'MRR@{top_k}':>7}")
        for cat, vals in data["categories"].items():
            print(f"{cat:<18} {vals['n']:>3} {vals[r_key]:>9.3f} {vals[m_key]:>7.3f}")
        ov = data["overall"]
        print(f"{'OVERALL':<18} {ov['n']:>3} {ov[r_key]:>9.3f} {ov[m_key]:>7.3f}")
        if data["unanswerable_n"]:
            print(
                f"{'abstention_rate':<18} {data['unanswerable_n']:>3} "
                f"{data['abstention_rate']:>9.3f} ({data['unanswerable_abstained']}/{data['unanswerable_n']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ContextMesh 3-config modality ablation.")
    parser.add_argument("--eval-set", default=os.path.join(root_dir, "eval", "eval_set.json"))
    parser.add_argument("--evidence", default=os.path.join(root_dir, "data", "processed", "evidence.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--use-visual", action="store_true", help="Include SigLIP visual arm.")
    parser.add_argument("--no-dense", action="store_true", help="Disable dense embeddings (BM25 only).")
    parser.add_argument("--output", default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    with open(args.eval_set, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    retriever = ContextMeshRetriever(evidence_path=args.evidence, use_dense=not args.no_dense)
    if not retriever.evidence:
        raise SystemExit(
            f"No evidence found at {args.evidence}. Run `python -m pipeline.ingest` first."
        )

    summary = run_ablation(
        eval_items,
        retriever,
        top_k=args.top_k,
        include_visual=args.use_visual,
    )
    print_summary(summary, top_k=args.top_k)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved ablation results to {args.output}")


if __name__ == "__main__":
    main()
