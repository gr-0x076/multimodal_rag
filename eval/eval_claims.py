"""
ContextMesh — Dedicated Claim-Verifier Evaluation Harness.

Evaluates `retrieval/claim_verifier.py` against `eval/claim_eval.json` in two
explicitly separated modes:
  - `deterministic` (offline, no Groq key): runs reference validation and
    backend-enforced relationship checks with semantic checking disabled
    (fail-closed). Reports exact deterministic accuracy without fabricating
    semantic entailment scores.
  - `groq` (live, requires GROQ_API_KEY): runs `make_llm_semantic_checker`
    backed by `GroqClient.complete` to measure end-to-end claim support
    precision/recall, false-supported rate, and false-unsupported rate.

Usage:
    python eval/eval_claims.py --mode deterministic --output eval/claim_results_deterministic.json
    python eval/eval_claims.py --mode groq --output eval/claim_results_groq.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from knowledge.relationships import RelationshipStatus, build_relationship_store, set_relationship_status
from retrieval.claim_verifier import (
    CLAIM_SUPPORTED,
    CLAIM_UNSUPPORTED,
    make_llm_semantic_checker,
    verify_claim,
)


def _load_fixture(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_evidence_and_rels(payload: Dict[str, Any]):
    evidence = [Evidence.from_dict(item) for item in payload["evidence"]]
    for rel in payload.get("relationships", []):
        ev_map = {e.id: e for e in evidence}
        src, tgt = rel["source"], rel["target"]
        status = rel["status"]
        signals = rel.get("signals", {})
        set_relationship_status(
            evidence,
            src,
            tgt,
            status,
            explicit_reference=signals.get("explicit_reference"),
        )
        # Preserve illustrative signal flags on the created records
        for owner, other in ((ev_map[src], tgt), (ev_map[tgt], src)):
            rec = owner.metadata["edge_records"][other]
            rec["signals"].update(signals)
    ev_store = {e.id: e for e in evidence}
    rel_store = build_relationship_store(evidence)
    return ev_store, rel_store


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den > 0 else None


def evaluate_claims(
    payload: Dict[str, Any],
    mode: str = "deterministic",
    semantic_checker=None,
) -> Dict[str, Any]:
    ev_store, rel_store = _build_evidence_and_rels(payload)

    if mode == "groq" and semantic_checker is None:
        from llm.groq_client import GroqClient

        client = GroqClient(temperature=0.0)
        semantic_checker = make_llm_semantic_checker(client.complete)
    elif mode == "deterministic":
        semantic_checker = None

    results: List[Dict[str, Any]] = []
    ref_correct = 0
    rel_correct = 0
    rel_total = 0

    tp_supported = 0
    fp_supported = 0
    fn_supported = 0
    expected_supported_n = 0
    expected_not_supported_n = 0
    false_unsupported = 0
    expected_not_unsupported_n = 0
    exact_status_match = 0

    for case in payload["cases"]:
        res = verify_claim(
            case["claim"],
            evidence_store=ev_store,
            relationship_store=rel_store,
            semantic_checker=semantic_checker,
        )
        exp_ref = bool(case["expected_reference_valid"])
        exp_rel = bool(case["expected_relationship_valid"])
        exp_status = case["expected_status"]

        if res["reference_valid"] == exp_ref:
            ref_correct += 1
        if exp_ref:
            rel_total += 1
            if res["relationship_valid"] == exp_rel:
                rel_correct += 1

        pred_status = res["status"]
        if pred_status == exp_status:
            exact_status_match += 1

        if exp_status == CLAIM_SUPPORTED:
            expected_supported_n += 1
            if pred_status == CLAIM_SUPPORTED:
                tp_supported += 1
            else:
                fn_supported += 1
            expected_not_unsupported_n += 1
            if pred_status == CLAIM_UNSUPPORTED:
                false_unsupported += 1
        else:
            expected_not_supported_n += 1
            if pred_status == CLAIM_SUPPORTED:
                fp_supported += 1
            if exp_status != CLAIM_UNSUPPORTED and exp_ref:
                expected_not_unsupported_n += 1
                if pred_status == CLAIM_UNSUPPORTED:
                    false_unsupported += 1

        results.append({
            "id": case["id"],
            "category": case["category"],
            "expected_status": exp_status,
            "predicted_status": pred_status,
            "expected_reference_valid": exp_ref,
            "predicted_reference_valid": res["reference_valid"],
            "expected_relationship_valid": exp_rel,
            "predicted_relationship_valid": res["relationship_valid"],
            "expected_semantic_status": case.get("expected_semantic_status"),
            "predicted_semantic_status": res["semantic_status"],
            "reasons": res["reasons"],
        })

    n = len(payload["cases"])
    return {
        "mode": mode,
        "total_cases": n,
        "semantic_checker_enabled": semantic_checker is not None,
        "metrics": {
            "reference_validation_accuracy": _safe_div(ref_correct, n),
            "relationship_verification_accuracy": _safe_div(rel_correct, rel_total),
            "claim_support_precision": _safe_div(tp_supported, tp_supported + fp_supported),
            "claim_support_recall": _safe_div(tp_supported, tp_supported + fn_supported),
            "false_supported_rate": _safe_div(fp_supported, expected_not_supported_n),
            "false_unsupported_rate": _safe_div(false_unsupported, expected_not_unsupported_n),
            "exact_status_accuracy": _safe_div(exact_status_match, n),
            "atomic_claim_extraction_accuracy": None,
        },
        "note": (
            "deterministic mode disables semantic checking (fail-closed); "
            "run --mode groq with GROQ_API_KEY configured to benchmark entailment."
            if mode == "deterministic"
            else "live LLM semantic judge evaluation; expand claim_eval.json with human-labeled real-talk examples."
        ),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ContextMesh claim verifier.")
    parser.add_argument("--eval-set", default=os.path.join(root_dir, "eval", "claim_eval.json"))
    parser.add_argument("--mode", choices=("deterministic", "groq"), default="deterministic")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    payload = _load_fixture(args.eval_set)
    report = evaluate_claims(payload, mode=args.mode)

    print(f"\n== Claim Verifier Eval ({report['mode']}, n={report['total_cases']}) ==")
    for key, val in report["metrics"].items():
        print(f"  {key:<36}: {val}")
    print(f"  note: {report['note']}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved claim eval results to {args.output}")


if __name__ == "__main__":
    main()
