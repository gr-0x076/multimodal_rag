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
import time
from collections import defaultdict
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
    SEMANTIC_ENTAILED,
    make_llm_semantic_checker,
    verify_claim,
)


def _with_retry(fn, max_retries: int = 4, base_delay_s: float = 6.5):
    def _wrapped(*args, **kwargs):
        delay = base_delay_s
        for attempt in range(1, max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                if "requests per day" in msg or "(rpd)" in msg:
                    # Do not mask daily quota exhaustion as an LLM semantic verdict.
                    raise RuntimeError(f"FATAL_QUOTA_EXHAUSTED: {exc}") from exc
                is_transient = ("429" in msg) or ("rate limit" in msg) or ("timeout" in msg) or ("503" in msg)
                if not is_transient or attempt == max_retries:
                    raise
                print(f"    [retry {attempt}/{max_retries}] transient error, sleeping {delay:.1f}s...", flush=True)
                time.sleep(delay)
                delay = min(delay * 1.5, 30.0)
    return _wrapped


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
    sleep_s: float = 0.0,
    model: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    ev_store, rel_store = _build_evidence_and_rels(payload)

    if mode == "groq" and semantic_checker is None:
        from groq import Groq
        from llm.groq_client import GroqClient, _resolve_api_key

        cfg = GroqClient(model=model, temperature=0.0, max_tokens=2048)
        sdk_client = Groq(api_key=_resolve_api_key(cfg.api_key), timeout=30.0, max_retries=0)

        def _direct_complete(sys_p: str, usr_p: str) -> str:
            resp = sdk_client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()

        retrying_complete = _with_retry(_direct_complete)
        base_checker = make_llm_semantic_checker(retrying_complete)

        def _throttled(claim_text, items):
            res = base_checker(claim_text, items)
            if sleep_s > 0:
                time.sleep(sleep_s)
            return res

        semantic_checker = _throttled
    elif mode == "deterministic":
        semantic_checker = None

    results: List[Dict[str, Any]] = []
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "exact": 0, "rel_ok": 0, "rel_n": 0})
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

    false_entailed = 0
    non_entailed_sem_n = 0

    total_cases = len(payload["cases"])
    for idx, case in enumerate(payload["cases"], start=1):
        res = verify_claim(
            case["claim"],
            evidence_store=ev_store,
            relationship_store=rel_store,
            semantic_checker=semantic_checker,
        )
        if verbose:
            print(
                f"  [{idx:02d}/{total_cases}] {case['id']:<18} exp={case['expected_status']:<12} "
                f"got={res['status']:<12} sem={res['semantic_status']}",
                flush=True,
            )
        sem_expl = (res.get("semantic_check") or {}).get("explanation", "")
        if "FATAL_QUOTA_EXHAUSTED" in sem_expl:
            raise RuntimeError(f"Stopped at case {case['id']} due to daily API quota exhaustion: {sem_expl}")
        cat = case["category"]
        exp_ref = bool(case["expected_reference_valid"])
        exp_rel = bool(case["expected_relationship_valid"])
        exp_status = case["expected_status"]
        exp_sem = case.get("expected_semantic_status")
        pred_sem = res["semantic_status"]

        by_category[cat]["n"] += 1
        if res["reference_valid"] == exp_ref:
            ref_correct += 1
        if exp_ref:
            rel_total += 1
            by_category[cat]["rel_n"] += 1
            if res["relationship_valid"] == exp_rel:
                rel_correct += 1
                by_category[cat]["rel_ok"] += 1

        pred_status = res["status"]
        if pred_status == exp_status:
            exact_status_match += 1
            by_category[cat]["exact"] += 1

        if exp_sem is not None and pred_sem is not None:
            confusion[exp_sem][pred_sem] += 1
            if exp_sem != SEMANTIC_ENTAILED:
                non_entailed_sem_n += 1
                if pred_sem == SEMANTIC_ENTAILED:
                    false_entailed += 1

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
            "category": cat,
            "expected_status": exp_status,
            "predicted_status": pred_status,
            "expected_reference_valid": exp_ref,
            "predicted_reference_valid": res["reference_valid"],
            "expected_relationship_valid": exp_rel,
            "predicted_relationship_valid": res["relationship_valid"],
            "expected_semantic_status": exp_sem,
            "predicted_semantic_status": pred_sem,
            "reasons": res["reasons"],
        })

    n = len(payload["cases"])
    return {
        "mode": mode,
        "model": model if mode == "groq" else None,
        "total_cases": n,
        "semantic_checker_enabled": semantic_checker is not None,
        "metrics": {
            "reference_validation_accuracy": _safe_div(ref_correct, n),
            "relationship_verification_accuracy": _safe_div(rel_correct, rel_total),
            "claim_support_precision": _safe_div(tp_supported, tp_supported + fp_supported),
            "claim_support_recall": _safe_div(tp_supported, tp_supported + fn_supported),
            "false_supported_rate": _safe_div(fp_supported, expected_not_supported_n),
            "false_unsupported_rate": _safe_div(false_unsupported, expected_not_unsupported_n),
            "false_entailed_rate": _safe_div(false_entailed, non_entailed_sem_n),
            "exact_status_accuracy": _safe_div(exact_status_match, n),
            "atomic_claim_extraction_accuracy": None,
        },
        "semantic_confusion_matrix": {k: dict(v) for k, v in sorted(confusion.items())},
        "by_category": {
            cat: {
                "n": vals["n"],
                "exact_status_accuracy": _safe_div(vals["exact"], vals["n"]),
                "relationship_accuracy": _safe_div(vals["rel_ok"], vals["rel_n"]),
            }
            for cat, vals in sorted(by_category.items())
        },
        "note": (
            "deterministic mode disables semantic checking (fail-closed); "
            "run --mode groq with GROQ_API_KEY configured to benchmark entailment."
            if mode == "deterministic"
            else "author-curated 66-case evaluation run with live Groq semantic judge; not an independent multi-annotator study."
        ),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ContextMesh claim verifier.")
    parser.add_argument("--eval-set", default=os.path.join(root_dir, "eval", "claim_eval.json"))
    parser.add_argument("--mode", choices=("deterministic", "groq"), default="deterministic")
    parser.add_argument("--model", default=None, help="Optional Groq model override.")
    parser.add_argument("--sleep-s", type=float, default=6.5, help="Delay between live API calls (default paces <=10 RPM).")
    parser.add_argument("--verbose", action="store_true", help="Print per-case progress.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    payload = _load_fixture(args.eval_set)
    report = evaluate_claims(
        payload,
        mode=args.mode,
        sleep_s=(args.sleep_s if args.mode == "groq" else 0.0),
        model=args.model,
        verbose=args.verbose,
    )

    print(f"\n== Claim Verifier Eval ({report['mode']}, n={report['total_cases']}) ==")
    for key, val in report["metrics"].items():
        print(f"  {key:<36}: {val}")
    if report["semantic_confusion_matrix"]:
        print("\n  Semantic confusion matrix (expected -> predicted):")
        for exp_k, preds in report["semantic_confusion_matrix"].items():
            print(f"    {exp_k:<14}: {preds}")
    print("\n  By category:")
    for cat, vals in report["by_category"].items():
        print(f"    {cat:<38} n={vals['n']:>2} exact={vals['exact_status_accuracy']} rel={vals['relationship_accuracy']}")
    print(f"\n  note: {report['note']}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved claim eval results to {args.output}")


if __name__ == "__main__":
    main()
