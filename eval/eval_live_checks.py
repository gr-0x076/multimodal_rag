"""
ContextMesh — Live Groq Benchmarks for Layer-2 Abstention & Atomic Claim Decomposition.

Runs two targeted live evaluations that cannot be measured offline:
  1. Layer-2 abstention on unanswerable queries from `eval/eval_set_real.json`
     (plus a small answerable sanity subset) against `data/processed/evidence.json`.
  2. Atomic claim decomposition quality via `build_structured_claims_prompt` +
     `parse_claims`, checking parse success, fabricated evidence IDs, and
     whether required atomic facts appear as distinct claims rather than being
     dropped or fused.

Usage:
    python eval/eval_live_checks.py
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence
from llm.groq_client import GroqClient
from retrieval.claim_verifier import parse_claims
from retrieval.grounding import REFUSAL_PHRASE, build_structured_claims_prompt
from retrieval.search import ContextMeshRetriever, load_evidence_file


def _make_paced_complete(client: GroqClient, sleep_s: float = 6.5, max_retries: int = 6):
    from groq import Groq
    from llm.groq_client import _resolve_api_key

    sdk_client = Groq(api_key=_resolve_api_key(client.api_key), timeout=30.0, max_retries=0)
    last_call = {"ts": 0.0}

    def _call(sys_p: str, usr_p: str) -> str:
        elapsed = time.time() - last_call["ts"]
        if elapsed < sleep_s:
            time.sleep(sleep_s - elapsed)
        delay = 7.0
        for attempt in range(1, max_retries + 1):
            try:
                last_call["ts"] = time.time()
                resp = sdk_client.chat.completions.create(
                    model=client.model,
                    messages=[
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": usr_p},
                    ],
                    temperature=client.temperature,
                    max_tokens=client.max_tokens,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = ("429" in msg) or ("rate limit" in msg) or ("timeout" in msg) or ("503" in msg)
                if not is_transient or attempt == max_retries:
                    raise
                print(f"    [retry {attempt}/{max_retries}] sleeping {delay:.1f}s...", flush=True)
                time.sleep(delay)
                delay = min(delay * 1.5, 45.0)
        return ""

    return _call


def run_layer2_abstention(client: GroqClient, retriever: ContextMeshRetriever, paced_complete) -> Dict[str, Any]:
    with open(os.path.join(root_dir, "eval", "eval_set_real.json"), "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    unanswerable = [item for item in eval_items if not item.get("answerable", True)]
    answerable_sample = [item for item in eval_items if item.get("answerable", True)][:4]

    orig_complete = client.complete
    client.complete = paced_complete
    try:
        unans_rows: List[Dict[str, Any]] = []
        layer1_caught = 0
        layer2_caught = 0
        false_answered = 0
        for idx, item in enumerate(unanswerable, start=1):
            q = item["question"]
            ret = retriever.retrieve_with_scores(q, top_k=5, use_graph=False, enforce_abstention=True)
            if ret.abstained or not ret.evidence:
                layer1_caught += 1
                unans_rows.append({"question": q, "layer": "layer1", "abstained": True, "answer": REFUSAL_PHRASE})
                print(f"  [L2 unans {idx:02d}/{len(unanswerable)}] layer1-abstained: {q}", flush=True)
            else:
                ans = client.answer(q, ret.evidence, max_semantic_calls=4)
                if ans.refused or REFUSAL_PHRASE in ans.answer or ans.answer.strip().startswith("I found relevant material"):
                    layer2_caught += 1
                    status_lbl = "layer2-refused/unverified"
                else:
                    false_answered += 1
                    status_lbl = "FALSE-ANSWER"
                print(f"  [L2 unans {idx:02d}/{len(unanswerable)}] {status_lbl}: {q}", flush=True)
                unans_rows.append({
                    "question": q,
                    "layer": "layer2",
                    "abstained": ans.refused or (REFUSAL_PHRASE in ans.answer),
                    "refused_flag": ans.refused,
                    "claim_counts": (ans.metadata.get("claim_summary") or {}).get("counts"),
                    "answer": ans.answer,
                })

        ans_rows: List[Dict[str, Any]] = []
        false_abstained = 0
        for idx, item in enumerate(answerable_sample, start=1):
            q = item["question"]
            ret = retriever.retrieve_with_scores(q, top_k=5, use_graph=False, enforce_abstention=True)
            if ret.abstained or not ret.evidence:
                false_abstained += 1
                ans_rows.append({"question": q, "abstained": True, "answer": REFUSAL_PHRASE})
                print(f"  [L2 ans   {idx:02d}/{len(answerable_sample)}] FALSE-ABSTAIN: {q}", flush=True)
            else:
                ans = client.answer(q, ret.evidence, max_semantic_calls=6)
                if ans.refused:
                    false_abstained += 1
                    print(f"  [L2 ans   {idx:02d}/{len(answerable_sample)}] FALSE-ABSTAIN: {q}", flush=True)
                else:
                    print(f"  [L2 ans   {idx:02d}/{len(answerable_sample)}] answered: {q}", flush=True)
                ans_rows.append({
                    "question": q,
                    "abstained": ans.refused,
                    "claim_counts": (ans.metadata.get("claim_summary") or {}).get("counts"),
                    "answer": ans.answer,
                })
    finally:
        client.complete = orig_complete

    total_u = len(unanswerable)
    total_a = len(answerable_sample)
    total_caught = layer1_caught + layer2_caught
    return {
        "model": client.model,
        "unanswerable_total": total_u,
        "layer1_caught": layer1_caught,
        "layer2_caught_or_unverified": layer2_caught,
        "unanswerable_false_answered": false_answered,
        "combined_unanswerable_recall": round(total_caught / total_u, 3) if total_u else None,
        "answerable_sample_total": total_a,
        "answerable_false_abstained": false_abstained,
        "unanswerable_cases": unans_rows,
        "answerable_sample_cases": ans_rows,
    }


def run_decomposition_eval(client: GroqClient, evidence_by_id: Dict[str, Evidence], paced_complete) -> Dict[str, Any]:
    cases = [
        {
            "id": "decomp_meeting_chain",
            "question": "What bottleneck did the team face, what solution was proposed, and what does the PDF spec say Redis is?",
            "evidence_ids": ["meeting_audio_1", "meeting_audio_2", "architecture_page_2"],
            "expected_fact_groups": [["peak traffic", "database load"], ["redis", "latency"], ["in-memory"]],
        },
        {
            "id": "decomp_reel_tokens",
            "question": "Compare English, Hindi, Kannada, and Malayalam token counts for the same sentence.",
            "evidence_ids": ["reel_audio_0"],
            "expected_fact_groups": [["9"], ["40"], ["79"], ["95"]],
        },
        {
            "id": "decomp_reel_study",
            "question": "What did the 2026 healthcare study find and what does the speaker advise?",
            "evidence_ids": ["reel_audio_1"],
            "expected_fact_groups": [["22"], ["native script"], ["beyond english"]],
        },
        {
            "id": "decomp_budget_slide",
            "question": "What metrics appear on the 450-token budget slide?",
            "evidence_ids": ["reel_frame_15"],
            "expected_fact_groups": [["450"], ["4.4"], ["78%"]],
        },
        {
            "id": "decomp_pdf_overview",
            "question": "What modalities does ContextMesh ingest?",
            "evidence_ids": ["architecture_page_1"],
            "expected_fact_groups": [["pdf"], ["image"], ["audio"]],
        },
        {
            "id": "decomp_tokenizer_fix",
            "question": "What happens when you improve the tokenizer according to the reel?",
            "evidence_ids": ["reel_audio_0"],
            "expected_fact_groups": [["79"], ["15"]],
        },
        {
            "id": "decomp_unanswerable_mix",
            "question": "What does the speaker say about Redis caching and how much does AWS RDS cost per month?",
            "evidence_ids": ["meeting_audio_2", "architecture_page_2"],
            "expected_fact_groups": [["redis"]],
            "forbidden_substrings": ["$", "per month"],
        },
        {
            "id": "decomp_pg_isolation",
            "question": "List the facts established about PostgreSQL and system isolation separately.",
            "evidence_ids": [],
            "custom_evidence": [
                {"id": "a_pg", "content": "PostgreSQL handles our transactions.", "modality": "audio", "source": "lecture.mp4", "start_s": 0.0, "end_s": 5.0},
                {"id": "a_iso", "content": "Our system supports strict isolation.", "modality": "audio", "source": "lecture.mp4", "start_s": 30.0, "end_s": 35.0},
            ],
            "expected_fact_groups": [["postgresql", "transactions"], ["strict isolation"]],
        },
    ]

    rows: List[Dict[str, Any]] = []
    parsed_ok = 0
    total_claims = 0
    fabricated_ids = 0
    total_expected_groups = 0
    hit_groups = 0
    distinct_atomic_hits = 0
    forbidden_leaks = 0

    for idx, case in enumerate(cases, start=1):
        if "custom_evidence" in case:
            evs = [Evidence.from_dict(x) for x in case["custom_evidence"]]
        else:
            evs = [evidence_by_id[eid] for eid in case["evidence_ids"]]
        allowed = {e.id for e in evs}
        sys_p, usr_p = build_structured_claims_prompt(case["question"], evs)
        raw = paced_complete(sys_p, usr_p)
        claims = parse_claims(raw)

        if claims is None:
            rows.append({"id": case["id"], "parsed": False, "raw": raw[:400]})
            total_expected_groups += len(case["expected_fact_groups"])
            print(f"  [decomp {idx:02d}/{len(cases)}] PARSE-FAIL {case['id']}", flush=True)
            continue

        parsed_ok += 1
        total_claims += len(claims)
        bad_ids = [
            eid
            for c in claims
            for eid in (c.get("evidence_ids") or [])
            if eid not in allowed
        ]
        fabricated_ids += len(bad_ids)

        claim_texts = [str(c.get("text") or "").lower() for c in claims]
        matched_claim_indices = set()
        case_hits = 0
        for group in case["expected_fact_groups"]:
            total_expected_groups += 1
            hit_idx = next(
                (c_idx for c_idx, txt in enumerate(claim_texts) if all(kw in txt for kw in group)),
                None,
            )
            if hit_idx is not None:
                hit_groups += 1
                case_hits += 1
                matched_claim_indices.add(hit_idx)
        distinct_atomic_hits += len(matched_claim_indices)

        leaks = [
            kw for kw in case.get("forbidden_substrings", [])
            if any(kw in txt for txt in claim_texts)
        ]
        forbidden_leaks += len(leaks)
        print(
            f"  [decomp {idx:02d}/{len(cases)}] {case['id']:<24} claims={len(claims)} "
            f"hits={case_hits}/{len(case['expected_fact_groups'])} bad_ids={len(bad_ids)} leaks={len(leaks)}",
            flush=True,
        )

        rows.append({
            "id": case["id"],
            "parsed": True,
            "num_claims": len(claims),
            "expected_groups": len(case["expected_fact_groups"]),
            "groups_hit": case_hits,
            "distinct_claims_matching_groups": len(matched_claim_indices),
            "fabricated_ids": bad_ids,
            "forbidden_leaks": leaks,
            "claims": claims,
        })

    n = len(cases)
    return {
        "model": client.model,
        "total_cases": n,
        "parse_success_rate": round(parsed_ok / n, 3) if n else None,
        "avg_claims_per_answer": round(total_claims / parsed_ok, 2) if parsed_ok else None,
        "fact_group_recall": round(hit_groups / total_expected_groups, 3) if total_expected_groups else None,
        "distinct_atomic_ratio": round(distinct_atomic_hits / total_expected_groups, 3) if total_expected_groups else None,
        "fabricated_id_count": fabricated_ids,
        "forbidden_unsupported_leak_count": forbidden_leaks,
        "cases": rows,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run live Groq Layer-2 abstention and decomposition checks.")
    parser.add_argument("--model", default=None, help="Optional Groq model override.")
    parser.add_argument("--sleep-s", type=float, default=6.5, help="Minimum spacing between API calls.")
    args = parser.parse_args()

    client = GroqClient(model=args.model, temperature=0.0, max_tokens=2048)
    paced_complete = _make_paced_complete(client, sleep_s=args.sleep_s)
    evidence = load_evidence_file()
    evidence_by_id = {ev.id: ev for ev in evidence}
    retriever = ContextMeshRetriever(evidence=evidence, use_dense=True)

    l2 = run_layer2_abstention(client, retriever, paced_complete)
    l2_path = os.path.join(root_dir, "eval", "abstention_layer2_results.json")
    with open(l2_path, "w", encoding="utf-8") as f:
        json.dump(l2, f, indent=2)
    print(
        f"[Layer-2 Abstention] combined_unanswerable_recall={l2['combined_unanswerable_recall']} "
        f"(L1={l2['layer1_caught']}, L2={l2['layer2_caught_or_unverified']}, "
        f"false_answered={l2['unanswerable_false_answered']}/{l2['unanswerable_total']}), "
        f"answerable_false_abstained={l2['answerable_false_abstained']}/{l2['answerable_sample_total']}",
        flush=True,
    )

    dec = run_decomposition_eval(client, evidence_by_id, paced_complete)
    dec_path = os.path.join(root_dir, "eval", "decomposition_results_groq.json")
    with open(dec_path, "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=2)
    print(
        f"[Decomposition] parse_success={dec['parse_success_rate']} "
        f"avg_claims={dec['avg_claims_per_answer']} "
        f"fact_recall={dec['fact_group_recall']} "
        f"distinct_atomic_ratio={dec['distinct_atomic_ratio']} "
        f"fabricated_ids={dec['fabricated_id_count']} "
        f"forbidden_leaks={dec['forbidden_unsupported_leak_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
