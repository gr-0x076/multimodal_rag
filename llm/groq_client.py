"""
ContextMesh — Thin, Honest Groq LLM Client.

No mock/canned answers and no silent fallbacks:
  - Uses SYSTEM_PROMPT, REFUSAL_PHRASE, and build_grounded_prompt from retrieval/grounding.py (SSOT).
  - Returns REFUSAL_PHRASE immediately when retrieved evidence is empty (abstention cutoff).
  - Raises RuntimeError if GROQ_API_KEY is missing/unconfigured, and propagates API errors
    after logging instead of fabricating responses.
  - Verifies inline citations via retrieval/verify.py before returning.
"""

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(root_dir, ".env"))
except ImportError:
    pass

from knowledge.schema import Evidence, GroundedAnswer
from knowledge.relationships import build_relationship_store
from retrieval.claim_verifier import (
    SemanticChecker,
    make_llm_semantic_checker,
    parse_claims,
    reconstruct_answer,
    summarize_verification_results,
    verify_claims,
)
from retrieval.grounding import (
    REFUSAL_PHRASE,
    UNVERIFIED_PHRASE,
    build_grounded_answer,
    build_grounded_prompt,
    build_structured_claims_prompt,
)
from retrieval.verify import verify_answer_with_citations

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "openai/gpt-oss-120b"


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    key = (api_key or os.environ.get("GROQ_API_KEY") or "").strip()
    if not key or key.startswith("your_") or key in {"gsk_placeholder", "gsk_your_groq_api_key_here"}:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and set a valid Groq key."
        )
    return key


class GroqClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        use_llm_semantic_checker: bool = True,
        max_semantic_calls: Optional[int] = 12,
    ):
        self.api_key = api_key
        self.model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_llm_semantic_checker = use_llm_semantic_checker
        self.max_semantic_calls = max_semantic_calls

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        key = _resolve_api_key(self.api_key)
        from groq import Groq

        client = Groq(api_key=key)
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception:
            logger.exception("Groq API call failed for model=%s", self.model)
            raise
        return (response.choices[0].message.content or "").strip()

    def answer(
        self,
        question: str,
        evidence: List[Evidence],
        *,
        verify_claim_level: bool = True,
        semantic_checker: Optional[SemanticChecker] = None,
        disable_semantic_checker: bool = False,
        max_semantic_calls: Optional[int] = None,
    ) -> GroundedAnswer:
        # Objective abstention gate: empty evidence never hits the LLM.
        if not evidence:
            return build_grounded_answer(
                query=question,
                answer_text=REFUSAL_PHRASE,
                cited_evidence=[],
                engine="abstention-cutoff",
                citations=[],
                refused=True,
                metadata={"model": None, "evidence_count": 0},
            )

        if not verify_claim_level:
            system_prompt, user_prompt = build_grounded_prompt(question, evidence)
            raw_answer = self.complete(system_prompt, user_prompt)
            verified_answer, citations = verify_answer_with_citations(raw_answer, evidence)
            return build_grounded_answer(
                query=question,
                answer_text=verified_answer,
                cited_evidence=evidence,
                engine="groq",
                citations=citations,
                refused=(REFUSAL_PHRASE in verified_answer),
                metadata={
                    "model": self.model,
                    "evidence_count": len(evidence),
                    "raw_answer": raw_answer,
                    "claim_verification_mode": "citation_only",
                },
            )

        # Structured claim generation + independent backend verification + citation check
        system_prompt, user_prompt = build_structured_claims_prompt(question, evidence)
        raw_answer = self.complete(system_prompt, user_prompt)

        claims = parse_claims(raw_answer)
        if claims is None:
            if REFUSAL_PHRASE in raw_answer:
                return build_grounded_answer(
                    query=question,
                    answer_text=REFUSAL_PHRASE,
                    cited_evidence=evidence,
                    engine="groq",
                    citations=[],
                    refused=True,
                    metadata={
                        "model": self.model,
                        "evidence_count": len(evidence),
                        "raw_answer": raw_answer,
                        "claim_verification_mode": "refusal",
                        "claim_results": [],
                    },
                )
            # Fail closed when non-refusal output is not valid structured claims JSON
            return build_grounded_answer(
                query=question,
                answer_text=UNVERIFIED_PHRASE,
                cited_evidence=evidence,
                engine="groq",
                citations=[],
                refused=False,
                metadata={
                    "model": self.model,
                    "evidence_count": len(evidence),
                    "raw_answer": raw_answer,
                    "claim_verification_mode": "structured_parse_failed",
                    "claim_results": [],
                },
            )

        if not claims:
            return build_grounded_answer(
                query=question,
                answer_text=REFUSAL_PHRASE,
                cited_evidence=evidence,
                engine="groq",
                citations=[],
                refused=True,
                metadata={
                    "model": self.model,
                    "evidence_count": len(evidence),
                    "raw_answer": raw_answer,
                    "claim_verification_mode": "empty_claims",
                    "claim_results": [],
                },
            )

        if disable_semantic_checker:
            active_checker: Optional[SemanticChecker] = None
        elif semantic_checker is not None:
            active_checker = semantic_checker
        elif self.use_llm_semantic_checker:
            active_checker = make_llm_semantic_checker(self.complete)
        else:
            active_checker = None

        evidence_by_id = {ev.id: ev for ev in evidence}
        relationship_store = build_relationship_store(evidence)
        call_budget = self.max_semantic_calls if max_semantic_calls is None else max_semantic_calls
        verifier_stats: dict = {}
        claim_results = verify_claims(
            claims,
            evidence=evidence_by_id,
            relationship_store=relationship_store,
            semantic_checker=active_checker,
            max_semantic_calls=call_budget,
            stats_out=verifier_stats,
        )
        reconstructed = reconstruct_answer(claim_results, evidence_store=evidence_by_id)
        verified_answer, citations = verify_answer_with_citations(reconstructed, evidence)
        claim_summary = summarize_verification_results(claim_results)

        return build_grounded_answer(
            query=question,
            answer_text=verified_answer,
            cited_evidence=evidence,
            engine="groq",
            citations=citations,
            refused=(REFUSAL_PHRASE in verified_answer),
            metadata={
                "model": self.model,
                "evidence_count": len(evidence),
                "raw_answer": raw_answer,
                "claim_verification_mode": "structured_claims",
                "claim_results": claim_results,
                "claim_summary": claim_summary,
                "semantic_checker_enabled": active_checker is not None,
                "semantic_stats": verifier_stats,
            },
        )


def query_groq_with_engine(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> Tuple[str, str]:
    """Send a prompt to Groq and return `(response_text, 'groq')`. Raises on failure."""
    client = GroqClient(model=model, temperature=temperature, max_tokens=max_tokens)
    return client.complete(system_prompt, user_prompt), "groq"


def query_groq(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    text, _ = query_groq_with_engine(system_prompt, user_prompt, model, temperature, max_tokens)
    return text


def generate_grounded_answer(
    query: str,
    context_evidence: List[Evidence],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> GroundedAnswer:
    """High-level grounded synthesis helper returning a verified `GroundedAnswer`."""
    client = GroqClient(api_key=api_key, model=model_name, temperature=0.0)
    return client.answer(query, context_evidence)
