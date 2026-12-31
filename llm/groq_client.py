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
from retrieval.grounding import (
    REFUSAL_PHRASE,
    build_grounded_answer,
    build_grounded_prompt,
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
    ):
        self.api_key = api_key
        self.model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens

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

    def answer(self, question: str, evidence: List[Evidence]) -> GroundedAnswer:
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
