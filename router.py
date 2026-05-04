"""
router.py
=========
Smart Query Router for Attention-Based RAG
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Routing logic:
  1. FAISS retrieval  → if top score ≥ RETRIEVAL_THRESHOLD  → RAG (document-grounded)
  2. Math query?      → Mistral direct (no context needed)
  3. DuckDuckGo search → if snippets found → web-grounded answer
  4. Fallback         → Mistral direct (general knowledge)

Every answer is labelled with its source mode so you always know how it was answered.

Install:
  pip install duckduckgo-search
"""

import os
import re
import time
import sys
import logging
import warnings
from datetime import datetime
from pathlib import Path


_BNB_SIZE_WARNING_RE = r".*_check_is_size will be removed in a future PyTorch release.*"
_DDGS_RENAME_WARNING_RE = r".*duckduckgo_search.*renamed to `ddgs`.*"  # no longer emitted after migration to ddgs

# Ensure the warning rule is active before heavy imports (torch/bitsandbytes).
_pywarn = os.environ.get("PYTHONWARNINGS", "")
_bnb_rule = "ignore:.*_check_is_size will be removed in a future PyTorch release.*:FutureWarning"
if _bnb_rule not in _pywarn:
    os.environ["PYTHONWARNINGS"] = f"{_pywarn},{_bnb_rule}" if _pywarn else _bnb_rule


def _configure_text_output() -> None:
    """Avoid Windows encoding crashes when status lines contain Unicode."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_configure_text_output()
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=_BNB_SIZE_WARNING_RE,
    append=False,
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=_DDGS_RENAME_WARNING_RE,
    append=False,
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module=r"duckduckgo_search(\..*)?",
    append=False,
)

from enum import Enum
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import requests
from ddgs import DDGS

from generation import RAGPipeline, build_prompt, generate_answer, SYSTEM_PROMPT
from retrieval_pipeline import retrieve, format_context

# ── Routing thresholds ────────────────────────────────────────────────────────
RETRIEVAL_THRESHOLD = 0.35   # cosine similarity — above this → use docs
WEB_MAX_RESULTS     = 4      # Google snippets to fetch per query
WEB_MIN_CHARS       = 200    # minimum snippet chars to trust web results
MAX_WEB_CONTEXT     = 2000   # chars of web context fed to LLM
SERPAPI_KEY         = os.environ.get("SERPAPI_KEY", "")  # set via env var


# ══════════════════════════════════════════════════════════════════════════════
# ROUTE ENUM
# ══════════════════════════════════════════════════════════════════════════════

class Route(str, Enum):
    RAG        = "📚 RAG (document)"
    MATH       = "🧮 Mistral (math/direct)"
    WEB        = "🌐 Web search"
    FALLBACK   = "🤖 Mistral (fallback)"


@dataclass
class RouterResult:
    answer:  str
    route:   Route
    score:   float = 0.0          # retrieval score (if RAG route)
    sources: List[Dict] = field(default_factory=list)
    web_snippets: List[str] = field(default_factory=list)
    latency: float = 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 1. MATH / CALCULATION DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

_MATH_PATTERNS = re.compile(
    r"""
    (
        \d+\s*[\+\-\*\/\^]\s*\d+         # arithmetic: 3 + 4, 2^8
      | (sqrt|log|ln|sin|cos|tan)\s*\(   # math functions
      | \b(integral|derivative|matrix|eigenvalue|determinant|factorial)\b
      | \b(solve|compute|calculate|evaluate|simplify|differentiate|integrate)\b
      | \b\d+\s*(plus|minus|times|divided\s*by)\s*\d+\b
      | what\s+is\s+\d+                  # "what is 144 / 12"
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

def is_math_query(query: str) -> bool:
    return bool(_MATH_PATTERNS.search(query))


# ══════════════════════════════════════════════════════════════════════════════
# 2. WEB SEARCH (DuckDuckGo — free, no API key needed)
# ══════════════════════════════════════════════════════════════════════════════

def web_search(query: str, max_results: int = WEB_MAX_RESULTS) -> List[Dict]:
    """
    Fetch DuckDuckGo text snippets for *query*.
    Returns a list of dicts with keys: title, body, href.
    Completely free — no API key or account required.
    """
    try:
        with DDGS() as ddgs:
            raw = ddgs.text(query, max_results=max_results)
            results = [
                {
                    "title": r.get("title", ""),
                    "body":  r.get("body", ""),
                    "href":  r.get("href", ""),
                }
                for r in raw
            ]
        return results
    except Exception as exc:
        print(f"  [web search error] {exc}")
        return []


def format_web_context(results: List[Dict], max_chars: int = MAX_WEB_CONTEXT) -> str:
    """Turn web search snippets into a context string for the LLM."""
    parts = []
    total = 0
    for r in results:
        block = f"[{r.get('title', 'Web')}]\n{r.get('body', '')}\n\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "".join(parts).strip()


# ══════════════════════════════════════════════════════════════════════════════
# 3. PROMPT BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

_MATH_SYSTEM = (
    "You are a precise academic assistant. Solve the following problem step by step. "
    "Show your reasoning clearly. Give the final numerical answer on its own line."
)

_WEB_SYSTEM = (
    "You are a helpful assistant. Answer the question using the provided web search "
    "results. Be concise and accurate. Cite the source title when helpful."
)

_FALLBACK_SYSTEM = (
    "You are a knowledgeable academic assistant. Answer the following question clearly "
    "and concisely based on your general knowledge."
)


def _mistral_prompt(system: str, user: str) -> str:
    return (
        f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n"
        f"{user} [/INST]"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 4. SMART ROUTER
# ══════════════════════════════════════════════════════════════════════════════

class SmartRouter:
    """
    Wraps RAGPipeline and adds web search + Mistral fallback routing.

    Usage
    -----
    >>> router = SmartRouter()
    >>> result = router.ask("What is 144 divided by 12?")
    >>> print(result.route, result.answer)
    """

    def __init__(
        self,
        rag: Optional[RAGPipeline] = None,
        retrieval_threshold: float = RETRIEVAL_THRESHOLD,
    ):
        self.rag       = rag or RAGPipeline()
        self.threshold = retrieval_threshold

    # ── public API ────────────────────────────────────────────────────────────

    def ask(self, query: str, stream: bool = True) -> RouterResult:
        t0 = time.time()
        result = self._route(query, stream=stream)
        result.latency = round(time.time() - t0, 2)
        return result

    # ── routing logic ─────────────────────────────────────────────────────────

    def _route(self, query: str, stream: bool) -> RouterResult:
        rag = self.rag

        # ── Step 1: try retrieval ─────────────────────────────────────────────
        retrieved = retrieve(
            query, rag.index, rag.chunks, rag.sources, rag.embed_model
        )
        top_score = retrieved[0]["score"] if retrieved else 0.0

        if top_score >= self.threshold:
            return self._rag_answer(query, retrieved, top_score, stream)

        print(f"  [router] retrieval score {top_score:.3f} < {self.threshold} → routing out")

        # ── Step 2: math / calculation? ───────────────────────────────────────
        if is_math_query(query):
            print(f"  [router] detected math query → Mistral direct")
            return self._math_answer(query, stream)

        # ── Step 3: web search ────────────────────────────────────────────────
        print(f"  [router] trying web search …")
        snippets = web_search(query)
        context  = format_web_context(snippets)

        if len(context) >= WEB_MIN_CHARS:
            print(f"  [router] web search returned {len(context)} chars → web-grounded")
            return self._web_answer(query, snippets, context, stream)

        # ── Step 4: Mistral fallback ──────────────────────────────────────────
        print(f"  [router] no useful web results → Mistral fallback")
        return self._fallback_answer(query, stream)

    # ── answer generators ─────────────────────────────────────────────────────

    def _rag_answer(self, query, retrieved, score, stream) -> RouterResult:
        context = format_context(retrieved, max_chars=2500)
        prompt  = build_prompt(query, context)
        if stream:
            self._print_header(query, Route.RAG, f"score={score:.3f}")
        answer = generate_answer(prompt, self.rag.tokenizer, self.rag.model, stream=stream)
        answer = answer.replace("</s>", "").strip()
        return RouterResult(answer=answer, route=Route.RAG, score=score, sources=retrieved)

    def _math_answer(self, query, stream) -> RouterResult:
        prompt = _mistral_prompt(_MATH_SYSTEM, f"Problem: {query}")
        if stream:
            self._print_header(query, Route.MATH)
        answer = generate_answer(prompt, self.rag.tokenizer, self.rag.model, stream=stream)
        answer = answer.replace("</s>", "").strip()
        return RouterResult(answer=answer, route=Route.MATH)

    def _web_answer(self, query, snippets, context, stream) -> RouterResult:
        user_msg = f"Web search results:\n{'─'*50}\n{context}\n{'─'*50}\n\nQuestion: {query}"
        prompt   = _mistral_prompt(_WEB_SYSTEM, user_msg)
        if stream:
            self._print_header(query, Route.WEB, f"{len(snippets)} snippets")
        answer = generate_answer(prompt, self.rag.tokenizer, self.rag.model, stream=stream)
        answer = answer.replace("</s>", "").strip()
        return RouterResult(answer=answer, route=Route.WEB, web_snippets=[s.get("body","") for s in snippets])

    def _fallback_answer(self, query, stream) -> RouterResult:
        prompt = _mistral_prompt(_FALLBACK_SYSTEM, f"Question: {query}")
        if stream:
            self._print_header(query, Route.FALLBACK)
        answer = generate_answer(prompt, self.rag.tokenizer, self.rag.model, stream=stream)
        answer = answer.replace("</s>", "").strip()
        return RouterResult(answer=answer, route=Route.FALLBACK)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _print_header(query: str, route: Route, detail: str = ""):
        detail_str = f"  [{detail}]" if detail else ""
        print(f"\n{'─'*60}")
        print(f"Q: {query}")
        print(f"Route: {route.value}{detail_str}")
        print(f"{'─'*60}")
        print("A: ", end="", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def interactive_router(router: SmartRouter):
    print("\n" + "=" * 60)
    print("  Smart RAG Router — Academic QA")
    print("  Answers from: docs | web | Mistral")
    print("  Type 'quit' to exit")
    print("=" * 60)

    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query or query.lower() in {"quit", "exit", "q"}:
            break

        result = router.ask(query, stream=True)
        print(f"\n\n  [{result.route.value}  |  {result.latency}s]")


def setup_run_logging(log_dir: str = "logs") -> Path:
    """Redirect full process stdout/stderr to a timestamped log file."""
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = directory / f"router_run_{timestamp}.log"
    print(f"[log] saving this run to: {log_path.resolve()}")

    log_file = log_path.open("a", encoding="utf-8", buffering=1)

    # Redirect at file-descriptor level to capture native-library output as well.
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(log_file.fileno(), 1)
    os.dup2(log_file.fileno(), 2)
    sys.stdout = os.fdopen(1, "w", encoding="utf-8", buffering=1, closefd=False)
    sys.stderr = os.fdopen(2, "w", encoding="utf-8", buffering=1, closefd=False)

    # Some libraries configure logging handlers at import time; repoint them.
    for logger_obj in (logging.getLogger(), *logging.Logger.manager.loggerDict.values()):
        if isinstance(logger_obj, logging.Logger):
            for handler in logger_obj.handlers:
                if isinstance(handler, logging.StreamHandler):
                    handler.setStream(sys.stderr)

    print(f"[log] run started: {datetime.now().isoformat(timespec='seconds')}")
    return log_path


if __name__ == "__main__":
    setup_run_logging()
    router = SmartRouter()
    interactive_router(router)
