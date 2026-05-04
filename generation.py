"""
generation.py
=============
Answer Generation for Attention-Based RAG
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Pipeline:
  Query → Retrieve (FAISS) → Build Prompt → Mistral-7B → Answer

Requirements (add to requirements.txt):
  pip install accelerate bitsandbytes

HuggingFace model:
  mistralai/Mistral-7B-Instruct-v0.2
  (Downloaded automatically on first run; ~14 GB, cached locally)

Memory:
  4-bit quantization (QLoRA-style) reduces GPU RAM to ~5-6 GB.
  Set LOAD_IN_4BIT = False if you have 16+ GB VRAM for full precision.
"""

import sys
import warnings
import textwrap
from typing import List, Dict, Optional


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
warnings.filterwarnings("ignore", category=UserWarning)

# Silence a known bitsandbytes + PyTorch deprecation warning that can spam output.
_BNB_SIZE_WARNING_RE = r".*_check_is_size will be removed in a future PyTorch release.*"
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=_BNB_SIZE_WARNING_RE,
    append=False,
)

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextStreamer,
)

from retrieval_pipeline import (
    load_retriever,
    retrieve,
    format_context,
    TOP_K,
    INDEX_PATH,
)

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_ID     = "mistralai/Mistral-7B-Instruct-v0.2"
LOAD_IN_4BIT = True       # False → full precision (needs ~16 GB VRAM)
MAX_NEW_TOKENS = 512      # max tokens in the generated answer
TEMPERATURE    = 0.2      # low = focused/factual; high = creative
TOP_P          = 0.90


# ══════════════════════════════════════════════════════════════════════════════
# 1. MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_id: str = MODEL_ID, load_in_4bit: bool = LOAD_IN_4BIT):
    """
    Download (first run) and load Mistral-7B-Instruct with optional
    4-bit quantization to reduce VRAM usage.

    Returns
    -------
    tokenizer, model
    """
    print(f"\n  Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token   # Mistral has no pad token

    if load_in_4bit:
        print("  Quantization: 4-bit (bitsandbytes)  →  ~5-6 GB VRAM")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",          # fills GPU, spills to CPU if needed
        )
    else:
        print("  Quantization: none  →  ~14-16 GB VRAM")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    model.eval()
    print(f"  Model loaded on: {next(model.parameters()).device}")
    return tokenizer, model


# ══════════════════════════════════════════════════════════════════════════════
# 2. PROMPT CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are an academic assistant helping students understand course material. "
    "Answer the question using ONLY the provided context. "
    "If the context does not contain enough information, say so clearly. "
    "Be concise, accurate, and cite the source when helpful."
)


def build_prompt(query: str, context: str) -> str:
    """
    Format input for Mistral Instruct using the [INST] chat template.

    Mistral Instruct template:
      <s>[INST] <<SYS>>\\n{system}\\n<</SYS>>\\n\\n{user} [/INST]
    """
    user_message = (
        f"Context from course documents:\n"
        f"{'─' * 60}\n"
        f"{context}\n"
        f"{'─' * 60}\n\n"
        f"Question: {query}"
    )

    prompt = (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{user_message} [/INST]"
    )
    return prompt


# ══════════════════════════════════════════════════════════════════════════════
# 3. GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_answer(
    prompt: str,
    tokenizer,
    model,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    stream: bool = True,
) -> str:
    """
    Run Mistral-7B on *prompt* and return the generated answer string.

    Parameters
    ----------
    stream : if True, tokens are printed as they are generated (better UX).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    streamer = TextStreamer(tokenizer, skip_prompt=True) if stream else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            message=_BNB_SIZE_WARNING_RE,
            module=r"bitsandbytes\\.backends\\.cuda\\.ops",
        )
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            )

    # Decode only the newly generated tokens (skip the prompt)
    answer_ids = output_ids[0][input_len:]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    return answer


# ══════════════════════════════════════════════════════════════════════════════
# 4. FULL RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Usage
    -----
    >>> rag = RAGPipeline()
    >>> answer = rag.ask("What is the bias-variance tradeoff?")
    """

    def __init__(
        self,
        index_prefix: str = INDEX_PATH,
        model_id: str = MODEL_ID,
        load_in_4bit: bool = LOAD_IN_4BIT,
        top_k: int = TOP_K,
    ):
        print("=" * 60)
        print("  RAG Pipeline — Initialising")
        print("=" * 60)

        print("\n[1] Loading retriever …")
        self.index, self.chunks, self.sources, self.embed_model = (
            load_retriever(index_prefix)
        )
        self.top_k = top_k

        print("\n[2] Loading Mistral-7B …")
        self.tokenizer, self.model = load_model(model_id, load_in_4bit)

        print("\n  ✓ RAG Pipeline ready.\n")

    # ── public API ────────────────────────────────────────────────────────────

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        stream: bool = True,
        return_sources: bool = False,
    ) -> str | Dict:
        """
        Answer *query* using retrieved context.

        Parameters
        ----------
        top_k          : override number of retrieved chunks
        stream         : print tokens as generated
        return_sources : also return the retrieved chunks

        Returns
        -------
        answer string, or dict with 'answer' and 'sources' keys.
        """
        k = top_k or self.top_k

        # Step A — Retrieve
        results = retrieve(
            query, self.index, self.chunks, self.sources, self.embed_model, k
        )
        context = format_context(results, max_chars=2500)

        # Step B — Build prompt
        prompt = build_prompt(query, context)

        # Step C — Generate
        if stream:
            print(f"\n{'─' * 60}")
            print(f"Q: {query}")
            print(f"{'─' * 60}")
            print("A: ", end="", flush=True)

        answer = generate_answer(
            prompt, self.tokenizer, self.model, stream=stream
        )

        if return_sources:
            return {"answer": answer, "sources": results}
        return answer

    def show_retrieved(self, query: str, top_k: Optional[int] = None):
        """Print the chunks that would be retrieved for *query*."""
        k = top_k or self.top_k
        results = retrieve(
            query, self.index, self.chunks, self.sources, self.embed_model, k
        )
        print(f"\nTop-{k} chunks for: '{query}'")
        print("─" * 60)
        for r in results:
            print(f"[{r['rank']}] score={r['score']:.4f} | {r['source']}")
            snippet = r["chunk"].replace("\n", " ")[:300]
            print(f"    {snippet}…\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def interactive_qa(rag: RAGPipeline):
    """Simple REPL for question answering."""
    print("\n" + "=" * 60)
    print("  Academic QA — Powered by RAG + Mistral-7B")
    print("  Commands: 'sources <query>' | 'quit'")
    print("=" * 60)

    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query or query.lower() in {"quit", "exit", "q"}:
            break

        if query.lower().startswith("sources "):
            rag.show_retrieved(query[8:].strip())
            continue

        rag.ask(query, stream=True)
        print()   # newline after streamed output


if __name__ == "__main__":
    rag = RAGPipeline()
    interactive_qa(rag)
