"""
retrieval_pipeline.py
=====================
Document Processing & Retrieval Pipeline for Attention-Based RAG
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Pipeline:
  1. Load   — PDF + text files from a folder
  2. Chunk  — Split into overlapping windows
  3. Embed  — Encode with sentence-transformers (all-MiniLM-L6-v2)
  4. Index  — FAISS IndexFlatIP (cosine similarity after L2-norm)
  5. Save   — Persist index + metadata to disk
  6. Query  — Embed a question → retrieve top-k chunks
"""

import os
import sys
import pickle
from pathlib import Path
from typing import List, Tuple, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Optional PDF support (PyMuPDF) ───────────────────────────────────────────
try:
    import fitz  # pip install pymupdf
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

# ── Configuration ─────────────────────────────────────────────────────────────
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 100   # overlap between consecutive chunks
TOP_K         = 5     # number of chunks to retrieve per query
INDEX_PATH    = "rag_index"  # prefix for saved files


# ══════════════════════════════════════════════════════════════════════════════
# 1. DOCUMENT LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_text_file(path: str) -> str:
    """Read a plain-text or markdown file."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf_file(path: str) -> str:
    """Extract text from a PDF using PyMuPDF."""
    if not HAS_PYMUPDF:
        raise ImportError(
            "PyMuPDF not installed. Run: pip install pymupdf"
        )
    doc = fitz.open(path)
    pages = [page.get_text("text") for page in doc]
    return "\n".join(pages)


def load_documents(folder: str) -> List[Tuple[str, str]]:
    """
    Walk *folder* and load all supported files.

    Returns
    -------
    List of (filename, raw_text) tuples.
    """
    supported = {".pdf", ".txt", ".md"}
    docs: List[Tuple[str, str]] = []

    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in supported:
            continue
        try:
            if path.suffix.lower() == ".pdf":
                text = load_pdf_file(str(path))
            else:
                text = load_text_file(str(path))

            if text.strip():
                docs.append((path.name, text))
                print(f"  ✓  {path.name}  ({len(text):,} chars)")
            else:
                print(f"  ⚠  {path.name}  — empty, skipped")
        except Exception as exc:
            print(f"  ✗  {path.name}  — {exc}")

    return docs


# ══════════════════════════════════════════════════════════════════════════════
# 2. TEXT CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split *text* into overlapping character-level windows.

    Parameters
    ----------
    chunk_size : target length of each chunk (characters)
    overlap    : number of characters shared between adjacent chunks
    """
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > 30:          # skip near-empty chunks
            chunks.append(chunk)
        if end == len(text):
            break
        start += step

    return chunks


def process_documents(
    docs: List[Tuple[str, str]],
) -> Tuple[List[str], List[str]]:
    """
    Chunk every document.

    Returns
    -------
    chunks  : flat list of text chunks
    sources : parallel list of source filenames
    """
    all_chunks: List[str] = []
    all_sources: List[str] = []

    for filename, text in docs:
        chunks = chunk_text(text)
        all_chunks.extend(chunks)
        all_sources.extend([filename] * len(chunks))
        print(f"  → {filename}: {len(chunks)} chunks")

    return all_chunks, all_sources


# ══════════════════════════════════════════════════════════════════════════════
# 3 & 4. EMBEDDING + FAISS INDEXING
# ══════════════════════════════════════════════════════════════════════════════

def build_index(
    chunks: List[str],
    model_name: str = EMBED_MODEL,
) -> Tuple[faiss.Index, SentenceTransformer]:
    """
    Encode *chunks* with a SentenceTransformer and build a FAISS index.

    Cosine similarity is used: embeddings are L2-normalised so that inner
    product equals cosine similarity (IndexFlatIP).

    Returns
    -------
    index       : FAISS index ready for search
    embed_model : loaded SentenceTransformer (needed for query encoding)
    """
    print(f"\n  Loading embedding model: {model_name}")
    embed_model = SentenceTransformer(model_name)

    print(f"  Encoding {len(chunks)} chunks …")
    embeddings = embed_model.encode(
        chunks,
        show_progress_bar=True,
        convert_to_numpy=True,
        batch_size=64,
    ).astype("float32")

    # L2-normalise → inner product == cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print(f"  Index ready — {index.ntotal} vectors, dim={dim}")
    return index, embed_model


# ══════════════════════════════════════════════════════════════════════════════
# 5. PERSIST / RESTORE
# ══════════════════════════════════════════════════════════════════════════════

def save_retriever(
    index: faiss.Index,
    chunks: List[str],
    sources: List[str],
    prefix: str = INDEX_PATH,
) -> None:
    """Write FAISS index + metadata to disk."""
    faiss.write_index(index, f"{prefix}.faiss")
    with open(f"{prefix}.meta", "wb") as f:
        pickle.dump({"chunks": chunks, "sources": sources}, f)
    print(f"\n  Saved → {prefix}.faiss  |  {prefix}.meta")


def load_retriever(
    prefix: str = INDEX_PATH,
    model_name: str = EMBED_MODEL,
) -> Tuple[faiss.Index, List[str], List[str], SentenceTransformer]:
    """Load a previously saved retriever from disk."""
    index = faiss.read_index(f"{prefix}.faiss")
    with open(f"{prefix}.meta", "rb") as f:
        meta = pickle.load(f)

    print(f"  Loaded index — {index.ntotal} vectors")
    embed_model = SentenceTransformer(model_name)
    return index, meta["chunks"], meta["sources"], embed_model


# ══════════════════════════════════════════════════════════════════════════════
# 6. RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════════

def retrieve(
    query: str,
    index: faiss.Index,
    chunks: List[str],
    sources: List[str],
    embed_model: SentenceTransformer,
    top_k: int = TOP_K,
) -> List[Dict]:
    """
    Encode *query* and return the top-k most similar chunks.

    Returns
    -------
    List of dicts with keys: rank, score, source, chunk
    """
    q_emb = embed_model.encode(
        [query], convert_to_numpy=True
    ).astype("float32")
    faiss.normalize_L2(q_emb)

    scores, indices = index.search(q_emb, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        results.append({
            "rank":   rank,
            "score":  float(score),
            "source": sources[idx],
            "chunk":  chunks[idx],
        })
    return results


def format_context(results: List[Dict], max_chars: int = 2000) -> str:
    """
    Concatenate retrieved chunks into a single context string for the LLM.
    Stays within *max_chars* to keep prompts manageable.
    """
    parts = []
    total = 0
    for r in results:
        header = f"[Source: {r['source']} | Score: {r['score']:.3f}]\n"
        body   = r["chunk"]
        block  = header + body + "\n\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "".join(parts).strip()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — end-to-end demo / CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def build_from_folder(docs_folder: str, index_prefix: str = INDEX_PATH):
    """Full pipeline: load → chunk → embed → index → save."""
    print("=" * 60)
    print("  RAG — Document Processing & Retrieval Pipeline")
    print("=" * 60)

    print(f"\n[1] Loading documents from: {docs_folder}")
    docs = load_documents(docs_folder)
    if not docs:
        print("  No supported documents found (.pdf / .txt / .md).")
        print("  Add files to the documents/ folder and retry.")
        sys.exit(1)

    print(f"\n[2] Chunking {len(docs)} document(s) …")
    chunks, sources = process_documents(docs)
    print(f"     Total chunks: {len(chunks)}")

    print("\n[3] Embedding & building FAISS index …")
    index, embed_model = build_index(chunks)

    print("\n[4] Saving retriever …")
    save_retriever(index, chunks, sources, prefix=index_prefix)

    return index, chunks, sources, embed_model


def interactive_demo(
    index, chunks, sources, embed_model, top_k: int = TOP_K
):
    """Simple REPL to test retrieval interactively."""
    print("\n" + "=" * 60)
    print("  Interactive Retrieval Demo  (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            query = input("\nQuery: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not query or query.lower() in {"quit", "exit", "q"}:
            break

        results = retrieve(query, index, chunks, sources, embed_model, top_k)
        print()
        for r in results:
            print(f"  [{r['rank']}] score={r['score']:.4f}  source={r['source']}")
            snippet = r["chunk"].replace("\n", " ")[:280]
            print(f"      {snippet}{'…' if len(r['chunk']) > 280 else ''}")
        print(f"\n  — Context ready for LLM ({len(format_context(results))} chars) —")


if __name__ == "__main__":
    DOCS_FOLDER = sys.argv[1] if len(sys.argv) > 1 else "./documents"
    idx, chks, srcs, model = build_from_folder(DOCS_FOLDER)
    interactive_demo(idx, chks, srcs, model)
