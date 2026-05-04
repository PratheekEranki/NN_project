"""
app.py
======
Smart RAG — Web UI with Document Upload
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Features:
  • Upload PDFs / TXT / MD files directly in the browser
  • Auto-processes and indexes uploaded documents into FAISS
  • Ask questions — router answers from your docs, web, math, or Mistral fallback
  • Shows which route was used + source documents

Launch:
    pip install gradio pandas
    python app.py
    → open http://localhost:7860
"""

import os
import sys
import shutil
import warnings
import tempfile
from pathlib import Path
from typing import List, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import gradio as gr

from retrieval_pipeline import (
    load_pdf_file, load_text_file,
    chunk_text, build_index, save_retriever, load_retriever,
    retrieve, format_context,
    EMBED_MODEL, INDEX_PATH,
)
from generation import RAGPipeline, build_prompt, generate_answer
from router import SmartRouter, Route

# ── Upload folder ─────────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploaded_docs")
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Global state ──────────────────────────────────────────────────────────────
_router: SmartRouter | None = None


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _route_badge(route: Route, latency: float) -> str:
    meta = {
        Route.RAG:      ("#2563eb", "📚 Document (RAG)"),
        Route.MATH:     ("#7c3aed", "🧮 Math / Direct"),
        Route.WEB:      ("#059669", "🌐 Web search"),
        Route.FALLBACK: ("#d97706", "🤖 Mistral fallback"),
    }
    color, label = meta.get(route, ("#6b7280", str(route)))
    return (
        f'<span style="background:{color};color:#fff;padding:3px 12px;'
        f'border-radius:12px;font-size:0.82em;font-weight:600;">{label}</span>'
        f'&nbsp;<span style="color:#9ca3af;font-size:0.82em;">⏱ {latency:.1f}s</span>'
    )


def _list_uploaded() -> str:
    files = sorted(UPLOAD_DIR.glob("*"))
    if not files:
        return "_No documents uploaded yet._"
    lines = [f"- `{f.name}`" for f in files if f.suffix.lower() in {".pdf", ".txt", ".md"}]
    return "\n".join(lines) if lines else "_No supported files found._"


# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT UPLOAD + INDEXING
# ══════════════════════════════════════════════════════════════════════════════

def handle_upload(files) -> Tuple[str, str]:
    """
    Save uploaded files to UPLOAD_DIR, then rebuild the FAISS index.
    Returns (status_message, updated file list markdown).
    """
    global _router

    if not files:
        return "⚠️ No files selected.", _list_uploaded()

    saved = []
    for f in files:
        src  = Path(f.name)
        dest = UPLOAD_DIR / src.name
        shutil.copy(src, dest)
        saved.append(src.name)

    status = f"✅ Uploaded: {', '.join(saved)}\n\nBuilding index…"
    yield status, _list_uploaded()

    # Rebuild index from all docs in UPLOAD_DIR
    all_chunks, all_sources = [], []
    errors = []

    for path in sorted(UPLOAD_DIR.glob("*")):
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                text = load_pdf_file(str(path))
            elif ext in {".txt", ".md"}:
                text = load_text_file(str(path))
            else:
                continue

            if not text.strip():
                continue

            chunks = chunk_text(text)
            all_chunks.extend(chunks)
            all_sources.extend([path.name] * len(chunks))
        except Exception as e:
            errors.append(f"{path.name}: {e}")

    if not all_chunks:
        msg = "❌ No text could be extracted from the uploaded files."
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(errors)
        yield msg, _list_uploaded()
        return

    # Build and save FAISS index
    index, embed_model = build_index(all_chunks)
    save_retriever(index, all_chunks, all_sources)

    # Reload router with the new index
    if _router is not None:
        _router.rag.index   = index
        _router.rag.chunks  = all_chunks
        _router.rag.sources = all_sources
        _router.rag.embed_model = embed_model

    n_docs  = len(set(all_sources))
    n_chunks = len(all_chunks)
    status  = (
        f"✅ Indexed **{n_docs} document(s)** → **{n_chunks} chunks**\n\n"
        f"The model is now ready to answer questions from your documents."
    )
    if errors:
        status += "\n\n⚠️ Some files had errors:\n" + "\n".join(errors)

    yield status, _list_uploaded()


def clear_documents() -> Tuple[str, str]:
    """Remove all uploaded documents and reset to the original index."""
    global _router

    for f in UPLOAD_DIR.glob("*"):
        f.unlink()

    # Reload original index if it exists
    if Path(f"{INDEX_PATH}.faiss").exists() and _router is not None:
        try:
            idx, chks, srcs, emb = load_retriever(INDEX_PATH)
            _router.rag.index       = idx
            _router.rag.chunks      = chks
            _router.rag.sources     = srcs
            _router.rag.embed_model = emb
            return "✅ Cleared uploads. Reverted to original document index.", _list_uploaded()
        except Exception:
            pass

    return "✅ All uploaded documents removed.", _list_uploaded()


# ══════════════════════════════════════════════════════════════════════════════
# CHAT
# ══════════════════════════════════════════════════════════════════════════════

def chat(question: str, history: list):
    """Handle a user question and return updated chat + metadata."""
    global _router

    question = question.strip()
    if not question:
        return history, history, "<em style='color:#9ca3af'>—</em>", "", ""

    if _router is None:
        history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": "⚠️ Model is still loading. Please wait a moment."}]
        return history, history, "", "", ""

    result = _router.ask(question, stream=False)

    # Build source details
    sources_md = ""
    if result.route == Route.RAG and result.sources:
        lines = ["**Retrieved chunks:**"]
        for s in result.sources[:4]:
            lines.append(
                f"- `{os.path.basename(s.get('source','?'))}` "
                f"— score: **{s.get('score', 0):.3f}**"
            )
        sources_md = "\n".join(lines)
    elif result.route == Route.WEB and result.web_snippets:
        sources_md = f"**Web snippets used:** {len(result.web_snippets)}"
    elif result.route == Route.MATH:
        sources_md = "_Solved directly by Mistral._"
    else:
        sources_md = "_Mistral general knowledge (no doc/web match)._"

    badge = _route_badge(result.route, result.latency)
    history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": result.answer}]
    return history, history, badge, sources_md, ""


def clear_chat():
    return [], [], "<em style='color:#9ca3af'>—</em>", "", ""


# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
footer { display: none !important; }
#send-btn { min-width: 80px; }
.upload-box { border: 2px dashed #3b82f6 !important; border-radius: 12px !important; }
"""

# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

with gr.Blocks(
    title="Smart RAG — Academic QA",
    theme=gr.themes.Soft(primary_hue="blue"),
    css=CSS,
) as demo:

    gr.Markdown(
        "# 🎓 Smart RAG — Academic QA\n"
        "**COMP/EECE 7/8740 · Neural Networks · University of Memphis**\n\n"
        "Upload your documents, then ask questions. "
        "The system answers from your docs, live web search, or Mistral's own knowledge."
    )

    with gr.Tabs():

        # ══════════════════════════════════════════════════════════════════════
        # TAB 1 — Upload Documents
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("📂 Upload Documents"):
            gr.Markdown(
                "### Step 1 — Upload your documents\n"
                "Supported formats: **PDF**, **TXT**, **MD**. "
                "You can upload multiple files at once."
            )

            with gr.Row():
                with gr.Column(scale=2):
                    upload_box = gr.File(
                        label="Drop files here or click to browse",
                        file_types=[".pdf", ".txt", ".md"],
                        file_count="multiple",
                        elem_classes=["upload-box"],
                    )
                    with gr.Row():
                        upload_btn  = gr.Button("⚡ Index Documents", variant="primary")
                        clear_docs_btn = gr.Button("🗑 Clear All Documents", variant="secondary")

                with gr.Column(scale=1):
                    gr.Markdown("### Indexed documents")
                    doc_list = gr.Markdown(value=_list_uploaded())
                    gr.Markdown("### Status")
                    upload_status = gr.Markdown(value="_Upload files and click Index._")

            upload_btn.click(
                fn=handle_upload,
                inputs=[upload_box],
                outputs=[upload_status, doc_list],
            )
            clear_docs_btn.click(
                fn=clear_documents,
                outputs=[upload_status, doc_list],
            )

        # ══════════════════════════════════════════════════════════════════════
        # TAB 2 — Ask Questions
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("💬 Ask a Question"):
            with gr.Row(equal_height=True):

                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        height=480,
                        show_label=False,
                        placeholder="<center><b>Ask a question about your documents…</b></center>",
                    )
                    with gr.Row():
                        question_box = gr.Textbox(
                            placeholder="Type your question here… (e.g. What is the bias-variance tradeoff?)",
                            show_label=False,
                            lines=1,
                            scale=8,
                        )
                        send_btn = gr.Button("Send ➤", variant="primary", scale=1, elem_id="send-btn")
                    clear_chat_btn = gr.Button("🗑 Clear chat", size="sm", variant="secondary")

                with gr.Column(scale=1):
                    gr.Markdown("### Answer source")
                    route_html   = gr.HTML(value="<em style='color:#9ca3af'>—</em>")
                    gr.Markdown("### Sources used")
                    sources_box  = gr.Markdown(value="<em style='color:#9ca3af'>—</em>")

            chat_state = gr.State([])

            send_inputs  = [question_box, chat_state]
            send_outputs = [chatbot, chat_state, route_html, sources_box, question_box]

            send_btn.click(fn=chat, inputs=send_inputs, outputs=send_outputs)
            question_box.submit(fn=chat, inputs=send_inputs, outputs=send_outputs)
            clear_chat_btn.click(fn=clear_chat, outputs=[chatbot, chat_state, route_html, sources_box, question_box])

            gr.Examples(
                examples=[
                    ["What is the bias-variance tradeoff?"],
                    ["How does a decision tree make predictions?"],
                    ["What is regularization and why is it used?"],
                    ["Who won the 2024 Nobel Prize in Physics?"],
                    ["What is 144 divided by 12 plus 2 squared?"],
                ],
                inputs=question_box,
                label="Try these examples",
            )

        # ══════════════════════════════════════════════════════════════════════
        # TAB 3 — About
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
## How it works

### Routing logic

| Priority | Condition | Route |
|---|---|---|
| 1 | FAISS cosine similarity ≥ 0.35 | 📚 RAG — answer from your documents |
| 2 | Query matches math / calculation patterns | 🧮 Mistral direct |
| 3 | DuckDuckGo returns ≥ 200 chars | 🌐 Web-grounded answer |
| 4 | Nothing else matched | 🤖 Mistral general knowledge |

### Models & components

| Component | Detail |
|---|---|
| LLM | Mistral-7B-Instruct-v0.2 (4-bit, ~5-6 GB VRAM) |
| Embeddings | all-MiniLM-L6-v2 (384-dim cosine similarity) |
| Vector store | FAISS IndexFlatIP |
| Web search | DuckDuckGo (free, no API key) |

### Upload & indexing pipeline

1. You upload PDF / TXT / MD files
2. Text is extracted and split into 500-char overlapping chunks
3. Each chunk is embedded and stored in a FAISS index
4. Your questions are embedded and matched against the index in real time
""")

# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL + LAUNCH
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Smart RAG — Loading model (first run may take ~30s)")
    print("=" * 60)

    _router = SmartRouter()

    # Auto-select an available port (7860–7865)
    for port in range(7860, 7866):
        try:
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("0.0.0.0", port))
            # Port is free — use it
            print(f"\nModel ready. Launching UI at http://localhost:{port}\n")
            demo.launch(
                server_name="0.0.0.0",
                server_port=port,
                show_error=True,
                inbrowser=True,
            )
            break
        except OSError:
            print(f"  Port {port} busy, trying {port + 1}…")
    else:
        print("\n  Ports 7860-7865 all in use.")
        print("  Run:  netstat -ano | findstr :7860")
        print("  Then: taskkill /PID <number> /F  and retry.")
