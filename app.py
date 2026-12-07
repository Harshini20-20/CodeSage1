"""CodeSage - Streamlit application (Phase 1I).

AI-based codebase understanding system using Retrieval-Augmented Generation (RAG).
Provides a web interface to:
1. Upload and index Python source files or ZIP archives.
2. Ask questions about the codebase grounded in retrieved code chunks.
3. Inspect AI explanations alongside the exact code sources and line numbers.
"""

from __future__ import annotations

import html
import io
import os
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from config import settings
from src.chunker import CodeChunker
from src.diagnostics import analyze_files
from src.embedder import Embedder
from src.evaluation import METHODS, aggregate_results, comparison_chart_data, generate_dataset, load_dataset, run_benchmark, save_dataset
from src.llm import LLM, LLMConnectionError, LLMError, LLMResponseError
from src.parser import CodeParser, ParsedFile, ParserError
from src.repository_graph import RepositoryGraph, build_repository_graph
from src.graph_retrieval import build_graph_chunk_lookup
from src.rag_pipeline import (
    NO_CONTEXT_MESSAGE,
    RAGInputError,
    RAGPipeline,
    RAGPipelineError,
    RAGResult,
)
from src.retriever import RetrievalResult, Retriever
from src.utils import ensure_directories, get_logger, safe_filename, setup_logging
from src.vectordb import VectorStore

logger = get_logger("app")

SECTIONS = ["Upload Code", "Ask Code", "Evaluation", "Documentation"]
ALLOWED_TYPES = ["py", "zip"]


# --------------------------------------------------------------------------- #
# Helpers & Business Logic (testable outside Streamlit runtime)
# --------------------------------------------------------------------------- #
def extract_safe_zip(zip_bytes: bytes, target_dir: Path) -> list[Path]:
    """Extract .py files from a ZIP archive safely preventing path traversal."""
    extracted_paths: list[Path] = []
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue

            path_obj = Path(member.filename)
            if path_obj.suffix.lower() != ".py":
                continue

            # Prevent Zip Slip / path traversal attacks
            dest = (target_dir / member.filename).resolve()
            if not str(dest).startswith(str(target_dir)):
                logger.warning("Path traversal attempt detected in ZIP: %s", member.filename)
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)

            extracted_paths.append(dest)

    return extracted_paths


def save_uploaded_files(uploaded_files: list[Any], target_dir: Path) -> list[Path]:
    """Save uploaded files (.py and .zip) as inert data to target_dir.

    Never executes or imports uploaded code.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    stored_paths: list[Path] = []

    for f in uploaded_files:
        name = getattr(f, "name", "uploaded_file")
        content: bytes = f.getvalue() if hasattr(f, "getvalue") else f.read()

        if name.lower().endswith(".zip"):
            zip_extract_dir = target_dir / safe_filename(name).removesuffix(".zip")
            extracted = extract_safe_zip(content, zip_extract_dir)
            stored_paths.extend(extracted)
        elif name.lower().endswith(".py"):
            dest = target_dir / safe_filename(name)
            dest.write_bytes(content)
            stored_paths.append(dest)

    return stored_paths


def index_codebase_files(
    file_paths: list[Path],
    embedder: Embedder,
    vector_store: VectorStore,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    graph_context_callback: Optional[Callable[[RepositoryGraph, dict[str, RetrievalResult]], None]] = None,
) -> tuple[int, int]:
    """Parse, chunk, embed, and store code files in ChromaDB."""
    py_files = [p for p in file_paths if p.is_file() and p.suffix.lower() == ".py"]
    if not py_files:
        raise ValueError("No valid Python (.py) source files found to index.")

    parser = CodeParser()
    chunker = CodeChunker()

    if progress_callback:
        progress_callback("Parsing codebase files...", 0.1)

    all_chunks = []
    parsed_sources: list[ParsedFile] = []
    parsed_files = 0
    for p in py_files:
        try:
            parsed = parser.parse_file(p)
            chunks = chunker.chunk(parsed)
            all_chunks.extend(chunks)
            parsed_sources.append(parsed)
            parsed_files += 1
        except Exception as exc:
            logger.warning("Could not parse file %s: %s", p, exc)

    if not all_chunks:
        raise ValueError("No code chunks could be extracted from the provided files.")

    if progress_callback:
        progress_callback(f"Generating embeddings for {len(all_chunks)} chunks...", 0.4)

    embeddings = embedder.embed_chunks(all_chunks)

    if progress_callback:
        progress_callback("Storing vectors in ChromaDB...", 0.8)

    vector_store.clear()
    vector_store.add_chunks(all_chunks, embeddings)

    if graph_context_callback is not None:
        try:
            common_root = Path(os.path.commonpath([str(Path(item.path).resolve().parent) for item in parsed_sources]))
            graph = build_repository_graph(parsed_sources, root=common_root)
            chunk_lookup = build_graph_chunk_lookup(graph, all_chunks)
            graph_context_callback(graph, chunk_lookup)
        except Exception as exc:
            # Vector retrieval remains available if optional graph preparation fails.
            logger.warning("Could not prepare graph retrieval context: %s", exc)

    if progress_callback:
        progress_callback("Indexing complete!", 1.0)

    return parsed_files, len(all_chunks)


def format_source_label(source: RetrievalResult, index: int) -> str:
    """Format a clean summary label for a retrieved source expander."""
    file_label = source.file_path or "unknown_file.py"
    type_name = f"{source.chunk_type}: {source.name}" if source.name else source.chunk_type or "code"
    lines_label = f"Lines {source.start_line}-{source.end_line}" if source.start_line and source.end_line else ""
    parts = [f"Source {index}: {file_label}", type_name]
    if lines_label:
        parts.append(lines_label)
    return " — ".join(parts)


# --------------------------------------------------------------------------- #
# Diagnostics UI
# --------------------------------------------------------------------------- #
def count_python_files(file_paths: list[Path]) -> int:
    """Count unique Python source files analyzed, excluding ZIP containers and other files."""
    return len({
        path.resolve()
        for path in file_paths
        if path.is_file() and path.suffix.lower() == ".py"
    })


def summarize_diagnostics(
    diagnostics: list[dict[str, Any]], files_checked: int
) -> dict[str, int]:
    """Summarize the diagnostics using their severity and type metadata."""
    errors = 0
    warnings = 0
    for item in diagnostics:
        severity = str(item.get("severity", "")).lower()
        issue_type = str(item.get("type", "")).lower()
        if severity == "warning" or (not severity and "warning" in issue_type):
            warnings += 1
        else:
            # The existing diagnostics are errors; unknown severities are
            # counted as errors so every finding is included in the totals.
            errors += 1
    return {
        "total": len(diagnostics),
        "errors": errors,
        "warnings": warnings,
        "files_checked": max(0, int(files_checked)),
    }


def get_source_line(
    source_path: str | Path | None,
    line_number: Any,
    content_cache: Optional[dict[str, Optional[str]]] = None,
) -> Optional[str]:
    """Read one source line through CodeParser without executing uploaded code."""
    try:
        number = int(line_number)
        if isinstance(line_number, bool) or number < 1 or source_path is None:
            return None
        path = Path(source_path)
        cache_key = str(path.resolve())
        if content_cache is not None and cache_key in content_cache:
            source = content_cache[cache_key]
        else:
            source = CodeParser().parse_file(path).content
            if content_cache is not None:
                content_cache[cache_key] = source
        lines = source.splitlines()
        return lines[number - 1] if number <= len(lines) else None
    except (ParserError, OSError, ValueError, TypeError, UnicodeError, RecursionError):
        if content_cache is not None and source_path is not None:
            try:
                content_cache[str(Path(source_path).resolve())] = None
            except OSError:
                pass
        return None


def render_diagnostics_section(
    diagnostics: list[dict[str, Any]], files_checked: int = 0
) -> None:
    """Render responsive diagnostic cards and the safe-analysis note."""
    summary = summarize_diagnostics(diagnostics, files_checked)
    source_cache: dict[str, Optional[str]] = {}
    cards: list[str] = []
    for item in diagnostics:
        error_type = html.escape(str(item.get("type", "Code Issue")))
        file_name = html.escape(str(item.get("file", "unknown")))
        line = html.escape(str(item.get("line", "—")))
        message = html.escape(str(item.get("message", "")))
        suggestion = html.escape(str(item.get("suggestion", "No suggestion available.")))
        source_line = get_source_line(
            item.get("source_path"), item.get("line"), source_cache
        )
        if source_line is None:
            source_preview = '<div class="cs-source-unavailable">Source line unavailable.</div>'
        else:
            source_preview = (
                '<div class="cs-source-code"><span class="cs-source-label">Source</span><pre>'
                f'<span class="cs-source-line-number">{line}</span><code>{html.escape(source_line)}</code>'
                '</pre></div>'
            )
        cards.append(
            f'<article class="cs-diagnostic-card" role="group" aria-label="{error_type}">'
            '<div class="cs-diagnostic-detail">'
            f'<div class="cs-error-title"><span class="cs-error-icon" aria-hidden="true">✖</span><h3>{error_type}</h3></div>'
            f'<div class="cs-file-line"><span>File:</span> <code>{file_name}</code><span class="cs-separator">|</span> '
            f'<span>Line:</span> <code>{line}</code></div><p class="cs-error-message">{message}</p>{source_preview}</div>'
            '<aside class="cs-fix-panel" aria-label="Suggested fix"><h4><span aria-hidden="true">💡</span> Suggested Fix:</h4>'
            f'<div class="cs-fix-code"><code>{suggestion}</code></div></aside></article>'
        )

    body = "".join(cards) if cards else (
        '<div class="cs-diagnostic-success" role="status"><span aria-hidden="true">✓</span>'
        '<strong>No code issues found.</strong></div>'
    )
    summary_cards = (
        ("Total Issues", summary["total"], "✦", "total"),
        ("Errors", summary["errors"], "✖", "errors"),
        ("Warnings", summary["warnings"], "⚠", "warnings"),
        ("Files Checked", summary["files_checked"], "▤", "files"),
    )
    summary_html = "".join(
        f'<div class="cs-summary-card cs-summary-{css_class}">'
        f'<span class="cs-summary-icon" aria-hidden="true">{icon}</span>'
        f'<div><span class="cs-summary-label">{label}</span>'
        f'<strong class="cs-summary-value">{value}</strong></div></div>'
        for label, value, icon, css_class in summary_cards
    )
    st.html(
        f"""<style>
        .cs-diagnostics {{ color: inherit; margin-top: 1rem; }}
        .cs-diagnostics-heading {{ display:flex; align-items:flex-start; gap:1rem; margin:.15rem 0 1rem; }}
        .cs-scan-icon {{ position:relative; display:block; width:34px; height:34px; flex:0 0 34px; color:#c4a5ff; }}
        .cs-scan-icon::before {{ content:""; position:absolute; left:1px; top:1px; width:19px; height:19px;
          border:3px solid currentColor; border-radius:50%; }}
        .cs-scan-icon::after {{ content:""; position:absolute; left:20px; top:22px; width:12px; height:3px;
          border-radius:2px; background:currentColor; transform:rotate(48deg); transform-origin:left center; }}
        .cs-diagnostics-heading h2 {{ font-size:1.55rem; line-height:1.2; margin:0 0 .2rem; }}
        .cs-diagnostics-heading p {{ color:inherit; opacity:.82; margin:0; font-size:1rem; }}
        .cs-diagnostic-summary {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.65rem; margin:0 0 .85rem; }}
        .cs-summary-card {{ display:flex; align-items:center; gap:.7rem; min-width:0; padding:.58rem .75rem;
          border:1px solid color-mix(in srgb,currentColor 23%,transparent); border-radius:9px;
          background:color-mix(in srgb,currentColor 7%,var(--secondary-background-color,#171722)); }}
        .cs-summary-icon {{ display:grid; place-items:center; width:1.7rem; height:1.7rem; border-radius:50%;
          background:color-mix(in srgb,currentColor 15%,transparent); font-size:1rem; font-weight:750; flex:0 0 auto; }}
        .cs-summary-card div {{ display:flex; flex-direction:column; min-width:0; line-height:1.2; }}
        .cs-summary-label {{ font-size:.76rem; opacity:.8; overflow-wrap:anywhere; }}
        .cs-summary-value {{ font-size:1.15rem; font-weight:700; }}
        .cs-summary-total {{ color:#ba9bff; }} .cs-summary-errors {{ color:#ff6471; }}
        .cs-summary-warnings {{ color:#ffc766; }} .cs-summary-files {{ color:#72b7ff; }}
        .cs-diagnostic-list {{ display:grid; gap:.7rem; }}
        .cs-diagnostic-card {{ display:grid; grid-template-columns:minmax(0,1.5fr) minmax(230px,1fr); gap:1rem; align-items:center;
          min-width:0; padding:.8rem 1rem; border:1px solid #dc3545; border-left:6px solid #ff4054; border-radius:10px;
          color:#f4f0fa; background:color-mix(in srgb,#dc3545 10%,var(--secondary-background-color,#171722)); }}
        .cs-diagnostic-detail {{ min-width:0; }} .cs-error-title {{ display:flex; align-items:center; gap:.65rem; color:#ff5968; }}
        .cs-error-title h3 {{ margin:0; font-size:1.08rem; line-height:1.3; overflow-wrap:anywhere; }}
        .cs-error-icon {{ display:inline-grid; place-items:center; width:1.55rem; height:1.55rem; flex:0 0 auto; border-radius:50%;
          background:#f04452; color:#17131a; font-size:.95rem; font-weight:800; }}
        .cs-file-line {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:.25rem .45rem; margin:.32rem 0; font-size:.91rem; overflow-wrap:anywhere; }}
        .cs-file-line code {{ color:#f7f3ff; overflow-wrap:anywhere; }} .cs-separator {{ opacity:.55; padding:0 .15rem; }}
        .cs-error-message {{ margin:.2rem 0 0; line-height:1.45; overflow-wrap:anywhere; }}
        .cs-source-code {{ min-width:0; margin-top:.52rem; padding:.42rem .6rem; border:1px solid color-mix(in srgb,#8c7aa9 28%,transparent);
          border-radius:7px; background:color-mix(in srgb,#24202d 74%,var(--secondary-background-color,#171722)); }}
        .cs-source-label {{ display:block; margin-bottom:.23rem; color:#c4a5ff; font-size:.76rem; font-weight:650; }}
        .cs-source-code pre {{ display:flex; gap:.65rem; min-width:0; margin:0; padding:.35rem .45rem; border-radius:5px;
          background:color-mix(in srgb,#05050b 72%,var(--secondary-background-color,#171722)); white-space:pre-wrap; overflow-wrap:anywhere; }}
        .cs-source-line-number {{ flex:0 0 auto; color:#9a90aa; user-select:none; }}
        .cs-source-code code {{ color:#f7f5fc; white-space:pre-wrap; overflow-wrap:anywhere; font-size:.84rem; }}
        .cs-source-unavailable {{ margin-top:.5rem; color:#b8aec8; font-size:.82rem; font-style:italic; }}
        .cs-fix-panel {{ min-width:0; padding:.55rem .7rem; border:1px solid color-mix(in srgb,#aa91cf 30%,transparent); border-radius:9px;
          background:color-mix(in srgb,#8b6bb0 12%,var(--secondary-background-color,#171722)); }}
        .cs-fix-panel h4 {{ color:#8beb91; font-size:.93rem; margin:0 0 .4rem; font-weight:650; }}
        .cs-fix-code {{ min-width:0; padding:.5rem .65rem; border-radius:7px; background:color-mix(in srgb,#05050b 72%,var(--secondary-background-color,#171722));
          color:#f7f5fc; overflow-wrap:anywhere; }} .cs-fix-code code {{ white-space:pre-wrap; overflow-wrap:anywhere; font-size:.85rem; }}
        .cs-diagnostic-success {{ display:flex; align-items:center; gap:.65rem; padding:.85rem 1rem; border:1px solid #219653; border-radius:9px;
          color:#72e6a4; background:color-mix(in srgb,#219653 12%,var(--secondary-background-color,#171722)); }}
        .cs-diagnostic-success span {{ display:grid; place-items:center; width:1.45rem; height:1.45rem; border-radius:50%; background:#3ecf8e; color:#092c1c; font-weight:800; }}
        .cs-safety-note {{ display:flex; align-items:center; gap:.6rem; margin-top:.8rem; padding:.7rem .9rem; border:1px solid #3478c7; border-radius:9px;
          color:#80bdff; background:color-mix(in srgb,#3478c7 12%,var(--secondary-background-color,#171722)); font-size:.92rem; }}
        @media(max-width:700px) {{ .cs-diagnostic-summary {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
          .cs-diagnostic-card {{ grid-template-columns:minmax(0,1fr); gap:.7rem; padding:.8rem; }}
          .cs-diagnostics-heading {{ gap:.7rem; }} .cs-diagnostics-heading h2 {{ font-size:1.35rem; }} }}
        </style><section class="cs-diagnostics" aria-labelledby="cs-diagnostics-title">
          <header class="cs-diagnostics-heading"><span class="cs-scan-icon" aria-hidden="true"></span><div>
            <h2 id="cs-diagnostics-title">Code Diagnostics</h2><p>We found some issues in your code. Check the details below:</p></div></header>
          <div class="cs-diagnostic-summary" aria-label="Diagnostic summary">{summary_html}</div>
          <div class="cs-diagnostic-list">{body}</div>
          <div class="cs-safety-note" role="note"><span aria-hidden="true">ℹ</span><span>Note: Uploaded code is analyzed as text and not executed.</span></div>
        </section>""",
    )


# --------------------------------------------------------------------------- #
# Cached Backend Singletons
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_embedder() -> Embedder:
    """Load the SentenceTransformer embedder once across Streamlit reruns."""
    return Embedder()


@st.cache_resource
def get_vector_store() -> VectorStore:
    """Initialize persistent ChromaDB vector store once across Streamlit reruns."""
    return VectorStore()


@st.cache_resource
def get_llm() -> LLM:
    """Initialize local Ollama LLM interface once across Streamlit reruns."""
    return LLM()


def get_pipeline() -> RAGPipeline:
    """Construct RAGPipeline with the cached backend resources."""
    embedder = get_embedder()
    store = get_vector_store()
    llm = get_llm()
    graph = st.session_state.get("repository_graph")
    graph_chunk_lookup = st.session_state.get("graph_chunk_lookup")
    retriever_kwargs: dict[str, Any] = {}
    if graph is not None and graph_chunk_lookup:
        retriever_kwargs["repository_graph"] = graph
        retriever_kwargs["graph_chunk_lookup"] = graph_chunk_lookup
    retriever = Retriever(embedder=embedder, vector_store=store, **retriever_kwargs)
    return RAGPipeline(retriever=retriever, llm=llm)


# --------------------------------------------------------------------------- #
# UI Render Sections
# --------------------------------------------------------------------------- #
def render_upload() -> None:
    """Upload and index codebase section."""
    st.subheader("Upload & Index Codebase")
    st.write(
        "Upload one or more Python files (`.py`) or a ZIP archive containing Python source code. "
        "Uploaded files are treated purely as inert data and are never executed."
    )

    uploaded = st.file_uploader(
        "Select Python source files or ZIP archive",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
        help="Upload individual .py files or a .zip archive.",
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        index_clicked = st.button("Index Codebase", type="primary")

    if index_clicked:
        # A new indexing attempt starts a fresh diagnostic run, even if the
        # upload is empty or invalid, so old findings never linger.
        st.session_state["diagnostics"] = []
        st.session_state["diagnostics_ready"] = False
        st.session_state["diagnostics_files_checked"] = 0
        if not uploaded:
            st.warning("Please upload at least one Python file or ZIP archive before indexing.")
            return

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(msg: str, frac: float) -> None:
            status_text.text(msg)
            progress_bar.progress(frac)

        try:
            update_progress("Saving uploaded files...", 0.05)
            upload_dir = settings.uploads_dir
            saved_paths = save_uploaded_files(uploaded, upload_dir)
            st.session_state["diagnostics"] = analyze_files(saved_paths)
            st.session_state["diagnostics_files_checked"] = count_python_files(saved_paths)
            st.session_state["diagnostics_ready"] = st.session_state["diagnostics_files_checked"] > 0

            embedder = get_embedder()
            store = get_vector_store()

            def save_graph_context(graph: RepositoryGraph, chunk_lookup: dict[str, RetrievalResult]) -> None:
                st.session_state["repository_graph"] = graph
                st.session_state["graph_chunk_lookup"] = chunk_lookup

            num_files, num_chunks = index_codebase_files(
                saved_paths,
                embedder,
                store,
                progress_callback=update_progress,
                graph_context_callback=save_graph_context,
            )

            st.session_state["indexed"] = True
            st.session_state["num_files"] = num_files
            st.session_state["num_chunks"] = num_chunks
            st.session_state["uploaded_file_names"] = [f.name for f in uploaded]
            st.session_state["evaluation_file_paths"] = [str(p.resolve()) for p in saved_paths]
            dataset_path = settings.base_dir / "evaluation" / "evaluation_dataset.json"
            save_dataset(dataset_path, generate_dataset(saved_paths))

            status_text.empty()
            progress_bar.empty()
            st.success(f"Indexed {num_files} files into {num_chunks} code chunks successfully!")
            st.info("You can now navigate to **Ask Code** to query your codebase.")
        except Exception as exc:
            status_text.empty()
            progress_bar.empty()
            logger.error("Indexing failed: %s", exc)
            st.error(f"Indexing error: {exc}")

    # Display current index status if available
    if st.session_state.get("indexed"):
        st.markdown("---")
        st.write(
            f"**Current Index:** {st.session_state.get('num_files', 0)} files, "
            f"{st.session_state.get('num_chunks', 0)} chunks ready."
        )

    if st.session_state.get("diagnostics_ready"):
        st.markdown("---")
        render_diagnostics_section(
            st.session_state.get("diagnostics", []),
            files_checked=st.session_state.get("diagnostics_files_checked", 0),
        )


def render_ask() -> None:
    """Ask Code section: natural language query input, answer, and sources display."""
    st.subheader("Ask Codebase")

    if not st.session_state.get("indexed"):
        st.info("No codebase indexed yet. Please upload and index your Python code first in **Upload Code**.")

    question = st.text_input(
        "Ask a question about your codebase",
        placeholder="e.g. How is discount calculated? Or: Where is authentication handled?",
        key="rag_question_input",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        ask_clicked = st.button("Ask CodeSage", type="primary")

    if ask_clicked:
        if not question or not question.strip():
            st.warning("Please enter a question about your codebase.")
            return

        if not st.session_state.get("indexed"):
            st.warning("Please upload and index a codebase before asking questions.")
            return

        with st.spinner("Retrieving relevant code and generating explanation..."):
            try:
                pipeline = get_pipeline()
                result = pipeline.answer(question.strip())
                st.session_state["latest_result"] = result
            except (LLMConnectionError, ConnectionError) as exc:
                logger.error("Ollama connection failed: %s", exc)
                st.error(
                    "Unable to connect to the local Ollama service. "
                    "Please make sure Ollama is running (`http://localhost:11434`) and the configured model is available."
                )
                return
            except LLMResponseError as exc:
                logger.error("Ollama response error: %s", exc)
                st.error(f"Ollama server returned an error: {exc}")
                return
            except RAGInputError as exc:
                st.warning(str(exc))
                return
            except (RAGPipelineError, LLMError) as exc:
                logger.error("Pipeline failure: %s", exc)
                st.error(f"Pipeline error: {exc}")
                return
            except Exception as exc:
                logger.error("Unexpected error in ask: %s", exc)
                st.error(f"An unexpected error occurred: {exc}")
                return

    # Render latest answer & sources from session state if available
    latest_result: Optional[RAGResult] = st.session_state.get("latest_result")
    if latest_result:
        st.markdown("### Answer")
        st.markdown(latest_result.answer)

        st.markdown("### Sources")
        if latest_result.sources:
            for idx, source in enumerate(latest_result.sources, start=1):
                label = format_source_label(source, idx)
                with st.expander(label, expanded=(idx == 1)):
                    meta_col1, meta_col2 = st.columns(2)
                    with meta_col1:
                        st.markdown(f"**File:** `{source.file_path or 'unknown'}`")
                        st.markdown(f"**Type:** `{source.chunk_type or 'code'}`")
                    with meta_col2:
                        name_display = source.qualified_name or source.name or "N/A"
                        st.markdown(f"**Name:** `{name_display}`")
                        if source.distance is not None:
                            st.markdown(f"**Distance:** `{source.distance:.4f}`")
                    st.code(source.content, language="python")
        else:
            st.info("No code sources were retrieved for this query.")


def render_docs() -> None:
    """Documentation and system overview section."""
    st.subheader("Documentation")
    st.markdown(
        "**CodeSage** is an AI-based codebase understanding system using "
        "Retrieval-Augmented Generation (RAG)."
    )
    st.markdown(
        "**Official Workflow:**  \n"
        "1. **Code Upload:** Accepts Python files or ZIP archives safely without executing code.  \n"
        "2. **AST Parsing:** Parses Python source into functions, classes, and methods via Python AST.  \n"
        "3. **Code Chunking:** Creates deterministic, structure-aware code chunks.  \n"
        "4. **Embedding:** Generates vector representations using Sentence Transformers (`all-MiniLM-L6-v2`).  \n"
        "5. **Vector Storage:** Stores vectors and metadata in ChromaDB.  \n"
        "6. **Retrieval:** Performs cosine distance similarity retrieval to find relevant chunks.  \n"
        "7. **RAG Explanation:** Grounds prompts with retrieved context and asks local Ollama to explain.  \n"
        "8. **Result Display:** Displays the answer and precise source citations (file, lines, symbol)."
    )
    st.markdown(
        f"**Active Configuration:**  \n"
        f"- Embedding Model: `{settings.embedding_model}`  \n"
        f"- ChromaDB Path: `{settings.chroma_path}`  \n"
        f"- Local Ollama Host: `{settings.ollama_host}`  \n"
        f"- Ollama Model: `{settings.ollama_model}`"
    )
    st.markdown(
        "**Security Guarantee:** Uploaded code is strictly treated as text data. "
        "No uploaded scripts or generated responses are ever executed (`no eval/exec/subprocess`)."
    )


def render_evaluation() -> None:
    """Review the source-derived dataset and benchmark local retrieval methods."""
    st.subheader("RAG Evaluation & Benchmarking")
    if not st.session_state.get("indexed"):
        st.info("Upload and index Python files or a ZIP archive before running an evaluation.")
        return
    evaluation_dir = settings.base_dir / "evaluation"
    dataset_path = evaluation_dir / "evaluation_dataset.json"
    results_path = evaluation_dir / "results.csv"
    generated = generate_dataset([Path(p) for p in st.session_state.get("evaluation_file_paths", [])])
    if not dataset_path.exists():
        save_dataset(dataset_path, generated)
    records = load_dataset(dataset_path)
    st.caption("Questions are generated from actual parsed symbols. Review and edit the JSON before running; expected chunks and reference answers are source-derived.")
    raw = st.text_area("Review evaluation dataset (JSON)", value=__import__("json").dumps(records, indent=2), height=300, key="evaluation_dataset_editor")
    try:
        edited = __import__("json").loads(raw)
        if not isinstance(edited, list):
            raise ValueError("Dataset must be a JSON array.")
        save_dataset(dataset_path, edited)
        records = load_dataset(dataset_path)
    except (ValueError, TypeError) as exc:
        st.error(f"Dataset JSON is invalid: {exc}")
        return
    method_choices = st.multiselect("Retrieval methods", METHODS, default=list(METHODS), key="evaluation_methods")
    configured_k = st.slider("Retrieval depth (K)", min_value=1, max_value=10, value=5, step=1)
    diversity = st.slider("MMR diversity", min_value=0.0, max_value=1.0, value=0.35, step=0.05)
    if st.button("Run evaluation", type="primary", disabled=not records or not method_choices):
        with st.spinner("Running retrieval and local answer generation for each question..."):
            try:
                parsed = [CodeParser().parse_file(Path(p)) for p in st.session_state.get("evaluation_file_paths", [])]
                chunks = CodeChunker().chunk_many(parsed)
                rows = run_benchmark(records, method_choices, [1, 3, 5, configured_k], chunks, get_embedder(), get_vector_store(), get_llm(), results_path, diversity)
                st.session_state["evaluation_rows"] = rows
                st.success(f"Evaluated {len(records)} question(s) across {len(method_choices)} method(s).")
            except Exception as exc:
                logger.exception("Evaluation failed")
                st.error(f"Evaluation failed: {exc}")
    rows = st.session_state.get("evaluation_rows", [])
    if rows:
        st.markdown("### Results")
        st.dataframe(rows, use_container_width=True)
        summary = aggregate_results(rows)
        st.markdown("### Method comparison")
        st.dataframe(summary, use_container_width=True)
        if summary:
            metric_chart_data, timing_chart_data = comparison_chart_data(summary)
            if metric_chart_data:
                st.bar_chart(metric_chart_data, x="Method", y=["Precision@K", "Recall@K", "MRR"])
            if timing_chart_data:
                st.bar_chart(timing_chart_data, x="Method", y="Average total response time (s)")
            else:
                st.info("Response-time measurements are unavailable for these results.")
            st.write("Response time summary (seconds)")
            st.dataframe([{"Retrieval method": item["retrieval_method"],
                           "Average": item.get("total_response_time_average"),
                           "Median": item.get("total_response_time_median"),
                           "P95": item.get("total_response_time_p95")} for item in summary], use_container_width=True)
        st.caption("Answer correctness and faithfulness require manual review in the dataset. Lexical coverage is a transparent proxy, not proof of correctness or faithfulness. Generation times include local model warm-up when applicable.")
        st.download_button("Download results CSV", data=results_path.read_bytes(), file_name="codesage_evaluation_results.csv", mime="text/csv")


def main() -> None:
    """Application entry point."""
    st.set_page_config(page_title="CodeSage", page_icon="🧠", layout="wide")
    ensure_directories()
    setup_logging()

    st.title("CodeSage")
    st.caption("AI-Based Codebase Understanding System using Retrieval-Augmented Generation (RAG)")

    # Sidebar Navigation & Status
    st.sidebar.title("Navigation")
    section = st.sidebar.radio("Select Section", SECTIONS, index=0)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Index Status")
    if st.session_state.get("indexed"):
        st.sidebar.success(
            f"Indexed: {st.session_state.get('num_files', 0)} files, "
            f"{st.session_state.get('num_chunks', 0)} chunks"
        )
    else:
        st.sidebar.info("No codebase indexed yet")

    if section == "Upload Code":
        render_upload()
    elif section == "Ask Code":
        render_ask()
    elif section == "Evaluation":
        render_evaluation()
    elif section == "Documentation":
        render_docs()


if __name__ == "__main__":
    main()
