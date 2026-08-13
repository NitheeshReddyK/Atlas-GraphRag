import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tempfile
import streamlit as st
import streamlit.components.v1 as components
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.ingestion.pdf_loader import PDFProcessor
from app.vectorstore.faiss_manager import VectorStoreManager
from app.graphstore.neo4j_manager import Neo4jManager
from app.graphstore.graph_builder import build_graph_from_documents
from app.graphstore.graph_visualizer import build_graph_html, get_graph_summary
from app.retrieval.hybrid_engine import HybridRetriever
from app.core.config import settings
from groq import Groq
import ollama

st.set_page_config(page_title="Atlas", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.hero-title {
    font-size: 2.6rem; font-weight: 700;
    background: linear-gradient(135deg, #7c3aed, #3b82f6, #06b6d4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: #94a3b8; font-size: 1rem; margin-bottom: 1.5rem; }
.user-msg {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    border-radius: 16px 16px 4px 16px; padding: 0.75rem 1.1rem;
    margin-bottom: 0.6rem; color: #fff;
}
.assistant-msg {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 16px 16px 16px 4px; padding: 0.75rem 1.1rem;
    margin-bottom: 0.6rem; color: #e2e8f0;
}
.doc-card {
    background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 0.6rem 0.8rem; margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">🧠 Atlas</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Hybrid Vector Search × Knowledge Graph × Online & Offline LLM</div>', unsafe_allow_html=True)

# ── Session state defaults ────────────────────────────────────────────────────
if "messages"      not in st.session_state: st.session_state.messages      = []
if "neo4j_ok"      not in st.session_state: st.session_state.neo4j_ok      = False
if "loaded_docs"   not in st.session_state: st.session_state.loaded_docs   = {}  # doc_id → display_name
if "ingested_ids"  not in st.session_state: st.session_state.ingested_ids  = set()
if "last_query_terms" not in st.session_state: st.session_state.last_query_terms = []


# ── Confidence badge helper ───────────────────────────────────────────────────

def _confidence_badge(score: int) -> str:
    """Return an HTML badge coloured by score level."""
    if score >= 70:
        colour, label = "#22c55e", "High"
    elif score >= 40:
        colour, label = "#f59e0b", "Medium"
    else:
        colour, label = "#ef4444", "Low"
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:12px;'
        f'background:{colour}22;border:1px solid {colour};color:{colour};'
        f'font-size:0.75rem;font-weight:600;margin-left:8px;">'
        f'● {label} confidence · {score}%</span>'
    )

def generate_answer(context: str, query: str, mode: str) -> str:
    prompt = f"""You are a precise assistant. Answer the question using ONLY the context below.
Be complete — if the question asks to list items, include ALL items found in the context. Do not truncate or summarize the list.

Context:
{context}

Question: {query}

Answer:"""
    if mode == "online":
        client = Groq(api_key=settings.GROQ_API_KEY)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        return response.choices[0].message.content
    else:
        response = ollama.chat(
            model="phi4-mini",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 1024, "temperature": 0.0},
        )
        return response.message.content or ""


def _doc_id(filename: str) -> str:
    """Stable identifier derived from the filename."""
    return filename.strip().lower().replace(" ", "_")


def _sync_loaded_docs():
    """Keep session_state.loaded_docs in sync with the FAISS manifest."""
    try:
        vm = VectorStoreManager()
        manifest_docs = {d["doc_id"]: d["chunk_count"] for d in vm.list_documents()}
        # Remove any that were deleted outside this session
        for did in list(st.session_state.loaded_docs.keys()):
            if did not in manifest_docs:
                del st.session_state.loaded_docs[did]
    except Exception:
        pass  # Don't crash the whole app if embeddings fail to load


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("⚙️ Settings")
    llm_mode = st.radio("LLM Mode", ["online", "offline"], index=0)

    # ── Document Upload ───────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📄 Add Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type="pdf",
        accept_multiple_files=True,
        key="uploader"
    )

    if st.button("🚀 Ingest Selected PDFs", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            vm  = VectorStoreManager()
            neo = Neo4jManager()

            for uploaded_file in uploaded_files:
                doc_id   = _doc_id(uploaded_file.name)
                doc_name = uploaded_file.name

                if doc_id in st.session_state.ingested_ids:
                    st.info(f"⏭️ {doc_name} already ingested — skipping.")
                    continue

                st.markdown(f"**Processing: {doc_name}**")

                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                try:
                    # Step 1 — extract
                    with st.spinner(f"📄 Extracting text from {doc_name}..."):
                        docs = PDFProcessor.extract_text_from_pdf(tmp_path)
                        if not docs:
                            st.error(f"❌ {doc_name}: no text found (scanned/image PDF?).")
                            continue

                    # Step 2 — vector store (additive)
                    with st.spinner(f"🔢 Embedding {doc_name}..."):
                        chunks = RecursiveCharacterTextSplitter(
                            chunk_size=2000, chunk_overlap=400
                        ).split_documents(docs)
                        # Tag every chunk with the doc_id for future removal
                        for c in chunks:
                            c.metadata["doc_id"] = doc_id
                        n_chunks = vm.add_document(doc_id, chunks)

                    # Step 3 — graph (additive — no clear_graph!)
                    settings.LLM_MODE = llm_mode
                    progress_bar = st.progress(0, text=f"🔗 Building graph for {doc_name}...")
                    graph_data = build_graph_from_documents(docs, progress_bar)

                    with st.spinner(f"💾 Saving graph for {doc_name}..."):
                        neo.save_graph_data(
                            graph_data["entities"],
                            graph_data["relationships"],
                            doc_id=doc_id,
                        )

                    progress_bar.progress(100, text=f"✅ {doc_name} done!")
                    st.session_state.loaded_docs[doc_id]  = doc_name
                    st.session_state.ingested_ids.add(doc_id)
                    st.success(
                        f"✅ {doc_name} — {n_chunks} chunks · "
                        f"{len(graph_data['entities'])} entities · "
                        f"{len(graph_data['relationships'])} relationships"
                    )

                except Exception as e:
                    st.error(f"❌ {doc_name} failed: {e}")

                finally:
                    os.unlink(tmp_path)

            neo.close()

    # ── Loaded Documents panel ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📚 Loaded Documents")

    _sync_loaded_docs()

    if not st.session_state.loaded_docs:
        st.caption("No documents loaded yet.")
    else:
        vm_list = VectorStoreManager()
        manifest_map = {d["doc_id"]: d["chunk_count"] for d in vm_list.list_documents()}

        for doc_id, doc_name in list(st.session_state.loaded_docs.items()):
            chunk_count = manifest_map.get(doc_id, "?")
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f'<div class="doc-card">📄 <b>{doc_name}</b><br>'
                    f'<span style="color:#64748b;font-size:0.8rem">{chunk_count} chunks</span></div>',
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc_id}", help=f"Remove {doc_name}"):
                    with st.spinner(f"Removing {doc_name}..."):
                        try:
                            VectorStoreManager().remove_document(doc_id)
                            neo_rm = Neo4jManager()
                            neo_rm.remove_document(doc_id)
                            neo_rm.close()
                            del st.session_state.loaded_docs[doc_id]
                            st.session_state.ingested_ids.discard(doc_id)
                            st.success(f"Removed {doc_name}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Remove failed: {e}")

    # ── Stats + Neo4j status ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🗄️ Knowledge Base Stats")

    if st.button("Refresh Stats", use_container_width=True):
        try:
            neo_stat = Neo4jManager()
            ok = neo_stat.verify_connection()
            st.session_state.neo4j_ok = ok
            if ok:
                stats = neo_stat.get_graph_stats()
                st.session_state.graph_stats = stats
            neo_stat.close()
        except Exception as e:
            st.error(f"Error: {e}")

    n_docs = len(st.session_state.loaded_docs)
    v_color = "#22c55e" if n_docs > 0 else "#ef4444"
    g_color = "#22c55e" if st.session_state.neo4j_ok else "#ef4444"

    graph_stats = st.session_state.get("graph_stats", {})
    entity_txt  = f"{graph_stats.get('entities', '?')} entities" if graph_stats else "—"
    rel_txt     = f"{graph_stats.get('relationships', '?')} relationships" if graph_stats else "—"

    st.markdown(
        f"<p>Documents: <span style='color:{v_color}'>● {n_docs} loaded</span></p>"
        f"<p>Neo4j: <span style='color:{g_color}'>"
        f"{'● ' + entity_txt + ' · ' + rel_txt if st.session_state.neo4j_ok else '● Not connected'}"
        f"</span></p>",
        unsafe_allow_html=True,
    )

    if st.button("Test Neo4j Connection", use_container_width=True):
        try:
            ok = Neo4jManager().verify_connection()
            st.session_state.neo4j_ok = ok
            st.success("Connected ✅") if ok else st.error("Failed ❌")
        except Exception as e:
            st.error(f"Error: {e}")

    # ── Danger zone ───────────────────────────────────────────────────────────
    with st.expander("⚠️ Danger Zone"):
        if st.button("🗑️ Clear ALL Documents", use_container_width=True, type="primary"):
            try:
                neo_all = Neo4jManager()
                neo_all.clear_graph()
                neo_all.close()
                # Wipe FAISS index + manifest
                for fname in ("index.faiss", "index.pkl", "manifest.json"):
                    fpath = os.path.join(settings.VECTOR_DB_PATH, fname)
                    if os.path.exists(fpath):
                        os.remove(fpath)
                st.session_state.loaded_docs  = {}
                st.session_state.ingested_ids = set()
                st.success("All documents cleared.")
                st.rerun()
            except Exception as e:
                st.error(f"Clear failed: {e}")


# ── Main tabs ─────────────────────────────────────────────────────────────────

tab_chat, tab_graph = st.tabs(["💬 Chat", "🕸️ Knowledge Graph"])

# ── Chat tab ──────────────────────────────────────────────────────────────────
with tab_chat:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            scores = msg.get("scores", {})
            st.markdown(
                f'<div class="assistant-msg">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            if scores or msg.get("context"):
                with st.expander("🔍 View Source Context & Scores"):
                    # Score breakdown
                    if scores:
                        sc1, sc2, sc3 = st.columns(3)
                        sc1.metric(
                            "Combined",
                            f"{scores.get('combined_score', 0)}%",
                            help="60% vector + 40% graph",
                        )
                        sc2.metric(
                            "Vector",
                            f"{scores.get('vector_score', 0)}%",
                            help="Avg cosine similarity of top chunks",
                        )
                        sc3.metric(
                            "Graph",
                            f"{scores.get('graph_score', 0)}%",
                            help="Fraction of query terms matched in knowledge graph",
                        )
                        # Per-chunk scores
                        top_chunks = scores.get("top_chunks", [])
                        if top_chunks:
                            st.markdown("**Top retrieved chunks:**")
                            for snippet, chunk_score in top_chunks:
                                bar_colour = (
                                    "#22c55e" if chunk_score >= 70
                                    else "#f59e0b" if chunk_score >= 40
                                    else "#ef4444"
                                )
                                st.markdown(
                                    f'<div style="margin-bottom:6px;padding:8px;'
                                    f'background:#1e293b;border-left:3px solid {bar_colour};'
                                    f'border-radius:4px;font-size:0.8rem;color:#cbd5e1;">'
                                    f'<span style="color:{bar_colour};font-weight:600;">'
                                    f'{chunk_score}%</span> — {snippet}…</div>',
                                    unsafe_allow_html=True,
                                )
                        st.markdown("---")
                    # Raw context
                    if msg.get("context"):
                        st.code(msg["context"], language="markdown")

    no_docs = len(st.session_state.loaded_docs) == 0
    placeholder = "Upload and ingest a PDF first…" if no_docs else "Ask about your documents…"

    if prompt := st.chat_input(placeholder, disabled=no_docs):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("🔍 Retrieving & reasoning…"):
            context, scores = HybridRetriever().get_hybrid_context(prompt)
            answer = generate_answer(context, prompt, llm_mode)

        # Save matched terms for graph tab highlighting
        import re as _re
        header_match = _re.search(r"# Relevant graph triples for: (.+)", context)
        st.session_state.last_query_terms = (
            [t.strip() for t in header_match.group(1).split(",")]
            if header_match else []
        )

        st.session_state.messages.append({
            "role": "assistant", "content": answer,
            "context": context, "scores": scores,
        })
        st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.last_query_terms = []
        st.rerun()

# ── Graph tab ─────────────────────────────────────────────────────────────────
with tab_graph:
    if not st.session_state.neo4j_ok and not st.session_state.loaded_docs:
        st.info("Ingest a document and connect to Neo4j to see the knowledge graph.")
    else:
        # Controls row
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 2, 1])

        with ctrl_col1:
            doc_options = {"All Documents": None} | {
                name: did for did, name in st.session_state.loaded_docs.items()
            }
            selected_doc_name = st.selectbox(
                "Filter by document", options=list(doc_options.keys()), index=0
            )
            selected_doc_id = doc_options[selected_doc_name]

        with ctrl_col2:
            max_nodes = st.slider("Max nodes", min_value=30, max_value=300, value=150, step=10)

        with ctrl_col3:
            highlight_last = st.checkbox(
                "Highlight last query",
                value=True,
                help="Highlights entities matched in the last chat query",
            )

        # Stats bar
        try:
            summary = get_graph_summary(doc_filter=selected_doc_id)
            s_col1, s_col2, s_col3 = st.columns(3)
            s_col1.metric("Entities", summary["total_entities"])
            s_col2.metric("Relationships", summary["total_relationships"])
            type_str = " · ".join(
                f"{t}: {c}" for t, c in sorted(
                    summary["by_type"].items(), key=lambda x: -x[1]
                )[:5]
            )
            s_col3.markdown(
                f'<p style="font-size:0.78rem;color:#64748b;margin-top:1rem">{type_str}</p>',
                unsafe_allow_html=True,
            )
        except Exception:
            pass  # stats are best-effort

        # Render graph
        highlight_terms = (
            st.session_state.get("last_query_terms", []) if highlight_last else []
        )

        with st.spinner("🕸️ Rendering graph…"):
            try:
                html = build_graph_html(
                    doc_filter=selected_doc_id,
                    highlight_entities=highlight_terms,
                    max_nodes=max_nodes,
                    max_edges=max_nodes * 2,
                    height="580px",
                )
                components.html(html, height=600, scrolling=False)
            except Exception as e:
                st.error(f"Graph render error: {e}")

        # Legend caption
        st.caption(
            "🖱️ Drag nodes · Scroll to zoom · Hover for details · "
            "🟡 Gold border = matched in last query"
        )