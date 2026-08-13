import os
import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from app.core.config import settings

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Manifest file — tracks which doc_id owns which chunks
_MANIFEST_PATH = os.path.join(settings.VECTOR_DB_PATH, "manifest.json")

# Module-level singleton — embeddings are expensive to load; only do it once
_embeddings_instance: HuggingFaceEmbeddings | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings_instance


def _load_manifest() -> dict:
    """Return {doc_id: [chunk dicts]} or empty dict."""
    if os.path.exists(_MANIFEST_PATH):
        with open(_MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    # No manifest — if a stale index exists from before multi-doc support, wipe it
    # so the UI doesn't return results from an untracked index.
    _wipe_index()
    return {}


def _wipe_index():
    """Remove index files without touching the manifest."""
    for fname in ("index.faiss", "index.pkl"):
        fpath = os.path.join(settings.VECTOR_DB_PATH, fname)
        if os.path.exists(fpath):
            os.remove(fpath)


def _save_manifest(manifest: dict):
    os.makedirs(settings.VECTOR_DB_PATH, exist_ok=True)
    with open(_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


class VectorStoreManager:
    def __init__(self):
        self.embeddings = _get_embeddings()

    # ── Add a document ────────────────────────────────────────────────────────

    def add_document(self, doc_id: str, chunks: list) -> int:
        """
        Embed `chunks` and merge them into the existing FAISS index.
        Stores chunk content + metadata in the manifest keyed by doc_id.
        Returns the number of chunks added.
        """
        os.makedirs(settings.VECTOR_DB_PATH, exist_ok=True)
        manifest = _load_manifest()

        # Build new store from this doc's chunks
        new_store = FAISS.from_documents(chunks, self.embeddings)

        # Merge into existing index (or just save if first doc)
        existing = self.load_vector_store()
        if existing:
            existing.merge_from(new_store)
            existing.save_local(settings.VECTOR_DB_PATH)
        else:
            new_store.save_local(settings.VECTOR_DB_PATH)

        # Persist chunk content in manifest for rebuild-on-remove
        manifest[doc_id] = [
            {"page_content": c.page_content, "metadata": c.metadata}
            for c in chunks
        ]
        _save_manifest(manifest)
        return len(chunks)

    # ── Remove a document ─────────────────────────────────────────────────────

    def remove_document(self, doc_id: str) -> bool:
        """
        Remove a document from the vector store.
        Rebuilds the FAISS index from remaining docs in the manifest.
        Returns True if the doc was found and removed.
        """
        from langchain_core.documents import Document

        manifest = _load_manifest()
        if doc_id not in manifest:
            return False

        del manifest[doc_id]
        _save_manifest(manifest)

        if not manifest:
            # No docs left — wipe the index files
            _wipe_index()
            return True

        # Rebuild index from surviving chunks
        all_chunks = []
        for chunks in manifest.values():
            for c in chunks:
                all_chunks.append(
                    Document(page_content=c["page_content"], metadata=c["metadata"])
                )

        rebuilt = FAISS.from_documents(all_chunks, self.embeddings)
        rebuilt.save_local(settings.VECTOR_DB_PATH)
        return True

    # ── List loaded documents ─────────────────────────────────────────────────

    def list_documents(self) -> list[dict]:
        """Return [{doc_id, chunk_count}] for all indexed documents."""
        manifest = _load_manifest()
        return [
            {"doc_id": doc_id, "chunk_count": len(chunks)}
            for doc_id, chunks in manifest.items()
        ]

    # ── Load store ────────────────────────────────────────────────────────────

    def load_vector_store(self):
        index_path = os.path.join(settings.VECTOR_DB_PATH, "index.faiss")
        if os.path.exists(index_path):
            return FAISS.load_local(
                settings.VECTOR_DB_PATH,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        return None

    # ── Legacy helper (kept for compatibility) ────────────────────────────────

    def create_vector_store(self, documents):
        """Single-doc overwrite — used by old code paths. Prefer add_document."""
        vector_store = FAISS.from_documents(documents, self.embeddings)
        os.makedirs(settings.VECTOR_DB_PATH, exist_ok=True)
        vector_store.save_local(settings.VECTOR_DB_PATH)
        return vector_store