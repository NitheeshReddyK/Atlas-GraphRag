# Atlas — Hybrid GraphRAG System

A local-first, hybrid Retrieval-Augmented Generation (RAG) system that combines **vector search** (FAISS) with a **knowledge graph** (Neo4j) to answer questions over your documents with high accuracy and explainability.

---

## Features

- PDF Ingestion — Upload and parse PDFs with table-aware extraction
- Vector Search — Semantic similarity via FAISS + `all-MiniLM-L6-v2` embeddings
- Knowledge Graph — Auto-extract entities & relationships, stored in Neo4j
- Hybrid Retrieval — 60% vector + 40% graph scoring for grounded answers
- Online Mode — Powered by Groq (`llama-3.3-70b-versatile`)
- Offline Mode — Fully local via Ollama (`phi4-mini`)
- Graph Visualizer — Interactive knowledge graph explorer (pyvis)
- Per-document management — Add or remove documents without rebuilding

---

## Architecture

```
PDF Upload
    │
    ▼
PDFProcessor (pdfplumber)
    │
    ├──► FAISS Vector Store (LangChain + HuggingFace)
    │
    └──► Graph Builder (LLM entity/relation extraction)
              │
              ▼
          Neo4j Knowledge Graph
              │
              ▼
        HybridRetriever
        (Vector + Graph context)
              │
              ▼
        LLM Answer Generation
        (Groq online / Ollama offline)
```

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/NitheeshReddyK/Atlas-GraphRag.git
cd Atlas-GraphRag
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/Mac
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
GROQ_API_KEY=your_groq_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
OLLAMA_BASE_URL=http://localhost:11434
```

### 5. Start Neo4j

```bash
docker-compose up -d
```

### 6. Run the app

```bash
python main.py
```

Opens at `http://localhost:8501`

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Vector Store | FAISS + LangChain |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) |
| Knowledge Graph | Neo4j |
| Graph Visualization | pyvis |
| PDF Parsing | pdfplumber |
| Online LLM | Groq (`llama-3.3-70b-versatile`) |
| Offline LLM | Ollama (`phi4-mini`) |

---

## Project Structure

```
Atlas-GraphRag/
├── app/
│   ├── core/           # Config & settings
│   ├── ingestion/      # PDF loader
│   ├── vectorstore/    # FAISS manager
│   ├── graphstore/     # Neo4j manager, graph builder, visualizer
│   └── retrieval/      # Hybrid retrieval engine
├── ui/
│   └── streamlit_app.py
├── data/
│   └── vector_db/      # FAISS index (auto-generated)
├── docker-compose.yml  # Neo4j container
├── main.py             # Entry point
└── requirements.txt
```

---

## Getting API Keys

- Groq (free): [console.groq.com](https://console.groq.com)
- Ollama (local, free): [ollama.com](https://ollama.com) — run `ollama pull phi4-mini`

---

## License

MIT
