import re
import math
from app.vectorstore.faiss_manager import VectorStoreManager
from app.graphstore.neo4j_manager import Neo4jManager

# Words that are never useful as graph search terms
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "on", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "from", "up", "down", "out", "off", "over", "under",
    "again", "further", "then", "once", "and", "but", "or", "nor", "so",
    "yet", "both", "either", "neither", "not", "only", "own", "same",
    "than", "too", "very", "just", "what", "which", "who", "whom", "how",
    "when", "where", "why", "all", "any", "each", "few", "more", "most",
    "other", "some", "such", "no", "its", "their", "your", "my", "our",
    "his", "her", "tell", "me", "give", "list", "show", "find", "get",
    "explain", "describe", "summarize", "summary", "information", "details",
})

# Weights for combining vector and graph scores
_VECTOR_WEIGHT = 0.6
_GRAPH_WEIGHT  = 0.4


def _extract_query_terms(query: str) -> list[str]:
    """
    Pull candidate search terms from the query without an LLM call.

    Strategy:
    - Capitalised phrases (likely proper nouns / named entities) are preferred
    - Individual words that are not stopwords act as fallback terms
    - Returns at most 8 terms, longest first so the most specific match first
    """
    # 1. Grab capitalised multi-word phrases  e.g. "Machine Learning", "Google Cloud"
    cap_phrases = re.findall(r'\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)+', query)

    # 2. Grab individual capitalised words  e.g. "Python", "AWS"
    cap_words = re.findall(r'\b[A-Z][a-zA-Z]{1,}\b', query)

    # 3. All content words as a broad fallback
    all_words = [
        w for w in re.findall(r'\b[a-zA-Z]{3,}\b', query)
        if w.lower() not in _STOPWORDS
    ]

    # Combine, deduplicate (case-insensitive), longest first
    seen: set[str] = set()
    terms: list[str] = []
    for t in cap_phrases + cap_words + all_words:
        key = t.lower().strip()
        if key not in seen:
            seen.add(key)
            terms.append(t.strip())

    # Sort longest first — more specific terms produce tighter graph matches
    terms.sort(key=len, reverse=True)
    return terms[:8]


def _l2_to_confidence(l2_distance: float) -> float:
    """
    Convert a FAISS L2 distance to a 0-1 confidence value.

    For all-MiniLM-L6-v2, L2 distances typically range:
      ~0.0  = identical
      ~1.0  = very similar (good match)
      ~2.0  = somewhat related
      ~4.0+ = unrelated

    We use linear mapping: confidence = 1 - (d / max_d), clamped to [0, 1].
    max_d=2.0 so that a distance of 1.0 → 50%, 1.4 → 30% becomes 1.0→50%... 
    Actually we use max_d=3.5 so:
      d=0.0 → 100%, d=1.0 → 71%, d=1.4 → 60%, d=2.0 → 43%, d=3.5 → 0%
    """
    max_d = 3.5
    return float(min(1.0, max(0.0, 1.0 - (l2_distance / max_d))))


class HybridRetriever:
    def __init__(self):
        self.vm = VectorStoreManager()
        self.gm = Neo4jManager()

    # ── Graph search ──────────────────────────────────────────────────────────

    def _query_aware_graph_search(self, query: str) -> tuple[str, float]:
        """
        Search Neo4j for subgraphs relevant to the query.
        Returns (context_string, graph_score 0-1).

        graph_score = fraction of query terms that matched at least one entity.
        0.0 = no terms matched (fallback used), 1.0 = all terms matched.
        """
        terms = _extract_query_terms(query)
        terms_matched: set[str] = set()

        triples: list[dict] = []
        matched_entities: set[str] = set()

        if terms:
            where_clauses = " OR ".join(
                [f"toLower(n.name) CONTAINS toLower($t{i}) "
                 f"OR toLower(m.name) CONTAINS toLower($t{i})"
                 for i in range(len(terms))]
            )
            params = {f"t{i}": terms[i] for i in range(len(terms))}

            try:
                triples = self.gm.query_graph(
                    f"""
                    MATCH (n:Entity)-[r]->(m:Entity)
                    WHERE {where_clauses}
                    RETURN n.name AS src, type(r) AS rel, m.name AS tgt
                    LIMIT 60
                    """,
                    **params
                )
                for row in triples:
                    matched_entities.add(row["src"])
                    matched_entities.add(row["tgt"])

                # Work out which terms actually matched something
                for term in terms:
                    tl = term.lower()
                    if any(tl in e.lower() for e in matched_entities):
                        terms_matched.add(term)

            except Exception as e:
                return f"Graph query error: {e}", 0.0

        # Pass 2 — neighbourhood expansion
        if matched_entities:
            entity_list = list(matched_entities)[:20]
            where_exp = " OR ".join(
                [f"n.name = $e{i}" for i in range(len(entity_list))]
            )
            exp_params = {f"e{i}": entity_list[i] for i in range(len(entity_list))}
            try:
                expansion = self.gm.query_graph(
                    f"""
                    MATCH (n:Entity)-[r]->(m:Entity)
                    WHERE {where_exp}
                    RETURN n.name AS src, type(r) AS rel, m.name AS tgt
                    LIMIT 40
                    """,
                    **exp_params
                )
                seen = {(t["src"], t["rel"], t["tgt"]) for t in triples}
                for row in expansion:
                    key = (row["src"], row["rel"], row["tgt"])
                    if key not in seen:
                        triples.append(row)
                        seen.add(key)
            except Exception:
                pass

        # Fallback
        if not triples:
            try:
                triples = self.gm.query_graph(
                    """
                    MATCH (n:Entity)-[r]->(m:Entity)
                    RETURN n.name AS src, type(r) AS rel, m.name AS tgt
                    LIMIT 50
                    """
                )
            except Exception as e:
                return f"Graph query error: {e}", 0.0

        if not triples:
            return "No graph triples found.", 0.0

        lines = [f"({r['src']})-[{r['rel']}]->({r['tgt']})" for r in triples]

        if terms:
            header = f"# Relevant graph triples for: {', '.join(terms)}\n"
        else:
            header = "# Graph triples (generic)\n"

        # Graph score: fraction of terms that matched (0 if no terms extracted)
        # If we got triples back from a targeted search, count it as a full match
        # even if none of the terms appear verbatim in entity names (e.g. "certificates"
        # matched cert-related entities via relationship types / context).
        if terms:
            if terms_matched:
                graph_score = len(terms_matched) / len(terms)
            elif triples and not all(
                row.get("src", "").startswith("Graph query") for row in triples
            ):
                # Triples were found via the targeted WHERE clause — partial credit
                graph_score = 0.5
            else:
                graph_score = 0.0
        else:
            graph_score = 0.0

        return header + "\n".join(lines), graph_score

    # ── Public entry point ────────────────────────────────────────────────────

    def get_hybrid_context(self, query: str) -> tuple[str, dict]:
        """
        Returns (context_string, scores_dict).

        scores_dict keys:
          vector_score  : 0-1, avg confidence of top vector chunks
          graph_score   : 0-1, fraction of query terms matched in graph
          combined_score: 0-1, weighted blend (60% vector, 40% graph)
          top_chunks    : list of (snippet, score) for the source expander
        """
        # 1. Vector search with scores
        store = self.vm.load_vector_store()
        if store:
            results = store.similarity_search_with_score(query, k=6)
            v_docs   = [doc for doc, _  in results]
            v_scores = [_l2_to_confidence(s) for _, s in results]
        else:
            v_docs, v_scores = [], []

        v_context    = "\n\n".join([d.page_content for d in v_docs])
        vector_score = float(sum(v_scores) / len(v_scores)) if v_scores else 0.0

        # Build per-chunk snippet list for the UI source expander
        top_chunks = [
            (doc.page_content[:300].replace("\n", " "), round(score * 100))
            for doc, score in zip(v_docs, v_scores)
        ]

        # 2. Query-aware graph search
        try:
            g_context, graph_score = self._query_aware_graph_search(query)
        except Exception as e:
            g_context, graph_score = f"Graph query error: {e}", 0.0

        # 3. Combined score
        combined_score = _VECTOR_WEIGHT * vector_score + _GRAPH_WEIGHT * graph_score

        context = (
            f"## Document Text\n{v_context or 'No vector results.'}\n\n"
            f"## Graph Knowledge\n{g_context}"
        )

        scores = {
            "vector_score":   round(vector_score   * 100),
            "graph_score":    round(graph_score     * 100),
            "combined_score": round(combined_score  * 100),
            "top_chunks":     top_chunks,
        }

        return context, scores