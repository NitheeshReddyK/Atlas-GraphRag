"""
graph_visualizer.py
Builds a pyvis Network HTML string from Neo4j data.
Returns raw HTML — rendered in Streamlit via st.components.v1.html().
"""

import tempfile
import os
from pyvis.network import Network
from app.graphstore.neo4j_manager import Neo4jManager

# ── Entity type → colour ──────────────────────────────────────────────────────
_TYPE_COLOURS = {
    "PERSON":    "#60a5fa",   # blue
    "ORG":       "#34d399",   # green
    "TECH":      "#f97316",   # orange
    "PRODUCT":   "#a78bfa",   # purple
    "LOCATION":  "#f59e0b",   # amber
    "EVENT":     "#ec4899",   # pink
    "CONCEPT":   "#94a3b8",   # slate
}
_DEFAULT_COLOUR = "#e2e8f0"

# Relation label font size
_EDGE_FONT = {"size": 9, "color": "#94a3b8", "align": "middle"}


def build_graph_html(
    doc_filter: str | None = None,
    highlight_entities: list[str] | None = None,
    max_nodes: int = 150,
    max_edges: int = 300,
    height: str = "600px",
) -> str:
    """
    Pull graph data from Neo4j and return a self-contained HTML string.

    Parameters
    ----------
    doc_filter : str | None
        If set, only include nodes/edges whose sources list contains this doc_id.
    highlight_entities : list[str] | None
        Entity names to visually highlight (gold border + larger size).
    max_nodes : int
        Cap on number of nodes rendered (avoids browser freeze on huge graphs).
    max_edges : int
        Cap on number of edges rendered.
    height : str
        CSS height of the canvas, e.g. "600px".
    """
    nm = Neo4jManager()
    try:
        if doc_filter:
            rows = nm.query_graph(
                """
                MATCH (n:Entity)-[r]->(m:Entity)
                WHERE $doc IN n.sources AND $doc IN m.sources
                RETURN n.name AS src, n.type AS src_type,
                       type(r)  AS rel,
                       m.name AS tgt, m.type AS tgt_type
                LIMIT $lim
                """,
                doc=doc_filter,
                lim=max_edges,
            )
        else:
            rows = nm.query_graph(
                """
                MATCH (n:Entity)-[r]->(m:Entity)
                RETURN n.name AS src, n.type AS src_type,
                       type(r)  AS rel,
                       m.name AS tgt, m.type AS tgt_type
                LIMIT $lim
                """,
                lim=max_edges,
            )
    finally:
        nm.close()

    if not rows:
        return _empty_html(height)

    highlight_set = {h.lower() for h in (highlight_entities or [])}

    # ── Build pyvis network ───────────────────────────────────────────────────
    net = Network(
        height=height,
        width="100%",
        bgcolor="#0f172a",        # dark background
        font_color="#e2e8f0",
        directed=True,
    )
    net.barnes_hut(
        gravity=-8000,
        central_gravity=0.3,
        spring_length=120,
        spring_strength=0.05,
        damping=0.09,
    )

    added_nodes: set[str] = set()

    def _add_node(name: str, etype: str):
        if name in added_nodes or len(added_nodes) >= max_nodes:
            return
        colour = _TYPE_COLOURS.get(etype, _DEFAULT_COLOUR)
        is_highlight = name.lower() in highlight_set
        net.add_node(
            name,
            label=name,
            title=f"<b>{name}</b><br>Type: {etype}",
            color={
                "background": colour,
                "border": "#fbbf24" if is_highlight else colour,
                "highlight": {"background": "#fbbf24", "border": "#f59e0b"},
            },
            size=22 if is_highlight else 14,
            font={"size": 11, "color": "#f8fafc"},
            borderWidth=3 if is_highlight else 1,
        )
        added_nodes.add(name)

    for row in rows:
        _add_node(row["src"], row.get("src_type", "CONCEPT"))
        _add_node(row["tgt"], row.get("tgt_type", "CONCEPT"))
        # Only add edge if both endpoints were added (node cap may have skipped one)
        if row["src"] in added_nodes and row["tgt"] in added_nodes:
            rel_label = row["rel"].replace("_", " ").title()
            net.add_edge(
                row["src"],
                row["tgt"],
                title=rel_label,
                label=rel_label,
                font=_EDGE_FONT,
                color={"color": "#475569", "highlight": "#94a3b8"},
                arrows={"to": {"enabled": True, "scaleFactor": 0.6}},
                width=1,
                smooth={"type": "curvedCW", "roundness": 0.1},
            )

    # ── Inject legend HTML into the page ─────────────────────────────────────
    legend_html = _legend_html()
    net.set_options("""
    var options = {
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "navigationButtons": true,
        "keyboard": true
      },
      "physics": {
        "enabled": true,
        "stabilization": { "iterations": 150 }
      }
    }
    """)

    # Write to a temp file and read back — pyvis only outputs to files
    with tempfile.NamedTemporaryFile(
        suffix=".html", delete=False, mode="w", encoding="utf-8"
    ) as f:
        tmp_path = f.name

    try:
        net.save_graph(tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            html = f.read()
    finally:
        os.unlink(tmp_path)

    # Inject legend just before </body>
    html = html.replace("</body>", legend_html + "\n</body>")
    return html


# ── Helpers ───────────────────────────────────────────────────────────────────

def _legend_html() -> str:
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin:0 8px 4px 0;">'
        f'<span style="width:12px;height:12px;border-radius:50%;background:{colour};'
        f'display:inline-block;margin-right:5px;"></span>'
        f'<span style="font-size:11px;color:#94a3b8;">{etype.title()}</span></span>'
        for etype, colour in _TYPE_COLOURS.items()
    )
    return (
        f'<div style="position:fixed;bottom:12px;left:12px;z-index:999;'
        f'background:rgba(15,23,42,0.85);padding:8px 12px;border-radius:8px;'
        f'border:1px solid #334155;backdrop-filter:blur(4px);">'
        f'{items}</div>'
    )


def _empty_html(height: str) -> str:
    return (
        f'<div style="height:{height};background:#0f172a;display:flex;'
        f'align-items:center;justify-content:center;border-radius:12px;'
        f'border:1px solid #334155;">'
        f'<p style="color:#475569;font-family:Inter,sans-serif;">'
        f'No graph data found. Ingest a document first.</p></div>'
    )


def get_graph_summary(doc_filter: str | None = None) -> dict:
    """Return counts and top entity types for the stats bar."""
    nm = Neo4jManager()
    try:
        if doc_filter:
            entity_rows = nm.query_graph(
                "MATCH (n:Entity) WHERE $doc IN n.sources "
                "RETURN n.type AS type, count(n) AS cnt",
                doc=doc_filter,
            )
            rel_row = nm.query_graph(
                "MATCH (n:Entity)-[r]->(m:Entity) "
                "WHERE $doc IN n.sources AND $doc IN m.sources "
                "RETURN count(r) AS cnt",
                doc=doc_filter,
            )
        else:
            entity_rows = nm.query_graph(
                "MATCH (n:Entity) RETURN n.type AS type, count(n) AS cnt"
            )
            rel_row = nm.query_graph(
                "MATCH ()-[r]->() RETURN count(r) AS cnt"
            )
    finally:
        nm.close()

    type_counts = {r["type"]: r["cnt"] for r in entity_rows}
    total_entities = sum(type_counts.values())
    total_rels = rel_row[0]["cnt"] if rel_row else 0
    return {
        "total_entities": total_entities,
        "total_relationships": total_rels,
        "by_type": type_counts,
    }
