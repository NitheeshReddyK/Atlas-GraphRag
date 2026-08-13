from neo4j import GraphDatabase
from app.core.config import settings


class Neo4jManager:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD)
        )

    def close(self):
        self.driver.close()

    def query_graph(self, query: str, **kwargs) -> list:
        """
        Execute a Cypher query.
        Pass params as keyword args: query_graph("MATCH (n) WHERE n.name = $name", name="Alice")
        """
        with self.driver.session() as session:
            result = session.run(query, kwargs)
            return result.data()

    def save_graph_data(self, entities: list, relationships: list, doc_id: str = ""):
        """
        Upsert entities and relationships, tagging each with doc_id.
        If an entity already exists (from another doc) we add doc_id to its
        sources list so shared entities are never double-deleted.
        """
        with self.driver.session() as session:
            for ent in entities:
                session.run(
                    """
                    MERGE (n:Entity {name: $name})
                    SET n.type = $type
                    WITH n
                    CALL {
                        WITH n
                        SET n.sources = CASE
                            WHEN n.sources IS NULL THEN [$doc_id]
                            WHEN NOT $doc_id IN n.sources THEN n.sources + [$doc_id]
                            ELSE n.sources
                        END
                    }
                    """,
                    name=ent["name"],
                    type=ent["type"],
                    doc_id=doc_id,
                )

            for rel in relationships:
                session.run(
                    f"""
                    MATCH (a:Entity {{name: $s}}), (b:Entity {{name: $t}})
                    MERGE (a)-[r:{rel['type']}]->(b)
                    SET r.sources = CASE
                        WHEN r.sources IS NULL THEN [$doc_id]
                        WHEN NOT $doc_id IN r.sources THEN r.sources + [$doc_id]
                        ELSE r.sources
                    END
                    """,
                    s=rel["source"],
                    t=rel["target"],
                    doc_id=doc_id,
                )

    def remove_document(self, doc_id: str):
        """
        Remove doc_id from every node/relationship's sources list.
        Delete relationships whose sources list becomes empty.
        Delete entities whose sources list becomes empty AND have no remaining relationships.
        """
        with self.driver.session() as session:
            # 1. Strip doc_id from relationship sources; delete orphaned rels
            session.run(
                """
                MATCH ()-[r]->()
                WHERE $doc_id IN r.sources
                SET r.sources = [s IN r.sources WHERE s <> $doc_id]
                WITH r
                WHERE size(r.sources) = 0
                DELETE r
                """,
                doc_id=doc_id,
            )
            # 2. Strip doc_id from entity sources
            session.run(
                """
                MATCH (n:Entity)
                WHERE $doc_id IN n.sources
                SET n.sources = [s IN n.sources WHERE s <> $doc_id]
                """,
                doc_id=doc_id,
            )
            # 3. Delete entities that are now sourceless AND have no edges
            session.run(
                """
                MATCH (n:Entity)
                WHERE (n.sources IS NULL OR size(n.sources) = 0)
                  AND NOT (n)-[]-()
                DELETE n
                """,
            )

    def clear_graph(self):
        """Wipe everything (used only for full reset)."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def get_graph_stats(self) -> dict:
        """Return entity and relationship counts."""
        with self.driver.session() as session:
            e = session.run("MATCH (n:Entity) RETURN count(n) AS cnt").single()["cnt"]
            r = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()["cnt"]
        return {"entities": e, "relationships": r}

    def verify_connection(self) -> bool:
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False