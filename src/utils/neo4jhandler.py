from unittest import result
from neo4j import GraphDatabase

class Neo4jHandler:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    def close(self):
        self.driver.close()
    def run_query(self, query, parameters=None):
        """
        Must RETURN n
        """
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            # result = list(result)
            return [self._node_to_dict(record["n"]) for record in result]
    def run_write(self, query, parameters=None):
        with self.driver.session() as session:
            with session.begin_transaction() as tx:
                tx.run(query, parameters or {})
                tx.commit()
    @staticmethod
    def _node_to_dict(node):
        return {
            "elementId": node.element_id,
            "labels": list(node.labels),
            "properties": dict(node.items()),
        }