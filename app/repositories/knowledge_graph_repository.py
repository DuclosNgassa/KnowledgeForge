import re

from neo4j import AsyncDriver

from app.utils.entity_normalizer import normalize_entity_name
from uuid import uuid4, UUID


class KnowledgeGraphRepository:
    ALLOWED_RELATIONSHIP_TYPES = {
        "DEVELOPED",
        "FOUNDED",
        "WORKS_FOR",
        "USES",
        "PART_OF",
        "COLLABORATES_WITH",
        "ACQUIRED",
        "COMPETES_WITH",
    }

    def __init__(self, driver: AsyncDriver):
        self.driver = driver

    async def create_entity(
            self,
            name: str,
            entity_type: str,
            description: str | None = None,
    ) -> dict:
        normalized_name = normalize_entity_name(name)
        canonical_key = f"{entity_type}:{normalized_name}"

        query = """
        MERGE (e:Entity {canonical_key: $canonical_key})

        ON CREATE SET
            e.id = $id,
            e.name = $name,
            e.entity_type = $entity_type,
            e.description = $description,
            e.created_at = datetime()

        RETURN
            e.id AS id,
            e.name AS name,
            e.entity_type AS entity_type,
            e.description AS description,
            e.canonical_key AS canonical_key
        """

        async with self.driver.session(database="neo4j") as session:
            result = await session.run(
                query,
                id=str(uuid4()),
                name=name,
                entity_type=entity_type,
                description=description,
                canonical_key=canonical_key,
            )

            record = await result.single()

            return dict(record)

    async def create_relationship(
            self,
            source_id: str,
            target_id: str,
            relationship_type: str,
            claim_id: str,
            document_id: str,
            evidence: str,
            confidence: float,
    ) -> dict | None:

        if relationship_type not in self.ALLOWED_RELATIONSHIP_TYPES:
            raise ValueError(
                f"Unsupported relationship type: {relationship_type}"
            )

        query = f"""
        MATCH (source:Entity {{id: $source_id}})
        MATCH (target:Entity {{id: $target_id}})

        MERGE (source)-[r:{relationship_type} {{claim_id: $claim_id}}]->(target)

        SET
            r.document_id = $document_id,
            r.evidence = $evidence,
            r.confidence = $confidence,
            r.extracted_at = datetime()

        RETURN
            source.id AS source_id,
            source.name AS source,
            type(r) AS relationship,
            target.id AS target_id,
            target.name AS target,
            r.document_id AS document_id,
            r.evidence AS evidence,
            r.confidence AS confidence,
            r.claim_id AS claim_id
        """

        async with self.driver.session(database="neo4j") as session:
            result = await session.run(
                query,
                source_id=source_id,
                target_id=target_id,
                claim_id=claim_id,
                document_id=document_id,
                evidence=evidence,
                confidence=confidence,
            )

            record = await result.single()

            return dict(record) if record else None

    async def find_entity_resolution_candidates(
            self,
            name: str,
            entity_type: str,
            description: str | None = None,
            limit: int = 5,
    ) -> list[dict]:
        search_text = f"{name} {description or ''}"

        terms = list(dict.fromkeys(
            re.findall(r"\w+", search_text.casefold())
        ))

        if not terms:
            return []

        # Build a Lucene query from the entity name and description.
        search_query = " OR ".join(
            f'"{term}"' for term in terms
        )

        query = """
        CALL db.index.fulltext.queryNodes(
            'entity_search',
            $search_query
        )
        YIELD node, score

        WHERE node.entity_type = $entity_type

        RETURN
            node.id AS id,
            node.name AS name,
            node.entity_type AS entity_type,
            node.description AS description,
            node.canonical_key AS canonical_key,
            score

        ORDER BY score DESC
        LIMIT $limit
        """

        async with self.driver.session(database="neo4j") as session:
            result = await session.run(
                query,
                search_query=search_query,
                entity_type=entity_type,
                limit=limit,
            )

            return await result.data()

    async def create_entity_mention(
            self,
            entity_id: str,
            document_id: str,
            name: str,
            entity_type: str,
            description: str | None = None,
    ) -> dict | None:
        normalized_name = normalize_entity_name(name)

        mention_key = f"{document_id}:{entity_type}:{normalized_name}"

        query = """
        MATCH (e:Entity {id: $entity_id})

        MERGE (d:Document {id: $document_id})

        MERGE (m:EntityMention {mention_key: $mention_key})
        ON CREATE SET
            m.id = $mention_id,
            m.name = $name,
            m.entity_type = $entity_type,
            m.description = $description,
            m.created_at = datetime()

        MERGE (d)-[:CONTAINS_MENTION]->(m)
        MERGE (m)-[:REFERS_TO]->(e)

        RETURN
            m.id AS id,
            m.name AS name,
            m.entity_type AS entity_type,
            m.description AS description,
            d.id AS document_id,
            e.id AS entity_id,
            e.name AS canonical_entity
        """

        async with self.driver.session(database="neo4j") as session:
            result = await session.run(
                query,
                entity_id=entity_id,
                document_id=document_id,
                mention_key=mention_key,
                mention_id=str(uuid4()),
                name=name,
                entity_type=entity_type,
                description=description,
            )

            record = await result.single()
            return dict(record) if record else None

    async def reconcile_document_relationships(
            self,
            document_id: str,
            current_claim_ids: list[str],
    ) -> int:
        query = """
        MATCH ()-[r]->()
        WHERE r.document_id = $document_id
          AND NOT r.claim_id IN $current_claim_ids
        DELETE r
        RETURN count(r) AS deleted_count
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                document_id=document_id,
                current_claim_ids=current_claim_ids,
            )

            record = await result.single()

            return record["deleted_count"] if record else 0

    async def search_entities(
            self,
            query: str,
            limit: int = 10,
    ) -> list[dict]:
        search_terms = [
            term.strip()
            for term in query.split()
            if term.strip()
        ]

        if not search_terms:
            return []

        search_query = " OR ".join(
            f'"{term.replace(chr(34), "")}"'
            for term in search_terms
        )

        cypher = """
        CALL db.index.fulltext.queryNodes(
            'entity_search',
            $search_query
        )
        YIELD node, score

        RETURN
            node.id AS id,
            node.name AS name,
            node.entity_type AS entity_type,
            node.description AS description,
            node.canonical_key AS canonical_key,
            score

        ORDER BY score DESC
        LIMIT $limit
        """

        async with self.driver.session() as session:
            result = await session.run(
                cypher,
                search_query=search_query,
                limit=limit,
            )

            records = await result.data()

        return records

    async def get_entity_relationships(
            self,
            entity_ids: list[str],
            document_ids: list[UUID],
            limit: int = 50,
    ) -> list[dict]:
        if not entity_ids or not document_ids:
            return []

        query = """
        MATCH (source:Entity)-[r]->(target:Entity)
        WHERE source.id IN $entity_ids
          AND r.document_id IN $document_ids

        RETURN
            source.id AS source_id,
            source.name AS source_name,
            source.entity_type AS source_type,
            type(r) AS relationship_type,
            target.id AS target_id,
            target.name AS target_name,
            target.entity_type AS target_type,
            r.document_id AS document_id,
            r.evidence AS evidence,
            r.confidence AS confidence,
            r.claim_id AS claim_id

        ORDER BY r.confidence DESC
        LIMIT $limit
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                entity_ids=entity_ids,
                document_ids=[str(document_id) for document_id in document_ids],
                limit=limit,
            )

            records = await result.data()

        return records

    async def get_entity_context(
            self,
            entity_id: str,
            document_ids: list[UUID],
            limit: int = 50,
    ) -> dict | None:
        """This method will retrieve an entity and its immediate neighborhood, including both incoming and
        outgoing relationships, restricted to the allowed documents."""

        if not document_ids:
            return None

        query = """
        MATCH (e:Entity {id: $entity_id})

        OPTIONAL MATCH (source:Entity)-[incoming]->(e)
        WHERE incoming.document_id IN $document_ids

        OPTIONAL MATCH (e)-[outgoing]->(target:Entity)
        WHERE outgoing.document_id IN $document_ids

        RETURN
            e.id AS id,
            e.name AS name,
            e.entity_type AS entity_type,
            e.description AS description,
            collect(DISTINCT {
                source_id: source.id,
                source_name: source.name,
                relationship_type: type(incoming),
                document_id: incoming.document_id,
                evidence: incoming.evidence,
                confidence: incoming.confidence
            }) AS incoming_relationships,
            collect(DISTINCT {
                target_id: target.id,
                target_name: target.name,
                relationship_type: type(outgoing),
                document_id: outgoing.document_id,
                evidence: outgoing.evidence,
                confidence: outgoing.confidence
            }) AS outgoing_relationships
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                entity_id=entity_id,
                document_ids=[
                    str(document_id)
                    for document_id in document_ids
                ],
            )

            record = await result.single()

        if record is None:
            return None

        data = record.data()

        data["incoming_relationships"] = [
            item for item in data["incoming_relationships"]
            if item["source_id"] is not None
        ]

        data["outgoing_relationships"] = [
            item for item in data["outgoing_relationships"]
            if item["target_id"] is not None
        ]

        return data

    async def find_entities_in_documents(
            self,
            entity_ids: list[str],
            document_ids: list[UUID],
    ) -> list[dict]:
        """
        This method returns only entities that have at least one mention in an allowed document.
        :param entity_ids:
        :param document_ids:
        :return:
        """
        if not entity_ids or not document_ids:
            return []

        query = """
        MATCH (d:Document)-[:CONTAINS_MENTION]->(m:EntityMention)
              -[:REFERS_TO]->(e:Entity)
        WHERE d.id IN $document_ids
          AND e.id IN $entity_ids

        RETURN DISTINCT
            e.id AS id,
            e.name AS name,
            e.entity_type AS entity_type,
            e.description AS description,
            e.canonical_key AS canonical_key
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                entity_ids=entity_ids,
                document_ids=[
                    str(document_id)
                    for document_id in document_ids
                ],
            )

            records = await result.data()

        return records
