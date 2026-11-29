from neo4j import AsyncGraphDatabase

from app.core.settings import settings


def create_neo4j_driver():
    return AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(
            settings.neo4j_user,
            settings.neo4j_password.get_secret_value(),
        ),
    )
