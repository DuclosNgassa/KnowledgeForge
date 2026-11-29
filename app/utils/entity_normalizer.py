import re
import unicodedata


def normalize_entity_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)

    normalized = normalized.casefold().strip()

    normalized = re.sub(r"\s+", " ", normalized)

    return normalized
