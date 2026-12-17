"""Semantic search plus record-level deduplication."""
import argparse
import re

from .catalog import load_catalog
from .vector_store import open_index


def retrieve_records(query, records, store, kind="all", limit=5):
    query = query.strip()
    if not query:
        raise ValueError("Enter a question first.")
    if len(query) > 1000:
        raise ValueError("Please keep your question under 1,000 characters.")
    if kind not in {"all", "scheme", "vacancy"}:
        raise ValueError("Invalid search category.")

    eligible = {r.id: r for r in records if kind == "all" or r.kind == kind}
    if not eligible:
        return []

    # CSE and Computer Science describe the same search topic.
    search_query = re.sub(r"\bCSE\b", "computer science engineering", query, flags=re.I)
    # Prioritize explicit record IDs, then use cosine similarity search.
    found = {}
    for record_id in re.findall(r"\b(?:SCH|VAC)\d+\b", query.upper()):
        if record_id in eligible:
            found[record_id] = eligible[record_id]
            if len(found) >= limit:
                return list(found.values())

    kwargs = {"k": min(24, len(store.get(include=[])["ids"]))}
    if kind != "all":
        kwargs["filter"] = {"record_type": kind}
    if kwargs["k"] == 0:
        return list(found.values())

    for doc in store.similarity_search(search_query, **kwargs):
        record_id = doc.metadata.get("record_id")
        if record_id in eligible:
            found.setdefault(record_id, eligible[record_id])
        if len(found) >= limit:
            break
    return list(found.values())


def main():
    parser = argparse.ArgumentParser(description="Test local retrieval without a Gemini API key.")
    parser.add_argument("query")
    parser.add_argument("--type", choices=["all", "scheme", "vacancy"], default="all")
    args = parser.parse_args()
    records = load_catalog()
    store = open_index(records)
    matches = retrieve_records(args.query, records, store, kind=args.type)
    print("Candidate records (not eligibility decisions):")
    for record in matches:
        print(f"[{record.id}] {record.title}")


if __name__ == "__main__":
    main()
