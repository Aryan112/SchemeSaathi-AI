"""Fast unit tests that do not download models or make API calls."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from .answer import answer_question, validate_answer
from .catalog import Record, catalog_hash, catalog_summary, make_chunks, valid_url
from .retrieve import retrieve_records
from . import vector_store


def sample_catalog():
    return [
        Record("SCH001", "scheme", "Skill development scheme", {
            "id": "SCH001", "name": "Skill development scheme",
            "description": "Training for young adults", "benefits": ["Training"],
        }),
        Record("VAC001", "vacancy", "Computer science trainee", {
            "id": "VAC001", "title": "Computer science trainee",
            "qualification": ["BE CSE"], "total_vacancies": 12, "status": "open",
        }),
        Record("VAC002", "vacancy", "Research assistant", {
            "id": "VAC002", "title": "Research assistant",
            "qualification": ["Graduate"], "total_vacancies": None, "status": "open",
        }),
        Record("VAC003", "vacancy", "Railway assistant", {
            "id": "VAC003", "title": "Railway assistant",
            "total_vacancies": 100, "status": "closed",
        }),
    ]


class FakeStore:
    def __init__(self, records):
        self.docs = []
        for chunk_id, text, metadata in make_chunks(records):
            self.docs.append(types.SimpleNamespace(id=chunk_id, page_content=text, metadata=metadata))

    def get(self, include=None):
        return {"ids": [doc.id for doc in self.docs]}

    def similarity_search(self, query, k, filter=None):
        docs = self.docs
        if filter:
            docs = [d for d in docs if d.metadata["record_type"] == filter["record_type"]]
        return docs[:k]


class LogicTests(unittest.TestCase):
    def setUp(self):
        self.records = sample_catalog()
        self.store = FakeStore(self.records)

    def test_chunk_ids_and_source_metadata(self):
        chunks = list(make_chunks(self.records))
        self.assertTrue(chunks)
        self.assertEqual(len({c[0] for c in chunks}), len(chunks))
        self.assertEqual({c[2]["record_id"] for c in chunks}, {r.id for r in self.records})
        self.assertTrue(all(c[2]["record_id"] in c[1] for c in chunks))

    def test_catalog_hash_is_stable_but_detects_changes(self):
        self.assertEqual(catalog_hash(self.records), catalog_hash(self.records[::-1]))
        changed = self.records + [Record("SCH002", "scheme", "Another scheme", {"id": "SCH002"})]
        self.assertNotEqual(catalog_hash(self.records), catalog_hash(changed))

    def test_retrieval_type_and_deduplication(self):
        matches = retrieve_records("computer science", self.records, self.store, "vacancy")
        self.assertEqual(len(matches), 3)
        self.assertTrue(all(r.kind == "vacancy" for r in matches))
        self.assertEqual(len({r.id for r in matches}), len(matches))
        explicit = retrieve_records("Tell me about VAC003", self.records, self.store, "vacancy")
        self.assertEqual(explicit[0].id, "VAC003")

    def test_counts_do_not_include_closed_or_unknown(self):
        with patch("scheme_ai.catalog.vacancy_status", side_effect=lambda r: r.data["status"]):
            summary = catalog_summary(self.records)
        self.assertEqual(summary["open_listings_from_saved_notices"], 2)
        self.assertEqual(summary["known_advertised_openings_in_open_listings"], 12)
        self.assertEqual(summary["open_listings_without_confirmed_count"], 1)

    def test_citation_checks(self):
        valid, ids = validate_answer("The notice lists 12 openings [VAC001].", self.records)
        self.assertEqual(ids, ["VAC001"])
        self.assertTrue(valid.startswith("The notice"))
        _, ids = validate_answer("Invented vacancy [VAC999]", self.records)
        self.assertEqual(ids, [])
        _, ids = validate_answer("Uncited result", self.records)
        self.assertEqual(ids, [])
        _, ids = validate_answer("INSUFFICIENT_DATA", self.records)
        self.assertEqual(ids, [])
        _, ids = validate_answer("Apply at https://example.com [VAC001]", self.records)
        self.assertEqual(ids, [])

    def test_mock_answer_receives_source_data(self):
        received = []
        def invoke(messages):
            received.extend(messages)
            return types.SimpleNamespace(text="Saved recruitment has 12 openings [VAC001].")
        model = types.SimpleNamespace(invoke=invoke)
        with patch("scheme_ai.catalog.vacancy_status", side_effect=lambda r: r.data["status"]):
            result = answer_question("How many openings in VAC001?", self.records, self.store, model, "vacancy")
        evidence = json.loads(received[1][1])
        self.assertEqual(evidence["retrieved_records"][0]["record_id"], "VAC001")
        self.assertEqual(result["citations"], ["VAC001"])
        self.assertTrue(all(r.kind == "vacancy" for r in result["matches"]))

    def test_missing_manifest_refuses_stale_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(vector_store, "VECTOR_DIR", Path(tmp)):
                with self.assertRaises(vector_store.IndexNotReady):
                    vector_store.open_index(self.records)
                path = vector_store.marker_path(self.records)
                path.write_text(json.dumps({"catalog_hash": "incorrect"}))
                with self.assertRaises(vector_store.IndexNotReady):
                    vector_store.open_index(self.records)

    def test_source_link_validation(self):
        self.assertEqual(valid_url("https://example.gov.in/jobs"), "https://example.gov.in/jobs")
        self.assertIsNone(valid_url("javascript:alert(1)"))
        self.assertIsNone(valid_url("https://example.org/\n"))
        self.assertIsNone(valid_url(None))


if __name__ == "__main__":
    unittest.main()
