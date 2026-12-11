"""Offline tests: no API key needed. A fake LLM stands in for Claude."""
import json
import os

import pytest

from evaluation.evaluate import format_ok, key_fact_accuracy
from studymate.agent import StudyAgent, valid_citations
from studymate.ingest import VectorStore
from studymate.llm import parse_json

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "evaluation", "sample_docs")


class FakeLLM:
    """Returns canned JSON depending on which prompt it receives."""
    def __init__(self, bad_first_draft=False):
        self.calls = []
        self.bad_first_draft = bad_first_draft

    def complete(self, system, user, effort=None):
        self.calls.append(system)
        if "planning module" in system:
            return json.dumps({"task_type": "answer", "topic": "rag",
                               "search_queries": ["retrieval augmented generation"]})
        if "fact-checker" in system:
            return json.dumps({"verdict": "pass", "unsupported_claims": [],
                               "invalid_citations": [], "feedback": ""})
        drafts = sum("tutor" in c for c in self.calls)
        cite = "S99" if self.bad_first_draft and drafts == 1 else "S1"
        return json.dumps({"answer": "RAG retrieves chunks and puts them in the prompt.",
                           "key_points": ["retrieval"], "citations": [cite],
                           "found_in_material": True, "confidence": "high"})


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    s = VectorStore(db_dir=str(tmp_path_factory.mktemp("db")), collection="test_col")
    assert s.add_folder(SAMPLES) > 5
    return s


def test_retrieval_finds_right_lecture(store):
    hits = store.search("What is hallucination and how does RAG reduce it?", 3)
    assert hits[0].source == "lecture03_rag_and_hallucination.md"


def test_agent_chain_runs(store):
    out = StudyAgent(FakeLLM(), store).run("Explain RAG")
    assert [t["step"] for t in out["trace"]] == ["plan", "retrieve", "generate", "self-check"]
    assert out["result"]["citations"] == ["S1"]


def test_invalid_citation_triggers_revision(store):
    out = StudyAgent(FakeLLM(bad_first_draft=True), store).run("Explain RAG")
    steps = [t["step"] for t in out["trace"]]
    assert "revise" in steps and out["result"]["citations"] == ["S1"]


def test_parse_json_handles_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} hope this helps') == {"a": {"b": 2}}
    assert parse_json("no json here") is None


def test_metrics():
    item = {"answerable": True, "key_facts": [["cosine"], ["vector"]]}
    assert key_fact_accuracy(item, {"answer": "Cosine similarity of vectors"}) == 1.0
    assert key_fact_accuracy({"answerable": False}, {"found_in_material": False}) == 1.0
    good = json.dumps({"answer": "x", "key_points": [], "citations": [],
                       "found_in_material": True, "confidence": "high"})
    assert format_ok(good, cot=False) and not format_ok(good, cot=True)
    assert valid_citations({"citations": ["S1", "S7"]}, 4) == (["S1"], ["S7"])
