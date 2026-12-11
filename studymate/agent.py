"""The StudyMate agent: plan -> retrieve -> generate -> self-check (-> revise).

Built as a LangGraph state machine so each step of the task chain is a separate,
inspectable node. The trace of every step is returned to the UI so students can
see how the answer was produced.
"""
from __future__ import annotations

import json
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from . import config
from .ingest import Chunk, VectorStore, format_context
from .llm import complete_json
from .prompts import CHECKER, PLANNER, SPECS, user_message

MAX_REVISIONS = 1


class AgentState(TypedDict, total=False):
    request: str
    forced_task: str | None
    quiz_size: int
    plan: dict
    chunks: list[Chunk]
    draft: dict | None
    raw: str
    check: dict | None
    revisions: int
    trace: list[dict]


def valid_citations(result: dict | None, n_sources: int) -> tuple[list[str], list[str]]:
    """Split the cited ids in a result into (valid, invalid)."""
    if not result:
        return [], []
    cited = set(result.get("citations") or [])
    for item in result.get("questions", []) + result.get("key_concepts", []):
        if isinstance(item, dict) and item.get("citation"):
            cited.add(item["citation"])
    allowed = {f"S{i}" for i in range(1, n_sources + 1)}
    return sorted(cited & allowed), sorted(cited - allowed)


class StudyAgent:
    def __init__(self, llm, store: VectorStore, top_k: int | None = None, self_check: bool = True):
        self.llm = llm
        self.store = store
        self.top_k = top_k or config.TOP_K
        self.self_check = self_check
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def _plan(self, s: AgentState) -> AgentState:
        plan, _ = complete_json(self.llm, PLANNER.system(),
                                f"<student_request>\n{s['request']}\n</student_request>",
                                effort="low")
        if not plan or plan.get("task_type") not in SPECS:
            plan = {"task_type": "answer", "topic": s["request"], "search_queries": [s["request"]]}
        if s.get("forced_task"):
            plan["task_type"] = s["forced_task"]
        queries = [q for q in plan.get("search_queries") or [] if isinstance(q, str)][:3]
        plan["search_queries"] = queries or [s["request"]]
        return {"plan": plan, "trace": s["trace"] + [{"step": "plan", "output": plan}]}

    def _retrieve(self, s: AgentState) -> AgentState:
        seen, chunks = set(), []
        for q in [s["request"]] + s["plan"]["search_queries"]:
            for c in self.store.search(q, self.top_k):
                if c.id not in seen:
                    seen.add(c.id)
                    chunks.append(c)
        chunks.sort(key=lambda c: c.score or 0, reverse=True)
        chunks = chunks[: self.top_k + 2]
        summary = [{"id": f"S{i}", "source": c.label(), "score": c.score}
                   for i, c in enumerate(chunks, 1)]
        return {"chunks": chunks, "trace": s["trace"] + [{"step": "retrieve", "output": summary}]}

    def _generate(self, s: AgentState) -> AgentState:
        task = s["plan"]["task_type"]
        spec = SPECS[task]
        extra = ""
        if task == "quiz":
            extra = f"Write exactly {s.get('quiz_size', 5)} questions."
        if s.get("check") and s["check"].get("verdict") == "revise":
            extra += ("\nA reviewer found problems in your previous draft. Fix them:\n"
                      + json.dumps(s["check"]) + "\nPrevious draft:\n" + json.dumps(s.get("draft")))
        draft, raw = complete_json(self.llm, spec.system(),
                                   user_message(s["request"], format_context(s["chunks"]), extra=extra))
        step = "revise" if s.get("revisions", 0) else "generate"
        return {"draft": draft, "raw": raw,
                "trace": s["trace"] + [{"step": step, "output": draft or raw}]}

    def _check(self, s: AgentState) -> AgentState:
        _, invalid = valid_citations(s.get("draft"), len(s["chunks"]))
        check, _ = complete_json(
            self.llm, CHECKER.system(),
            f"<course_material>\n{format_context(s['chunks'])}\n</course_material>\n\n"
            f"<draft>\n{json.dumps(s.get('draft') or s.get('raw'))}\n</draft>", effort="low")
        check = check or {"verdict": "pass", "feedback": "checker output unreadable; skipped"}
        if s.get("draft") is None:
            check["verdict"] = "revise"
            check["feedback"] = "Draft was not valid JSON. " + check.get("feedback", "")
        if invalid:
            check["verdict"] = "revise"
            check["invalid_citations"] = sorted(set(check.get("invalid_citations", []) + invalid))
        return {"check": check, "trace": s["trace"] + [{"step": "self-check", "output": check}]}

    def _route(self, s: AgentState) -> str:
        if s["check"].get("verdict") == "revise" and s.get("revisions", 0) < MAX_REVISIONS:
            return "revise"
        return "done"

    def _bump(self, s: AgentState) -> AgentState:
        return {"revisions": s.get("revisions", 0) + 1}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("generate", self._generate)
        g.add_node("bump", self._bump)
        g.set_entry_point("plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "generate")
        if self.self_check:
            g.add_node("check", self._check)
            g.add_edge("generate", "check")
            g.add_conditional_edges("check", self._route, {"revise": "bump", "done": END})
            g.add_edge("bump", "generate")
        else:
            g.add_edge("generate", END)
        return g.compile()

    def run(self, request: str, task: str | None = None, quiz_size: int = 5) -> dict[str, Any]:
        state = self.graph.invoke({"request": request, "forced_task": task, "quiz_size": quiz_size,
                                   "trace": [], "revisions": 0})
        return {
            "task": state["plan"]["task_type"],
            "result": state.get("draft"),
            "raw": state.get("raw", ""),
            "sources": {f"S{i}": c for i, c in enumerate(state["chunks"], 1)},
            "check": state.get("check"),
            "trace": state["trace"],
        }
