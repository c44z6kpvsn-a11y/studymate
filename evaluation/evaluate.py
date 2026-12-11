"""Evaluation: zero-shot vs few-shot vs chain-of-thought (vs the full agent).

Usage (from the project root):
    python -m evaluation.evaluate                       # all strategies, full test set
    python -m evaluation.evaluate --limit 5             # quick smoke run
    python -m evaluation.evaluate --strategies zero_shot few_shot
    python -m evaluation.evaluate --retrieval-only      # no API key needed

Metrics (per answer, then averaged per strategy):
  accuracy            answerable: share of the reference key facts present in the answer
                      unanswerable: 1 if the model says the material does not cover it, else 0
  relevance           LLM judge score 1-5, rescaled to 0-1
  format_consistency  1 if the raw reply is valid JSON with every required key and type
                      (no retry, so a formatting slip counts as a failure)
  hallucination_rate  share of answers the judge finds have at least one claim not
                      supported by the retrieved sources, or that cite a source id
                      that was not provided
Also reported: retrieval hit rate (gold file among the retrieved chunks), average
latency and tokens per question.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from datetime import datetime

from studymate import config
from studymate.agent import StudyAgent, valid_citations
from studymate.ingest import VectorStore, format_context
from studymate.llm import ClaudeLLM, LLMError, complete_json, parse_json
from studymate.prompts import TUTOR, TUTOR_COT, user_message

HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGIES = ["zero_shot", "few_shot", "cot", "agent"]
REQUIRED = {"answer": str, "key_points": list, "citations": list,
            "found_in_material": bool, "confidence": str}

JUDGE_SYSTEM = """You are an impartial grader for a study assistant. You get the course material
the assistant was given, the student's question and the assistant's answer.
Grade only against the course material, never your own knowledge.
Reply with ONLY this JSON object:
{"relevance": 1-5 (5 = fully addresses the question, 1 = off-topic),
 "unsupported_claims": ["each factual claim in the answer that the material does not support"],
 "hallucination": true if unsupported_claims is not empty, else false}
An answer that correctly says the material does not cover the question has no unsupported claims."""


def format_ok(raw: str, cot: bool) -> bool:
    data = parse_json(raw)
    if data is None:
        return False
    req = dict(REQUIRED, **({"reasoning": str} if cot else {}))
    return all(isinstance(data.get(k), t) for k, t in req.items())


def key_fact_accuracy(item: dict, result: dict | None) -> float:
    if result is None:
        return 0.0
    if not item["answerable"]:
        return 1.0 if result.get("found_in_material") is False else 0.0
    text = (str(result.get("answer", "")) + " " + " ".join(map(str, result.get("key_points", [])))).lower()
    hits = sum(any(alt.lower() in text for alt in alts) for alts in item["key_facts"])
    return hits / len(item["key_facts"])


def run_one(strategy, item, llm, store, agent):
    """Returns (result_dict_or_None, raw_text, retrieved_chunks)."""
    if strategy == "agent":
        out = agent.run(item["question"], task="answer")
        return out["result"], out["raw"], list(out["sources"].values())
    chunks = store.search(item["question"], config.TOP_K)
    spec = TUTOR_COT if strategy == "cot" else TUTOR
    raw = llm.complete(spec.system(), user_message(item["question"], format_context(chunks), strategy))
    return parse_json(raw), raw, chunks


def judge(judge_llm, item, result, raw, chunks) -> dict:
    answer = json.dumps({k: v for k, v in (result or {}).items() if k != "reasoning"}) if result else raw
    data, _ = complete_json(judge_llm, JUDGE_SYSTEM,
                            f"<course_material>\n{format_context(chunks)}\n</course_material>\n"
                            f"<question>{item['question']}</question>\n<answer>{answer}</answer>",
                            effort="low")
    return data or {"relevance": None, "unsupported_claims": [], "hallucination": None}


def summarize(rows):
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None
    out = {}
    for s in sorted({r["strategy"] for r in rows}, key=STRATEGIES.index):
        rs = [r for r in rows if r["strategy"] == s]
        out[s] = {
            "n": len(rs),
            "accuracy": mean([r["accuracy"] for r in rs]),
            "accuracy_answerable": mean([r["accuracy"] for r in rs if r["answerable"]]),
            "refusal_correct_unanswerable": mean([r["accuracy"] for r in rs if not r["answerable"]]),
            "relevance": mean([(r["relevance"] - 1) / 4 if r["relevance"] else None for r in rs]),
            "format_consistency": mean([float(r["format_ok"]) for r in rs]),
            "hallucination_rate": mean([float(r["hallucination"]) if r["hallucination"] is not None
                                        else None for r in rs]),
            "retrieval_hit_rate": mean([float(r["retrieval_hit"]) for r in rs if r["answerable"]]),
            "avg_latency_s": mean([r["latency_s"] for r in rs]),
        }
    return out


def retrieval_only(store, items):
    hits = []
    for it in items:
        if not it["answerable"]:
            continue
        chunks = store.search(it["question"], config.TOP_K)
        hit = any(c.source == it["gold_source"] for c in chunks)
        top1 = bool(chunks) and chunks[0].source == it["gold_source"]
        hits.append((it["id"], hit, top1, chunks[0].score if chunks else None))
        print(f"{it['id']}  hit@{config.TOP_K}={hit}  top1={top1}  best_sim={hits[-1][3]}")
    print(f"\nRetrieval hit rate @{config.TOP_K}: {sum(h[1] for h in hits)}/{len(hits)}"
          f"   top-1: {sum(h[2] for h in hits)}/{len(hits)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--db", default=os.path.join("data", "eval_chroma"))
    args = ap.parse_args()

    items = json.load(open(os.path.join(HERE, "test_set.json")))[: args.limit]
    store = VectorStore(db_dir=args.db, collection="eval")
    if store.count() == 0:
        print("Indexed", store.add_folder(os.path.join(HERE, "sample_docs")), "chunks")
    if args.retrieval_only:
        return retrieval_only(store, items)

    llm, judge_llm = ClaudeLLM(), ClaudeLLM(model=config.JUDGE_MODEL)
    agent = StudyAgent(llm, store)
    rows = []
    for strategy in args.strategies:
        for it in items:
            t0 = time.time()
            result, raw, chunks = run_one(strategy, it, llm, store, agent)
            latency = time.time() - t0
            j = judge(judge_llm, it, result, raw, chunks)
            _, bad_cites = valid_citations(result, len(chunks))
            halluc = j.get("hallucination")
            if bad_cites:
                halluc = True
            row = {
                "strategy": strategy, "id": it["id"], "answerable": it["answerable"],
                "question": it["question"],
                "answer": (result or {}).get("answer", raw[:300]),
                "accuracy": round(key_fact_accuracy(it, result), 3),
                "relevance": j.get("relevance"),
                "format_ok": format_ok(raw, strategy == "cot"),
                "hallucination": halluc,
                "unsupported_claims": j.get("unsupported_claims", []),
                "invalid_citations": bad_cites,
                "retrieval_hit": any(c.source == it["gold_source"] for c in chunks),
                "latency_s": round(latency, 2),
            }
            rows.append(row)
            print(f"[{strategy:9}] {it['id']} acc={row['accuracy']:.2f} rel={row['relevance']} "
                  f"fmt={row['format_ok']} halluc={row['hallucination']} ({latency:.1f}s)")

    summary = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    meta = {"model": config.CLAUDE_MODEL, "judge_model": config.JUDGE_MODEL,
            "effort": config.EFFORT, "top_k": config.TOP_K, "n_questions": len(items),
            "usage_main": llm.usage, "usage_judge": judge_llm.usage, "run_at": stamp}
    with open(os.path.join(outdir, f"results_{stamp}.json"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "rows": rows}, f, indent=2)
    with open(os.path.join(outdir, f"summary_{stamp}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = list(next(iter(summary.values())).keys())
        w.writerow(["strategy"] + cols)
        for s, m in summary.items():
            w.writerow([s] + [m[c] for c in cols])

    print("\n| Strategy | Accuracy | Relevance | Format consistency | Hallucination rate |")
    print("|---|---|---|---|---|")
    for s, m in summary.items():
        print(f"| {s} | {m['accuracy']} | {m['relevance']} | {m['format_consistency']} | "
              f"{m['hallucination_rate']} |")
    print(f"\nSaved to evaluation/results/results_{stamp}.json")


if __name__ == "__main__":
    try:
        main()
    except LLMError as e:
        raise SystemExit(f"Stopped: {e}")
