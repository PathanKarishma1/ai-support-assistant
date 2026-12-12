"""Evaluate the RAG pipeline and compare search methods.

Usage:
    python eval.py                                  # compare vector / hybrid / hybrid_rerank (free)
    python eval.py --file eval_hard.json            # same, on the harder test set
    python eval.py --file eval_hard.json --answers  # also test final answers (uses Gemini API)
    python eval.py --file eval_hard.json --answers --mode vector

Metrics
  Hit rate : the correct source file(s) appear in the retrieved chunks.
             Measured on in-scope questions only. Out-of-scope questions have nothing
             correct to retrieve, so they are judged in the --answers run instead.
  MRR      : Mean Reciprocal Rank. 1.0 = correct chunk always first, 0.5 = usually second.
             Measured on in-scope questions only.
  Answer   : the generated answer contains an expected keyword
             (out-of-scope questions: the bot says it couldn't find the answer).
"""
import argparse
import csv
import json
import time

import rag


def expected_sources(item):
    if "sources" in item:
        return item["sources"]
    return [item["source"]] if item.get("source") else []


def check_retrieval(item, hits):
    """Return (is_hit, reciprocal_rank). Both are None for out-of-scope questions."""
    expected = expected_sources(item)
    if not expected:
        return None, None
    found = [h["source"] for h in hits]
    if item.get("require_all"):
        ok = all(s in found for s in expected)
    else:
        ok = any(s in found for s in expected)
    rr = 0.0
    for rank, h in enumerate(hits, start=1):
        if h["source"] in expected:
            rr = 1.0 / rank
            break
    return ok, rr


def run_mode(mode, questions, with_answers):
    rows, hits_ok, in_scope, rrs, ans_ok = [], 0, 0, [], 0
    print(f"\n=== mode: {mode} ===")
    for i, item in enumerate(questions, start=1):
        q, keywords = item["q"], item["keywords"]
        hits = [h for h in rag.retrieve(q, mode=mode) if h["score"] >= rag.MIN_SIMILARITY]
        ok, rr = check_retrieval(item, hits)
        if ok is not None:
            in_scope += 1
            hits_ok += ok
        if rr is not None:
            rrs.append(rr)

        reply, a_ok = "", ""
        if with_answers:
            reply, _, _ = rag.answer(q, mode=mode)
            a_ok = any(k.lower() in reply.lower() for k in keywords)
            ans_ok += bool(a_ok)
            time.sleep(4)  # stay under free-tier rate limits

        line = f"{i:>2}. retrieval={'n/a ' if ok is None else ('OK  ' if ok else 'MISS')}"
        if with_answers:
            line += f" answer={'OK ' if a_ok else 'MISS'}"
        print(line + f"  {q}")
        rows.append({
            "mode": mode, "question": q, "expected_sources": "|".join(expected_sources(item)),
            "retrieved": "|".join(h["source"] for h in hits),
            "retrieval_ok": "" if ok is None else ok, "rr": "" if rr is None else round(rr, 3),
            "answer": reply.replace("\n", " "), "answer_ok": a_ok,
        })

    n = len(questions)
    return {
        "mode": mode,
        "hit": hits_ok / in_scope if in_scope else 0.0,
        "in_scope": in_scope,
        "mrr": sum(rrs) / len(rrs) if rrs else 0.0,
        "answer": (ans_ok / n) if with_answers else None,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval_questions.json")
    ap.add_argument("--answers", action="store_true", help="also test generated answers")
    ap.add_argument("--mode", default=None, help="vector | hybrid | hybrid_rerank | all")
    args = ap.parse_args()

    with open(args.file, encoding="utf-8") as f:
        questions = json.load(f)

    if rag.get_collection().count() == 0:
        print("Database is empty. Upload and process your PDFs in the app first.")
        return

    if args.mode in (None, "all"):
        modes = [rag.SEARCH_MODE] if (args.answers and args.mode is None) else list(rag.MODES)
    else:
        modes = [args.mode]
    if args.answers and len(modes) > 1:
        print("Tip: with --answers, test one mode at a time, e.g. --mode hybrid_rerank")
        return

    results = [run_mode(m, questions, args.answers) for m in modes]

    print("\n" + "=" * 62)
    print(f"File: {args.file}   Questions: {len(questions)}   "
          f"(hit rate and MRR use the {results[0]['in_scope']} in-scope ones)")
    head = f"{'Mode':<16}{'Hit rate':>10}{'MRR':>8}"
    if args.answers:
        head += f"{'Answers':>10}"
    print(head)
    for r in results:
        line = f"{r['mode']:<16}{r['hit']:>10.0%}{r['mrr']:>8.2f}"
        if args.answers:
            line += f"{r['answer']:>10.0%}"
        print(line)
    print("=" * 62)

    all_rows = [row for r in results for row in r["rows"]]
    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("Details saved to eval_results.csv")


if __name__ == "__main__":
    main()
