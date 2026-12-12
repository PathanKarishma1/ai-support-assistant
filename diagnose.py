"""Diagnostic: show the raw scores behind each retrieval decision, with NO cutoff applied.

Usage:
    python diagnose.py eval_hard.json

For every question it prints:
  rank        position of the first correct chunk among the top 8 (- = not found at all)
  cos(exp)    meaning-similarity score of that correct chunk
  rerank(exp) reranker score of that correct chunk
  top_cos     best meaning-similarity score among all retrieved chunks
  top_rerank  best reranker score among all retrieved chunks
"""
import json
import statistics
import sys

import rag


def fmt(x, width=8):
    return f"{'-':>{width}}" if x is None else f"{x:>{width}.2f}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "eval_hard.json"
    with open(path, encoding="utf-8") as f:
        questions = json.load(f)

    if rag.get_collection().count() == 0:
        print("Database is empty. Upload and process your PDFs in the app first.")
        return

    print(f"{'#':>2} {'scope':<5} {'rank':>4} {'cos(exp)':>8} {'rerank(exp)':>11} "
          f"{'top_cos':>8} {'top_rerank':>10}  question")

    in_cos, in_rer, out_cos, out_rer = [], [], [], []
    for i, item in enumerate(questions, start=1):
        expected = item.get("sources") or ([item["source"]] if item.get("source") else [])
        hits = rag.retrieve(item["q"], k=8, mode="hybrid_rerank")  # no cutoff here

        top_cos = max((h["score"] for h in hits), default=None)
        top_rer = hits[0].get("rerank") if hits else None

        rank = cos_exp = rer_exp = None
        for r, h in enumerate(hits, start=1):
            if h["source"] in expected:
                rank, cos_exp, rer_exp = r, h["score"], h.get("rerank")
                break

        scope = "in" if expected else "OUT"
        if expected:
            if cos_exp is not None:
                in_cos.append(cos_exp)
            if rer_exp is not None:
                in_rer.append(rer_exp)
        else:
            if top_cos is not None:
                out_cos.append(top_cos)
            if top_rer is not None:
                out_rer.append(top_rer)

        print(f"{i:>2} {scope:<5} {rank if rank else '-':>4} {fmt(cos_exp)} {fmt(rer_exp, 11)} "
              f"{fmt(top_cos)} {fmt(top_rer, 10)}  {item['q'][:55]}")

    print("\nSUMMARY")
    if in_cos:
        print(f"  in-scope  cos(exp):    lowest {min(in_cos):.2f}   median {statistics.median(in_cos):.2f}")
    if in_rer:
        print(f"  in-scope  rerank(exp): lowest {min(in_rer):.2f}   median {statistics.median(in_rer):.2f}")
    if out_cos:
        print(f"  out-of-scope top_cos:    highest {max(out_cos):.2f}")
    if out_rer:
        print(f"  out-of-scope top_rerank: highest {max(out_rer):.2f}")


if __name__ == "__main__":
    main()
