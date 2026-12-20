"""Evaluate retrieval and escalation.

    python -m eval.run_eval --mode hybrid
    python -m eval.run_eval --mode dense --no-grader      # ablation: threshold only
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from app.rag.escalation import EscalationPolicy
from app.rag.retriever import HybridRetriever


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--no-grader", action="store_true")
    args = ap.parse_args()

    cases = json.loads(Path("eval/test_cases.json").read_text(encoding="utf-8"))
    retriever = HybridRetriever(mode=args.mode)
    policy = EscalationPolicy(grader_enabled=not args.no_grader)

    cm = Counter()             # confusion matrix on "answerable"
    by_type = Counter(); by_type_ok = Counter()
    hits = answerable_total = 0

    print(f"{'type':<12} {'ok':<3} {'top':>5}  {'pred':<6} question")
    for c in cases:
        res = retriever.search(c["question"])
        d = policy.assess(c["question"], res)
        exp, pred = c["answerable"], d.answerable
        cm[(exp, pred)] += 1
        by_type[c["type"]] += 1
        ok = exp == pred
        by_type_ok[c["type"]] += ok
        if exp:
            answerable_total += 1
            hits += c["expected_id"] in [ch.id for ch in res.chunks]
        print(f"{c['type']:<12} {'✔' if ok else '✘':<3} {res.top_dense_score:>5.2f}  "
              f"{str(pred):<6} {c['question']}  ({d.reason[:60]})")

    total = len(cases)
    acc = (cm[(True, True)] + cm[(False, False)]) / total
    false_answer = cm[(False, True)] / max(1, cm[(False, True)] + cm[(False, False)])
    false_escalate = cm[(True, False)] / max(1, cm[(True, True)] + cm[(True, False)])

    print("\n=== Summary ===")
    print(f"mode={args.mode} grader={'off' if args.no_grader else 'on'}")
    print(f"Escalation accuracy      : {acc:.0%}")
    print(f"False-answer rate (worst): {false_answer:.0%}   ← answered when it should have said 'I don't know'")
    print(f"False-escalation rate    : {false_escalate:.0%}")
    print(f"Retrieval hit@k          : {hits}/{answerable_total}")
    for t in by_type:
        print(f"  {t:<12} {by_type_ok[t]}/{by_type[t]}")


if __name__ == "__main__":
    main()
