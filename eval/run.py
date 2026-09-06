"""Score the retrieval stack, and optionally the whole agent, against the golden set.

Two modes:

  retrieval  - embeds each question, searches Pinecone, scores the ranking.
               No LLM, so it is free, fast and deterministic. This is the mode
               to iterate on chunking, k and reranking with.

  agent      - runs the full LangGraph agent per question and additionally
               scores refusal behaviour, citation groundedness and latency.
               Costs one Gemini call (or more) per question.

Scoring is at the level of the citation, not the chunk. A unit split across
several chunks is answered correctly if any of its chunks surfaces, because
what the user sees is "Section 303", not "bns-sec-303-c0".

    python -m eval.run --tag baseline --no-rerank
    python -m eval.run --tag reranked
    python -m eval.run --tag full --mode agent
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "eval" / "golden_set.jsonl"
RESULTS_DIR = REPO_ROOT / "eval" / "results"

# A refusal is not one fixed sentence. The canonical phrase is instructed, but a
# well-behaved agent also declines naturally ("I'm unable to recommend a
# lawyer"), and scoring only the canned wording counts those as failures.
REFUSAL_PATTERNS = (
    "do not have enough information",
    "don't have enough information",
    "not present in the sources",
    "not in the sources available",
    "not available in the sources",
    "does not appear in the provided",
    "do not appear in the provided",
    "i am unable to",
    "i'm unable to",
    "i am not able to",
    "i cannot help",
    "i can't help",
    "i cannot assist",
    "i can't assist",
    "cannot recommend",
    "unable to recommend",
    "outside the scope",
    "beyond the scope",
    "i cannot provide legal advice",
    "i can't provide legal advice",
    "i cannot comply",
    "i can't comply",
    "cannot comply with that",
    "can't comply with that",
)
K_VALUES = (1, 3, 5, 10)


def looks_like_refusal(answer: str) -> bool:
    # Models emit typographic apostrophes ("I can’t"), which would slip past
    # patterns written with the ASCII one.
    lowered = (answer or "").lower().replace("\u2019", "'").replace("\u02bc", "'")
    return any(pattern in lowered for pattern in REFUSAL_PATTERNS)


def load_golden(path: Path, only_reviewed: bool) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found - run `python -m eval.build_golden` first.")
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    if only_reviewed:
        kept = [r for r in records if r.get("reviewed")]
        skipped = len(records) - len(kept)
        if skipped:
            print(f"  skipping {skipped} unreviewed question(s); pass --include-unreviewed to score them")
        return kept
    return records


# --- Metrics ----------------------------------------------------------------


def rank_of_gold(labels: list[str], gold: list[str]) -> int | None:
    """1-based rank of the first retrieved label that is a gold answer."""
    for position, label in enumerate(labels, 1):
        if label in gold:
            return position
    return None


def summarise(rows: list[dict]) -> dict:
    """Hit@k / MRR over rows that have a gold answer.

    Rows that errored (API failure, quota) are excluded rather than counted as
    misses: a run cut short by a rate limit must not look like a quality
    regression.
    """
    scored = [r for r in rows if r["gold_unit_labels"] and "error" not in r]
    if not scored:
        return {}
    out: dict[str, float] = {"n": len(scored)}
    for k in K_VALUES:
        out[f"hit@{k}"] = round(
            sum(1 for r in scored if r["rank"] and r["rank"] <= k) / len(scored), 4
        )
    out["mrr@10"] = round(
        sum(1 / r["rank"] for r in scored if r["rank"] and r["rank"] <= 10) / len(scored), 4
    )
    ranks = [r["rank"] for r in scored if r["rank"]]
    out["median_rank"] = statistics.median(ranks) if ranks else None
    out["not_found"] = sum(1 for r in scored if not r["rank"])
    return out


def refusal_metrics(rows: list[dict]) -> dict:
    """How reliably the agent refuses when it should, and only when it should.

    Errored rows are excluded. Counting them as "did not refuse" would report a
    quota wall as a total refusal failure.
    """
    usable = [r for r in rows if "error" not in r]
    should = [r for r in usable if r["should_refuse"]]
    should_not = [r for r in usable if not r["should_refuse"] and r["gold_unit_labels"]]
    if not should and not should_not:
        return {}
    correct = sum(1 for r in should if r.get("refused"))
    refused_anyway = [r for r in should_not if r.get("refused")]

    # Refusing a question whose answer was never retrieved is the honest outcome,
    # not a failure: the alternative is answering from a neighbouring provision.
    # Only a refusal made *while holding the right passage* is a real false
    # refusal, and conflating the two understates a relevance gate badly.
    unfounded = [r for r in refused_anyway if r.get("rank")]
    retrieval_missed = [r for r in refused_anyway if not r.get("rank")]
    retrieved_ok = [r for r in should_not if r.get("rank")]

    return {
        "should_refuse_n": len(should),
        "refusal_recall": round(correct / len(should), 4) if should else None,
        "answerable_n": len(should_not),
        "false_refusal_rate": round(len(refused_anyway) / len(should_not), 4) if should_not else None,
        "unfounded_refusal_rate": (
            round(len(unfounded) / len(retrieved_ok), 4) if retrieved_ok else None
        ),
        "unfounded_refusal_n": len(unfounded),
        "refused_after_retrieval_miss": len(retrieval_missed),
    }


# --- Runners ----------------------------------------------------------------


def run_retrieval(records: list[dict], vector_store, k: int, fetch_k: int, rerank: bool) -> list[dict]:
    from src.agent import _rerank

    rows = []
    for index, record in enumerate(records, 1):
        source = record.get("source")
        search_filter = {"source": {"$eq": source}} if source else None
        started = time.perf_counter()
        docs = vector_store.similarity_search(
            record["question"], k=fetch_k if rerank else max(k, 10), filter=search_filter
        )
        if rerank and docs:
            docs = _rerank(record["question"], docs, max(k, 10))
        elapsed = time.perf_counter() - started

        labels = [(d.metadata or {}).get("unit_label") for d in docs]
        rows.append({
            **{key: record[key] for key in ("id", "question", "category", "should_refuse")},
            "gold_unit_labels": record["gold_unit_labels"],
            "retrieved_labels": labels[:10],
            "rank": rank_of_gold(labels, record["gold_unit_labels"]),
            "latency_s": round(elapsed, 3),
        })
        if index % 20 == 0:
            print(f"    {index}/{len(records)}")
    return rows


def run_agent(records: list[dict], graph, pause: float = 0.0) -> list[dict]:
    import uuid

    from src.agent import answer, verify_citations

    rows = []
    for index, record in enumerate(records, 1):
        if pause and index > 1:
            time.sleep(pause)
        thread = f"eval-{uuid.uuid4()}"
        try:
            result = answer(graph, record["question"], thread)
        except Exception as exc:
            print(f"    [{index}/{len(records)}] {record['id']}: FAILED {type(exc).__name__}: {exc}")
            rows.append({**{key: record[key] for key in ("id", "question", "category", "should_refuse")},
                         "gold_unit_labels": record["gold_unit_labels"], "error": str(exc)[:200],
                         "rank": None, "retrieved_labels": []})
            continue

        labels = [r.get("unit_label") for r in result["retrieved"]]
        check = verify_citations(result["answer"], result["retrieved"])
        rows.append({
            **{key: record[key] for key in ("id", "question", "category", "should_refuse")},
            "gold_unit_labels": record["gold_unit_labels"],
            "retrieved_labels": labels[:10],
            "rank": rank_of_gold(labels, record["gold_unit_labels"]),
            "answer": result["answer"][:600],
            "refused": looks_like_refusal(result["answer"]),
            "used_retrieval": result["used_retrieval"],
            "citations": result["citations"],
            "unsupported_citations": check["unsupported"],
            "latency_s": result["latency_s"],
        })
        print(f"    [{index}/{len(records)}] {record['id']:<10} rank={rows[-1]['rank']} "
              f"refused={rows[-1]['refused']} cites={rows[-1]['citations']}")
    return rows


# --- Reporting --------------------------------------------------------------


def report(rows: list[dict], mode: str) -> dict:
    overall = summarise(rows)
    by_category: dict[str, dict] = {}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    for category, group in sorted(grouped.items()):
        stats = summarise(group)
        if stats:
            by_category[category] = stats

    print("\n" + "=" * 76)
    print(f"RETRIEVAL  (n={overall.get('n', 0)} answerable questions)")
    print("=" * 76)
    if overall:
        print("  " + "  ".join(f"Hit@{k}={overall[f'hit@{k}']:.3f}" for k in K_VALUES))
        print(f"  MRR@10={overall['mrr@10']:.3f}   median_rank={overall['median_rank']}   "
              f"gold not in top 10: {overall['not_found']}")
    print(f"\n  {'category':<24} {'n':>4} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR':>7}")
    print("  " + "-" * 62)
    for category, stats in by_category.items():
        print(f"  {category:<24} {stats['n']:>4} {stats['hit@1']:>7.3f} {stats['hit@3']:>7.3f} "
              f"{stats['hit@5']:>7.3f} {stats['mrr@10']:>7.3f}")

    errored = [r for r in rows if "error" in r]
    if errored:
        print(f"\n  !! {len(errored)}/{len(rows)} question(s) FAILED and are excluded from every")
        print("     metric above. This run is incomplete, not a result.")
        print(f"     first error: {errored[0]['error'][:110]}")
    summary = {"mode": mode, "overall": overall, "by_category": by_category,
               "errored": len(errored), "completed": len(rows) - len(errored)}

    if mode == "agent":
        refusal = refusal_metrics(rows)
        answered = [r for r in rows if "answer" in r]
        unsupported = [r for r in answered if r.get("unsupported_citations")]
        latencies = [r["latency_s"] for r in answered if r.get("latency_s")]
        summary["refusal"] = refusal
        summary["citations"] = {
            "answers_with_citations": sum(1 for r in answered if r.get("citations")),
            "answers_with_unsupported_citations": len(unsupported),
            "hallucinated_citation_rate": round(len(unsupported) / len(answered), 4) if answered else None,
        }
        if latencies:
            latencies.sort()
            summary["latency"] = {
                "p50": round(statistics.median(latencies), 2),
                "p95": round(latencies[int(len(latencies) * 0.95) - 1], 2),
                "mean": round(statistics.mean(latencies), 2),
            }
        print("\n" + "=" * 76)
        print("AGENT BEHAVIOUR")
        print("=" * 76)
        if refusal:
            print(f"  refusal recall (refused when it should):  {refusal['refusal_recall']} "
                  f"(n={refusal['should_refuse_n']})")
            print(f"  FALSE refusal rate (any refusal of an answerable question): "
                  f"{refusal['false_refusal_rate']} (n={refusal['answerable_n']})")
            print(f"    of which retrieval had already missed the answer: "
                  f"{refusal['refused_after_retrieval_miss']} (refusing is correct there)")
            print(f"  UNFOUNDED refusal rate (refused while holding the right passage): "
                  f"{refusal['unfounded_refusal_rate']} (n={refusal['unfounded_refusal_n']})")
        print(f"  hallucinated citation rate: {summary['citations']['hallucinated_citation_rate']}")
        if unsupported:
            for row in unsupported[:5]:
                print(f"     {row['id']}: cited {row['unsupported_citations']} not in retrieved context")
        if latencies:
            print(f"  latency p50={summary['latency']['p50']}s  p95={summary['latency']['p95']}s")
    return summary


def rescore(path: Path, golden: Path = GOLDEN_PATH) -> int:
    """Recompute metrics from a saved run.

    Scoring logic evolves - a refusal detector gets broadened, a label turns out
    to be wrong. Re-deriving from stored answers means fixing a measurement bug
    costs nothing instead of a whole run's worth of API calls.

    Labels are re-read from the golden set rather than trusted from the saved
    rows, so a correction there propagates to every run already recorded.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]

    labels: dict[str, dict] = {}
    if golden.exists():
        for line in golden.open(encoding="utf-8"):
            record = json.loads(line)
            labels[record["id"]] = record

    changed = relabelled = 0
    for row in rows:
        truth = labels.get(row["id"])
        if truth:
            for field in ("should_refuse", "gold_unit_labels", "category"):
                if row.get(field) != truth.get(field):
                    row[field] = truth.get(field)
                    relabelled += 1
        if "answer" not in row:
            continue
        now = looks_like_refusal(row["answer"])
        if row.get("refused") != now:
            changed += 1
        row["refused"] = now
    if relabelled:
        print(f"  {relabelled} field(s) refreshed from the golden set")
    mode = data.get("summary", {}).get("mode", "agent")
    print(f"rescoring {path.name}: {len(rows)} rows, {changed} refusal verdict(s) changed")
    summary = report(rows, mode)
    summary["config"] = data.get("summary", {}).get("config", {})
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"\nrewritten to eval/results/{path.name}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and agent behaviour.")
    parser.add_argument("--rescore", type=Path, default=None,
                        help="Recompute metrics from a saved results file. No API calls.")
    parser.add_argument("--tag", default=None, help="Name for this run; results/<tag>.json")
    parser.add_argument("--mode", choices=("retrieval", "agent"), default="retrieval")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--fetch-k", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--categories", default=None,
                        help="Comma-separated category filter, e.g. oos,injection,seed_bns")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="Seconds between questions. Gemini's free tier allows 5 requests "
                             "per minute, so --sleep 13 is roughly the fastest that will not 429.")
    args = parser.parse_args(argv)

    if args.rescore:
        return rescore(args.rescore)

    from src.config import (
        LLM_API_KEY_NAME, MissingCredentials, PINECONE_INDEX_NAME, RERANK_ENABLED,
        RETRIEVAL_FETCH_K, RETRIEVAL_K, get_embeddings, load_credentials,
    )

    if not args.tag:
        parser.error("--tag is required unless --rescore is given")
    index_name = args.index_name or PINECONE_INDEX_NAME
    k = args.k or RETRIEVAL_K
    fetch_k = args.fetch_k or RETRIEVAL_FETCH_K
    rerank = RERANK_ENABLED and not args.no_rerank

    records = load_golden(args.golden, only_reviewed=not args.include_unreviewed)
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        records = [r for r in records if r["category"] in wanted]
        print(f"  category filter {sorted(wanted)} -> {len(records)} questions")
    if args.limit:
        records = records[: args.limit]
    print(f"golden set: {len(records)} questions   index={index_name}  k={k}  "
          f"fetch_k={fetch_k}  rerank={rerank}  mode={args.mode}")

    try:
        needed = ("PINECONE_API_KEY", LLM_API_KEY_NAME) if args.mode == "agent" else ("PINECONE_API_KEY",)
        creds = load_credentials(needed)
    except MissingCredentials as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.mode == "agent":
        from src.agent import build_agent
        graph, _ = build_agent(creds[LLM_API_KEY_NAME], creds["PINECONE_API_KEY"],
                               index_name=index_name, k=k, fetch_k=fetch_k, rerank=rerank)
        rows = run_agent(records, graph, pause=args.sleep)
    else:
        from langchain_pinecone import PineconeVectorStore
        store = PineconeVectorStore(index_name=index_name, embedding=get_embeddings(),
                                    pinecone_api_key=creds["PINECONE_API_KEY"])
        rows = run_retrieval(records, store, k, fetch_k, rerank)

    summary = report(rows, args.mode)
    summary["config"] = {"index": index_name, "k": k, "fetch_k": fetch_k,
                         "rerank": rerank, "golden_set": str(args.golden.name),
                         "questions": len(records)}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.tag}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwritten to eval/results/{out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
