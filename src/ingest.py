"""Build the Pinecone index from the source legal documents.

This is the missing half of the RAG system: without it a clone of this repo
cannot reproduce the corpus, and the chunking/embedding decisions that
actually determine retrieval quality live nowhere anyone can inspect them.

Ingestion is also the first guardrail. The source CSVs contain rows whose
declared section number disagrees with the number written inside their own
text; indexing those would serve one section's law under another section's
citation, which nothing downstream can detect. Such conflicts abort the run
unless an explicit --on-conflict policy is given.

Usage
-----
    # Validate and chunk only - no API keys, no cost.
    python -m src.ingest --dry-run \
        --source constitution=data/Indian-constitution \
        --source bns=data/BNS

    # Real run (after reviewing any reported conflicts).
    python -m src.ingest --on-conflict trust-text \
        --source constitution=data/Indian-constitution \
        --source bns=data/BNS

Chunk IDs are deterministic (``constitution-art-21-c0``), so re-running an
ingest overwrites rather than duplicates. That also makes them usable as
ground-truth labels in the evaluation harness.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.chunking import Chunk, LegalUnit, chunk_units
from src.config import (
    EMBEDDING_DIM,
    EMBEDDING_METRIC,
    EMBEDDING_MODEL,
    IngestManifest,
    MissingCredentials,
    PINECONE_CLOUD,
    PINECONE_INDEX_NAME,
    PINECONE_REGION,
    SOURCES,
    get_embeddings,
    load_credentials,
)
from src.loaders import LoadReport, load_source

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CHUNK_DIR = DATA_DIR / "chunks"
MANIFEST_PATH = DATA_DIR / "ingest_manifest.json"


# --- Conflict handling ------------------------------------------------------


def resolve_conflicts(units: list[LegalUnit], report: LoadReport, policy: str) -> list[LegalUnit]:
    """Apply the chosen policy to rows whose id and text disagree.

    'trust-text' renumbers a unit to the section its own text claims. For the
    transposed pair in the BNS export this is a permutation, so the corpus stays
    complete; a resulting duplicate would mean the policy is wrong for this data
    and is raised as a hard error.
    """
    if not report.conflicts:
        return units

    if policy == "abort":
        print("\n" + "=" * 74, file=sys.stderr)
        print("INGEST ABORTED: source rows disagree with their own text.", file=sys.stderr)
        print("=" * 74, file=sys.stderr)
        for id_number, text_number in report.conflicts:
            print(
                f"  row id 'Section {id_number}' contains text prefixed 'Section {text_number}'",
                file=sys.stderr,
            )
        print(
            "\nVerify these against an authoritative copy of the BNS, then re-run with\n"
            "  --on-conflict trust-text   (the number written in the text wins)\n"
            "  --on-conflict trust-id     (the CSV's section_id column wins)\n"
            "  --on-conflict skip         (drop the affected rows entirely)\n",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if policy == "trust-id":
        print(f"    --on-conflict trust-id: keeping section_id for {len(report.conflicts)} row(s)")
        return units

    conflicted = {id_number: text_number for id_number, text_number in report.conflicts}

    if policy == "skip":
        kept = [u for u in units if u.number not in conflicted]
        print(f"    --on-conflict skip: dropped {len(units) - len(kept)} conflicting row(s)")
        return kept

    # trust-text. A claimed number outside the corpus's own numbering range is a
    # typo in the text ("Section 1256" in a 358-section statute), not a genuine
    # disagreement about identity - so it is rejected rather than applied.
    def numeric(value: str) -> int:
        match = re.match(r"(\d+)", value)
        return int(match.group(1)) if match else -1

    observed = [numeric(u.number) for u in units if numeric(u.number) >= 0]
    low, high = min(observed), max(observed)

    renumbered: list[LegalUnit] = []
    for unit in units:
        if unit.number in conflicted:
            new_number = conflicted[unit.number]
            if not (low <= numeric(new_number) <= high):
                print(
                    f"    --on-conflict trust-text: REJECTED {unit.number} -> {new_number} "
                    f"(outside the corpus range {low}-{high}; treating the text as a typo "
                    f"and keeping the row's id)"
                )
            else:
                print(f"    --on-conflict trust-text: {unit.number} -> {new_number}")
                unit = LegalUnit(
                    number=new_number,
                    title=unit.title,
                    body=unit.body,
                    division=unit.division,
                    source_key=unit.source_key,
                )
        renumbered.append(unit)

    numbers = [u.number for u in renumbered]
    duplicates = {n for n in numbers if numbers.count(n) > 1}
    if duplicates:
        raise SystemExit(
            f"ERROR: --on-conflict trust-text produced duplicate units: {sorted(duplicates)}.\n"
            "The text-prefix numbers are not a clean permutation of the ids, so this "
            "policy is wrong for this data. Inspect the rows and fix the CSV."
        )
    return renumbered


# --- Pipeline ---------------------------------------------------------------


def print_report(report: LoadReport, verbose: bool) -> None:
    print(report.summary())
    shown = report.issues if verbose else report.errors + report.warnings[:5]
    for issue in shown:
        print(f"      {issue}")
    hidden = len(report.issues) - len(shown)
    if hidden > 0:
        print(f"      ... {hidden} more issue(s); re-run with --verbose to see them")


def load_and_chunk(source_key: str, target: Path, policy: str, verbose: bool
                   ) -> tuple[list[Chunk], LoadReport]:
    if source_key not in SOURCES:
        raise SystemExit(f"Unknown source {source_key!r}. Known: {', '.join(SOURCES)}")
    spec = SOURCES[source_key]
    print(f"\n[{source_key}] {spec.display_name}")

    units, report = load_source(spec, target)
    print_report(report, verbose)

    blocking = [i for i in report.errors if i.code != "id-conflict"]
    if blocking:
        raise SystemExit(
            f"\nERROR: {len(blocking)} unrecoverable problem(s) in {source_key}. Fix the source data."
        )

    units = resolve_conflicts(units, report, policy)
    if not units:
        raise SystemExit(f"No units loaded for {source_key}.")

    chunks = chunk_units(units, spec)
    split_units = len({c.metadata["unit_number"] for c in chunks if c.metadata["n_chunks"] > 1})
    print(f"    {len(units)} {spec.unit_type}s -> {len(chunks)} chunks "
          f"({split_units} oversized {spec.unit_type}s were split)")
    return chunks, report


def write_chunk_dump(source_key: str, chunks: list[Chunk]) -> Path:
    """Persist chunks as JSONL.

    The evaluation harness samples these to build the golden question set, so
    it needs the exact text and IDs that went into the index.
    """
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    out = CHUNK_DIR / f"{source_key}.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(
                json.dumps({"chunk_id": chunk.chunk_id, "text": chunk.text, **chunk.metadata},
                           ensure_ascii=False) + "\n"
            )
    print(f"    chunks written to {out.relative_to(REPO_ROOT)}")
    return out


def ensure_index(pinecone_api_key: str, index_name: str, recreate: bool):
    from pinecone import Pinecone, ServerlessSpec

    client = Pinecone(api_key=pinecone_api_key)
    existing = {i["name"] for i in client.list_indexes()}

    if recreate and index_name in existing:
        print(f"\n--recreate: deleting existing index {index_name!r}")
        client.delete_index(index_name)
        existing.discard(index_name)
        time.sleep(5)

    if index_name not in existing:
        print(f"\nCreating index {index_name!r} (dim={EMBEDDING_DIM}, "
              f"metric={EMBEDDING_METRIC}, {PINECONE_CLOUD}/{PINECONE_REGION})")
        client.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric=EMBEDDING_METRIC,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        while not client.describe_index(index_name).status.get("ready", False):
            print("    waiting for index to become ready...")
            time.sleep(3)
    else:
        description = client.describe_index(index_name)
        if description.dimension != EMBEDDING_DIM:
            raise SystemExit(
                f"Index {index_name!r} has dimension {description.dimension}, but "
                f"{EMBEDDING_MODEL} produces {EMBEDDING_DIM}. Re-run with --recreate."
            )
        print(f"\nUsing existing index {index_name!r}")

    return client.Index(index_name)


def upsert(index, chunks: list[Chunk], embeddings, batch_size: int) -> int:
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embeddings.embed_documents([c.text for c in batch])
        index.upsert(vectors=[
            {
                "id": chunk.chunk_id,
                "values": vector,
                # PineconeVectorStore reads page_content from "text".
                "metadata": {**chunk.metadata, "text": chunk.text},
            }
            for chunk, vector in zip(batch, vectors)
        ])
        total += len(batch)
        print(f"    upserted {total}/{len(chunks)}", end="\r", flush=True)
    print()
    return total


# --- CLI --------------------------------------------------------------------


def parse_source_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"--source expects KEY=PATH (e.g. bns=data/BNS), got {value!r}"
        )
    key, raw_path = value.split("=", 1)
    return key.strip(), Path(raw_path.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, chunk and index Indian legal documents into Pinecone.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", action="append", required=True, type=parse_source_arg,
                        metavar="KEY=PATH",
                        help=f"Source file or directory. KEY is one of: {', '.join(SOURCES)}. Repeatable.")
    parser.add_argument("--on-conflict", choices=("abort", "trust-text", "trust-id", "skip"),
                        default="abort",
                        help="What to do when a row's id disagrees with its own text (default: abort).")
    parser.add_argument("--index-name", default=PINECONE_INDEX_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and chunk to data/chunks/ without embedding or upserting.")
    parser.add_argument("--recreate", action="store_true",
                        help="Delete the index before ingesting. Destructive.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only index the first N chunks per source (smoke tests).")
    parser.add_argument("--verbose", action="store_true", help="Show every validation issue.")
    args = parser.parse_args(argv)

    all_chunks: list[Chunk] = []
    counts: dict[str, int] = {}
    validation: dict[str, dict] = {}

    for key, target in args.source:
        chunks, report = load_and_chunk(key, target, args.on_conflict, args.verbose)
        if args.limit:
            chunks = chunks[: args.limit]
            print(f"    --limit {args.limit}: keeping {len(chunks)} chunks")
        write_chunk_dump(key, chunks)
        counts[key] = len(chunks)
        validation[key] = {
            "rows_read": report.rows_read,
            "units": report.units,
            "titles_extracted": report.titled,
            "errors": len(report.errors),
            "warnings": len(report.warnings),
            "id_conflicts": [f"{a}->{b}" for a, b in report.conflicts],
            "conflict_policy": args.on_conflict,
        }
        all_chunks.extend(chunks)

    print(f"\nTotal: {len(all_chunks)} chunks across {len(counts)} source(s)")

    if args.dry_run:
        print("\n--dry-run: nothing embedded or upserted.")
        print(f"Inspect the chunks in {CHUNK_DIR.relative_to(REPO_ROOT)}/ before a real run.")
        return 0

    try:
        creds = load_credentials(("PINECONE_API_KEY",))
    except MissingCredentials as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nLoading embedding model {EMBEDDING_MODEL} (first run downloads ~130MB)...")
    embeddings = get_embeddings()

    index = ensure_index(creds["PINECONE_API_KEY"], args.index_name, args.recreate)
    print(f"\nEmbedding and upserting {len(all_chunks)} chunks...")
    total = upsert(index, all_chunks, embeddings, args.batch_size)

    manifest = IngestManifest(
        index_name=args.index_name,
        counts={**counts, "total": total},
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    payload = manifest.to_dict()
    payload["validation"] = validation
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone. Manifest written to {MANIFEST_PATH.relative_to(REPO_ROOT)}")

    stats = index.describe_index_stats()
    print(f"Index now reports {stats.get('total_vector_count', '?')} vectors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
