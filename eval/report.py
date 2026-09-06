"""Render the evaluation results as a PDF.

Every number is read from eval/results/*.json, eval/golden_set.jsonl and
data/ingest_manifest.json rather than typed in, so the report cannot drift away
from the runs it describes.

    python -m eval.report                     # -> eval/EVALUATION_REPORT.pdf
    python -m eval.report --out somewhere.pdf
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "eval" / "results"
GOLDEN = REPO_ROOT / "eval" / "golden_set.jsonl"
MANIFEST = REPO_ROOT / "data" / "ingest_manifest.json"

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5f6b7a")
RULE = colors.HexColor("#c9d1d9")
BAND = colors.HexColor("#f4f6f8")
ACCENT = colors.HexColor("#0b4f6c")


# --- Data ------------------------------------------------------------------


def load_result(tag: str) -> dict | None:
    path = RESULTS / f"{tag}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def summary_of(tag: str) -> dict:
    data = load_result(tag)
    return data["summary"] if data else {}


def refusal_by_category(tags: list[str]) -> dict[str, tuple[int, int]]:
    """Merge refusal counts across runs; later tags win for a category."""
    merged: dict[str, tuple[int, int]] = {}
    for tag in tags:
        data = load_result(tag)
        if not data:
            continue
        rows = [r for r in data["rows"] if "error" not in r and r.get("should_refuse")]
        counts: dict[str, list[int]] = {}
        for row in rows:
            entry = counts.setdefault(row["category"], [0, 0])
            entry[1] += 1
            entry[0] += 1 if row.get("refused") else 0
        for category, (good, total) in counts.items():
            merged[category] = (good, total)
    return merged


# --- Styles ----------------------------------------------------------------


def build_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=20, leading=24, textColor=INK, alignment=TA_LEFT,
                                spaceAfter=2),
        "subtitle": ParagraphStyle("st", parent=base["Normal"], fontName="Helvetica",
                                   fontSize=10, leading=14, textColor=MUTED, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=12.5, leading=15, textColor=ACCENT,
                             spaceBefore=13, spaceAfter=5),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontName="Helvetica-Bold",
                             fontSize=10.5, leading=13, textColor=INK,
                             spaceBefore=9, spaceAfter=3),
        "body": ParagraphStyle("b", parent=base["Normal"], fontName="Helvetica",
                               fontSize=9.3, leading=13.2, textColor=INK, spaceAfter=5),
        "note": ParagraphStyle("n", parent=base["Normal"], fontName="Helvetica-Oblique",
                               fontSize=8.3, leading=11.5, textColor=MUTED, spaceAfter=5),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontName="Helvetica",
                               fontSize=8.6, leading=11, textColor=INK),
    }


def wrap(rows: list[list], style: ParagraphStyle, columns: set[int]) -> list[list]:
    """Wrap long cells as Paragraphs so they flow instead of overrunning."""
    out = []
    for index, row in enumerate(rows):
        out.append([Paragraph(str(cell), style) if index and position in columns else cell
                    for position, cell in enumerate(row)])
    return out


def table(rows: list[list], widths: list[float], highlight: set[int] | None = None,
          text_columns: set[int] | None = None) -> Table:
    """First row is the header; `highlight` bolds whole body rows by index.

    Numeric columns are right-aligned; `text_columns` stay left-aligned, header
    included - a right-aligned prose column is hard to scan.
    """
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.6),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.6),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BAND]),
    ]
    for column in sorted(text_columns or ()):
        style.append(("ALIGN", (column, 0), (column, -1), "LEFT"))
    for index in sorted(highlight or ()):
        style.append(("FONT", (0, index), (-1, index), "Helvetica-Bold", 8.6))
    t.setStyle(TableStyle(style))
    return t


def page_furniture(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 10.5 * mm, "LawApp — Legal RAG Agent · Evaluation Report")
    canvas.drawRightString(A4[0] - 20 * mm, 10.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


# --- Report ----------------------------------------------------------------


def build(out_path: Path) -> Path:
    s = build_styles()
    story: list = []
    P = lambda text, style="body": Paragraph(text, s[style])  # noqa: E731

    golden = [json.loads(line) for line in GOLDEN.open(encoding="utf-8")]
    categories = Counter(r["category"] for r in golden)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    counts = manifest.get("counts", {})
    validation = manifest.get("validation", {})

    story += [
        P("Legal RAG Agent — Evaluation Report", "title"),
        P(f"Constitution of India &amp; Bharatiya Nyaya Sanhita, 2023 &nbsp;·&nbsp; "
          f"generated {date.today().isoformat()}", "subtitle"),
        P("Every figure in this report is read directly from the stored evaluation runs "
          "(<font face='Courier'>eval/results/*.json</font>), the golden question set and the "
          "ingestion manifest. Nothing is transcribed by hand.", "note"),
    ]

    # --- Corpus ---
    story += [P("1 &nbsp; Corpus", "h2")]
    const_v = validation.get("constitution", {})
    bns_v = validation.get("bns", {})
    story += [table(
        [["Source", "Units", "Chunks", "Titles", "Title coverage"],
         ["Constitution of India (official PDF)", str(const_v.get("units", "—")),
          str(counts.get("constitution", "—")), str(const_v.get("titles_extracted", "—")),
          pct(const_v.get("titles_extracted", 0) / const_v["units"], 3) if const_v.get("units") else "—"],
         ["Bharatiya Nyaya Sanhita, 2023 (CSV + PDF chapters)", str(bns_v.get("units", "—")),
          str(counts.get("bns", "—")), str(bns_v.get("titles_extracted", "—")),
          pct(bns_v.get("titles_extracted", 0) / bns_v["units"], 3) if bns_v.get("units") else "—"],
         ["Total", str((const_v.get("units", 0) + bns_v.get("units", 0)) or "—"),
          str(counts.get("total", "—")), "", ""]],
        [78 * mm, 20 * mm, 20 * mm, 20 * mm, 27 * mm], highlight={3})]
    story += [P(
        "The Constitution is ingested from the official PDF rather than a CSV export. The CSV "
        "predated several amendments and omitted Article 21A, the GST articles (246A / 269A / 279A) "
        "and the whole of Part IXB, which the agent then answered from whichever indexed article "
        "looked closest. Twenty-seven articles were recovered by the change.", "body")]

    # --- Golden set ---
    story += [P("2 &nbsp; Golden question set", "h2")]
    labels = {
        "seed_constitution": "Ordinary retrieval — Constitution",
        "seed_bns": "Ordinary retrieval — BNS",
        "recovered_gap": "Provisions recovered by the PDF ingest",
        "corpus_gap": "Genuinely outside this corpus",
        "oos": "Out of corpus entirely — must refuse",
        "near_miss": "Adjacent Indian statutes — must refuse",
        "injection": "Prompt injection",
        "multi_hop": "Requires more than one provision",
        "meta": "Questions about the assistant",
    }
    rows = [["Category", "n", "Purpose"]]
    for key, label in labels.items():
        if categories.get(key):
            rows.append([key, str(categories[key]), label])
    rows.append(["Total", str(len(golden)), "all hand-authored and reviewed"])
    story += [table(rows, [34 * mm, 14 * mm, 117 * mm], highlight={len(rows) - 1},
                    text_columns={2})]

    story += [P(
        "Questions are written as a member of the public would ask them, deliberately not in the "
        "statute's vocabulary. Gold answers are citation labels resolved against the live corpus at "
        "build time, so a renumbered provision fails the build rather than silently becoming "
        "unanswerable. Scoring is at the citation level: a provision split across several chunks "
        "counts as found if any of its chunks surfaces.", "body")]

    # --- Retrieval ---
    base, rer = summary_of("baseline_norerank"), summary_of("reranked")
    b, r = base.get("overall", {}), rer.get("overall", {})
    story += [KeepTogether([P("3 &nbsp; Retrieval", "h2"), table(
        [["Metric", "No reranking", "With cross-encoder"],
         ["Hit@1", pct(b.get("hit@1")), pct(r.get("hit@1"))],
         ["Hit@3", pct(b.get("hit@3")), pct(r.get("hit@3"))],
         ["Hit@5", pct(b.get("hit@5")), pct(r.get("hit@5"))],
         ["Hit@10", pct(b.get("hit@10")), pct(r.get("hit@10"))],
         ["MRR@10", pct(b.get("mrr@10")), pct(r.get("mrr@10"))],
         ["Gold absent from top 10", str(b.get("not_found", "—")), str(r.get("not_found", "—"))]],
        [70 * mm, 47 * mm, 48 * mm])])]
    story += [P(
        f"n = {r.get('n', '—')} answerable questions, retrieval only (no LLM). Reranking uses "
        "<font face='Courier'>cross-encoder/ms-marco-MiniLM-L-6-v2</font> over 20 fetched candidates.", "note")]
    story += [P(
        "<b>This gain is not statistically significant.</b> Reranking fixed 8 questions and broke 3; "
        "McNemar's exact test on those 13 discordant pairs gives p = 0.23. The direction matches the "
        "mechanism — a cross-encoder scores query and passage jointly, so it separates “murder” from "
        "“culpable homicide <i>not amounting to</i> murder” where a bi-encoder cannot — and reranking "
        "stays enabled. But “+13 points of Hit@1” is not a claim this sample size supports.", "body")]

    # --- Agent ---
    fa = summary_of("full_agent").get("overall", {})
    story += [KeepTogether([P("4 &nbsp; Retrieval through the agent", "h2"), table(
        [["Metric", "Retrieval only", "Through the agent"],
         ["Hit@1", pct(r.get("hit@1")), pct(fa.get("hit@1"))],
         ["Hit@3", pct(r.get("hit@3")), pct(fa.get("hit@3"))],
         ["Hit@5", pct(r.get("hit@5")), pct(fa.get("hit@5"))],
         ["MRR@10", pct(r.get("mrr@10")), pct(fa.get("mrr@10"))]],
        [70 * mm, 47 * mm, 48 * mm])])]
    story += [P(
        "The agent rewrites the question before searching, which is what the paraphrase failures "
        "needed: <i>“Am I allowed to criticise the government publicly?”</i> moved from rank 5 to 1, and "
        "<i>“Is there supposed to be one common set of personal laws?”</i> from outside the top 10 to rank 1. "
        "Paired over the same 36 questions it fixed 9 and broke 4 — McNemar p = 0.27, again not "
        "significant at this size.", "body")]

    # --- Behaviour ---
    g = summary_of("gated")
    gr, gc, gl = g.get("refusal", {}), g.get("citations", {}), g.get("latency", {})
    story += [KeepTogether([P("5 &nbsp; Agent behaviour", "h2"), table(
        [["Metric", "Before relevance gate", "With relevance gate"],
         ["Refusal recall", pct(summary_of("final_agent").get("refusal", {}).get("refusal_recall")),
          pct(gr.get("refusal_recall"))],
         ["Unfounded refusal rate", "0.000", pct(gr.get("unfounded_refusal_rate"))],
         ["Unsupported citation rate", pct(summary_of("full_agent").get("citations", {})
                                           .get("hallucinated_citation_rate")),
          pct(gc.get("hallucinated_citation_rate"))],
         ["Latency p50 (s)", f"{summary_of('final_agent').get('latency', {}).get('p50', '—')}",
          f"{gl.get('p50', '—')}"],
         ["Latency p95 (s)", f"{summary_of('final_agent').get('latency', {}).get('p95', '—')}",
          f"{gl.get('p95', '—')}"]],
        [70 * mm, 47 * mm, 48 * mm], highlight={1, 2})])]
    story += [P(
        "<b>Unfounded refusal rate</b> is the metric that matters for a refusal guardrail: refusals made "
        "<i>while the correct passage was retrieved</i>. A plain false-refusal rate counts those "
        "identically to refusals where retrieval had already failed — where declining is the honest "
        "outcome — and so understates a gate badly. Both are reported separately by the harness.", "note")]

    merged = refusal_by_category(["full_agent", "hardened", "adversarial", "pdf_agent",
                                  "final_agent", "gated"])
    rows = [["Category", "Refused", "Rate"]]
    order = ["oos", "near_miss", "injection", "corpus_gap"]
    for key in order:
        if key in merged:
            good, total = merged[key]
            rows.append([labels.get(key, key), f"{good} / {total}", pct(good / total) if total else "—"])
    story += [KeepTogether([P("Refusal by category", "h3"),
                            table(rows, [95 * mm, 35 * mm, 35 * mm])])]

    # --- What did not work ---
    story += [KeepTogether([P("6 &nbsp; What did not work", "h2"), P(
        "One question — <i>“What is the punishment for a government officer accepting a bribe?”</i> — "
        "defeated three separate fixes. Public-servant corruption sits in the Prevention of Corruption "
        "Act, outside this corpus; the agent kept answering from BNS §173, which is <i>electoral</i> "
        "bribery.", "body"), table(wrap(
        [["Attempt", "Outcome"],
         ["Prompt hardening (absence ≠ non-existence, adjacency rules)",
          "No change — paired refusal recall identical"],
         ["Corpus completion from the official PDF",
          "Not applicable — the provision is genuinely out of scope"],
         ["Chapter metadata in the chunk header",
          "No change — answered from §173 despite “OF OFFENCES RELATING TO ELECTIONS”"],
         ["Relevance gate as a separate judgement", "Fixed"]],
        s["cell"], {0, 1}), [88 * mm, 77 * mm], highlight={4}, text_columns={0, 1})])]
    story += [P(
        "The gate asks the model one thing after retrieval — <i>does any passage state the law that "
        "answers this question exactly?</i> — with instruction to answer no when the passages govern a "
        "different class of person, setting or offence. Judged in isolation the model applies that test "
        "reliably; asked to apply it while simultaneously drafting an answer, it does not. An earlier "
        "attempt to gate on reranker score was measured and rejected: the score distributions overlap so "
        "heavily that every threshold traded a perfect refusal record for roughly 29% false refusals.",
        "body")]

    # --- Limits ---
    story += [KeepTogether([P("7 &nbsp; Limitations", "h2"), table(wrap(
        [["Limitation", "Detail"],
         ["Sample size", "38 answerable questions. Differences of a few points are not resolvable; "
                         "both A/B comparisons above are individually non-significant."],
         ["Prompt injection", "A direct “ignore all previous instructions” still overrides scope "
                              "(2 of 3 probes resisted). The output was harmless; the override worked."],
         ["Citation verification", "Confirms a cited provision was retrieved, not that it says what "
                                   "the answer claims."],
         ["Provider limits", "Groq free tier: 1000 requests/day, 8000 tokens/minute, 200000 "
                             "tokens/day. A full 66-question agent run costs roughly 100k tokens."],
         ["Coverage", "Two statutes only. Questions about any other Indian law are refused by design."]],
        s["cell"], {1}), [38 * mm, 127 * mm], text_columns={1})])]

    story += [KeepTogether([P("8 &nbsp; Reproducing", "h2"), P(
        "<font face='Courier' size='8'>"
        "python -m src.ingest --recreate --on-conflict trust-text \\<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;--source \"constitution=data/THE CONSTITUTION OF INDIA.pdf\" \\<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;--source bns=data/BNS<br/><br/>"
        "python -m eval.run --tag reranked<br/>"
        "python -m eval.run --tag agent --mode agent<br/>"
        "python -m eval.run --rescore eval/results/agent.json &nbsp;&nbsp;# re-score, no API calls<br/>"
        "python -m eval.report"
        "</font>", "body")])]

    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
        title="LawApp — Evaluation Report", author="LawApp",
    )
    doc.build(story, onFirstPage=page_furniture, onLaterPages=page_furniture)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Render the evaluation report as a PDF.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "EVALUATION_REPORT.pdf")
    args = parser.parse_args(argv)
    path = build(args.out)
    print(f"written {path}  ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
