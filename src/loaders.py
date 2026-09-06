"""Load legal source documents into normalised LegalUnits, and validate them.

The CSV exports of the Constitution and the BNS are already at Article/Section
granularity, so no boundary parsing is needed for them - but they carry real
defects that would silently corrupt retrieval if indexed as-is:

  * one BNS row is spread across 18 CSV columns, with the trailing column a
    duplicate of the first column's tail;
  * four BNS rows disagree with the section number embedded in their own text,
    including a pair that appear transposed;
  * every BNS text redundantly repeats its own id, in seven spacing variants;
  * Constitution titles are newline-separated in 267 rows and run straight into
    the body in the other 187.

Serving one section's text under another section's number is the worst failure
this system can produce - citation verification cannot catch it, because the
label and the chunk agree with each other. So loading is a validation gate:
conflicts abort the ingest by default rather than being quietly resolved.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import json

from src.chunking import LegalUnit, clean_text, parse_units
from src.config import SourceSpec

csv.field_size_limit(min(sys.maxsize, 10**7))

# --- Normalisation ----------------------------------------------------------

# "Section 303 of BNS :", "Sector 231 of BNS:", "Section  57of BNS : "
_BNS_PREFIX_RE = re.compile(
    r"^\s*(?:Section|Sector)\s*(\d+[A-Z]*)\s*of\s*BNS\s*:?\s*", re.IGNORECASE
)
_BNS_ID_RE = re.compile(r"^\s*(?:Section|Sector)\s*(\d+[A-Z]*)\s*of\s*BNS\s*$", re.IGNORECASE)
_CONST_ID_RE = re.compile(
    r"^\s*Article\s*(\d+[A-Z]*)\s*of\s*Indian\s*Constitution\s*$", re.IGNORECASE
)

# Where a marginal-note title ends and operative text begins. Used only for
# Constitution rows that have no newline or colon to split on.
_OPERATIVE_CUE_RE = re.compile(
    r"\b(?:"
    r"No person|No citizen|No State|No child|Notwithstanding|Whoever|"
    r"The State shall|The State may|The Union|The President of India shall|"
    r"Parliament may|Parliament shall|All citizens|All laws|Every citizen|"
    r"Every person|Every Governor|Every Legislative|Every Vice|Every |"
    r"A person|Any person|Any property|Nothing in|Subject to|Subject as|"
    r"There shall be|Provided that|It shall be|Where a|Until |"
    r"The provisions of this|The superintendence|The Legislature of|"
    r"In this Part|In this Chapter|In this Constitution|"
    r"Rep by|Repealed by|Omitted by"
    r")\b"
)
_SUBSECTION_CUE_RE = re.compile(r"\(\s*(?:1|a|i)\s*\)")

# A candidate ending in a dangling function word is a run-on, not a title:
# "Qualification for membership of Parliament A person shall not be qualified to"
_DANGLING_TAIL_RE = re.compile(
    r"\b(?:to|the|a|an|of|in|on|by|for|that|be|as|and|or|with|from|under|"
    r"shall|may|not|is|are|was|were|such|any|all|his|her|their|its)$",
    re.IGNORECASE,
)
# Titles derived from a cue are held to a tighter length than explicit ones.
MAX_CUE_TITLE_CHARS = 100

_MODAL_RE = re.compile(r"\\b(?:shall|may)\\b")
# Where the operative clause starts when it runs straight on from the marginal
# note: a capital-initial determiner following a lowercase word.
_CAPITALISED_RE = re.compile(
    r"(?<=[a-z] )(?:The|A|An|It|Every|No|Any|All|Such|This|These|Where|When|"
    r"Subject|Notwithstanding|Provided|Parliament|Nothing|Until)\b"
)

MAX_TITLE_CHARS = 150
MIN_TITLE_CHARS = 8


def normalise_whitespace(text: str) -> str:
    """Collapse CRLF and runs of spaces without destroying paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _refine_title(candidate: str) -> str | None:
    """Trim operative text that ran into a coarse title candidate.

    Two signals, in order of confidence: an explicit operative cue, then the
    start of the sentence containing the first "shall"/"may" - located by
    walking back to the last capital-initial word that follows a lowercase
    one, which is where the operative clause begins in these texts.
    """
    for pattern in (_OPERATIVE_CUE_RE, _SUBSECTION_CUE_RE):
        for match in pattern.finditer(candidate):
            if match.start() < MIN_TITLE_CHARS:
                continue
            return candidate[: match.start()].strip(" .,:;—–-")

    modal = _MODAL_RE.search(candidate)
    if modal:
        clause = None
        for word in _CAPITALISED_RE.finditer(candidate[: modal.start()]):
            if word.start() >= MIN_TITLE_CHARS:
                clause = word.start()
        if clause is not None:
            return candidate[:clause].strip(" .,:;—–-")
        return None  # modal with no clause start -> candidate is operative text
    return candidate


def _acceptable_title(candidate: str) -> bool:
    if not candidate or not (MIN_TITLE_CHARS <= len(candidate) <= MAX_TITLE_CHARS):
        return False
    if _DANGLING_TAIL_RE.search(candidate):
        return False
    if candidate[0].islower():
        return False
    return True


def split_title(body: str) -> tuple[str, str]:
    """Separate a marginal-note title from operative text.

    Coarse split (newline, then colon, then operative cue), then refine, then
    validate. If nothing survives validation we return no title rather than
    guessing - a wrong title is worse than a missing one, and the extraction
    rate is reported as an ingest metric.
    """
    body = body.strip()
    if not body:
        return "", ""

    head = body[:300]
    candidates: list[str] = []

    if "\n" in head:
        candidates.append(body.partition("\n")[0].strip())

    colon = head.find(":")
    if MIN_TITLE_CHARS <= colon <= MAX_TITLE_CHARS:
        candidates.append(body[:colon].strip())

    candidates.append(head)  # cue-only path, handled by _refine_title

    for candidate in candidates:
        refined = _refine_title(candidate)
        if refined is None:
            continue
        if not _acceptable_title(refined):
            continue
        remainder = body[len(refined):].lstrip(" .,:;—–-\n").strip()
        if remainder:
            return refined, remainder

    return "", body


# --- Validation -------------------------------------------------------------


@dataclass
class Issue:
    level: str  # "error" | "warning"
    code: str
    unit: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.level.upper():7}] {self.code:18} {self.unit:18} {self.detail}"


TITLES_DIR = Path(__file__).resolve().parent.parent / "data" / "titles"
CHAPTERS_PATH = TITLES_DIR / "bns_chapters.json"


def load_chapter_map() -> dict[str, str]:
    """Section-to-chapter mapping harvested from the BNS PDF.

    The CSV export has no chapter information, which leaves every section
    topically bare: "Section 173: Punishment for bribery" reads the same whether
    it sits in the elections chapter or the public-servants one. Carrying the
    chapter into the chunk header gives both retrieval and the model the context
    that tells them apart.
    """
    if not CHAPTERS_PATH.exists():
        return {}
    try:
        return {str(k): v for k, v in json.loads(CHAPTERS_PATH.read_text(encoding="utf-8")).items()}
    except Exception:
        return {}


def load_title_overrides(source_key: str) -> dict[str, str]:
    """Authoritative titles harvested from the official statute PDFs.

    Produced by src/pdf_titles.py. These outrank anything parsed out of the CSV
    body text, which is a heuristic split and occasionally runs a title into the
    operative sentence.
    """
    path = TITLES_DIR / f"{source_key}.json"
    if not path.exists():
        return {}
    try:
        return {str(k).upper(): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    except Exception:
        return {}


def apply_titles(units: list[LegalUnit], source_key: str, report: "LoadReport") -> list[LegalUnit]:
    """Overlay PDF titles onto loaded units, keeping any parsed title as fallback."""
    overrides = load_title_overrides(source_key)
    if not overrides:
        report.add("warning", "no-title-file", source_key,
                   f"data/titles/{source_key}.json not found - run src/pdf_titles.py to build it")
        return units

    from_pdf = from_csv = 0
    updated: list[LegalUnit] = []
    for unit in units:
        title = overrides.get(unit.number.upper())
        if title:
            from_pdf += 1
            unit = LegalUnit(number=unit.number, title=title, body=unit.body,
                             division=unit.division, source_key=unit.source_key)
        elif unit.title:
            from_csv += 1
        updated.append(unit)

    report.titled = from_pdf + from_csv
    report.title_sources = {"pdf": from_pdf, "csv_parsed": from_csv,
                            "none": len(units) - from_pdf - from_csv}
    return updated


@dataclass
class LoadReport:
    source: str
    rows_read: int = 0
    units: int = 0
    issues: list[Issue] = field(default_factory=list)
    titled: int = 0
    title_sources: dict = field(default_factory=dict)
    conflicts: list[tuple[str, str]] = field(default_factory=list)  # (id_num, text_num)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    def add(self, level: str, code: str, unit: str, detail: str) -> None:
        self.issues.append(Issue(level, code, unit, detail))

    def summary(self) -> str:
        rate = (100 * self.titled / self.units) if self.units else 0
        provenance = ""
        if self.title_sources:
            provenance = (f" [pdf={self.title_sources.get('pdf', 0)} "
                          f"csv={self.title_sources.get('csv_parsed', 0)}]")
        return (
            f"    rows={self.rows_read} units={self.units} "
            f"titles={self.titled}/{self.units} ({rate:.0f}%){provenance} "
            f"errors={len(self.errors)} warnings={len(self.warnings)}"
        )


def _read_csv_rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return [row for row in csv.reader(handle) if row and any(c.strip() for c in row)]


def _merge_extra_columns(row: list[str], report: LoadReport, unit_id: str) -> str:
    """Handle rows spread across ragged trailing columns.

    A trailing field that merely repeats text already present is dropped; one
    carrying genuinely new content is appended and flagged.
    """
    text = row[1] if len(row) > 1 else ""
    for extra in row[2:]:
        extra = extra.strip()
        if not extra:
            continue
        if extra in text or extra[: min(len(extra), 120)] in text:
            report.add("warning", "duplicate-column", unit_id,
                       f"dropped {len(extra)} duplicated chars from a trailing column")
        else:
            report.add("warning", "merged-column", unit_id,
                       f"appended {len(extra)} chars from a trailing column")
            text = f"{text} {extra}"
    return text


# --- Source loaders ---------------------------------------------------------


def load_constitution_csv(paths: list[Path], spec: SourceSpec) -> tuple[list[LegalUnit], LoadReport]:
    report = LoadReport(source=spec.key)
    units: list[LegalUnit] = []
    seen: set[str] = set()

    for path in paths:
        rows = _read_csv_rows(path)
        if rows and rows[0][0].strip().lower() == "article_id":
            rows = rows[1:]
        report.rows_read += len(rows)

        for row in rows:
            raw_id = row[0].strip()
            match = _CONST_ID_RE.match(raw_id)
            if not match:
                report.add("error", "bad-id", raw_id[:24], "does not match 'Article N of Indian Constitution'")
                continue
            number = match.group(1).upper()

            text = normalise_whitespace(_merge_extra_columns(row, report, f"Article {number}"))
            if not text:
                report.add("error", "empty-body", f"Article {number}", "no text")
                continue
            if number in seen:
                report.add("error", "duplicate-unit", f"Article {number}", f"already loaded (from {path.name})")
                continue
            seen.add(number)

            title, body = split_title(text)
            if title:
                report.titled += 1
            units.append(LegalUnit(number=number, title=title, body=body or text,
                                   division="", source_key=spec.key))

    report.units = len(units)
    return units, report


def load_bns_csv(paths: list[Path], spec: SourceSpec) -> tuple[list[LegalUnit], LoadReport]:
    report = LoadReport(source=spec.key)
    units: list[LegalUnit] = []
    seen: set[str] = set()
    chapters = load_chapter_map()
    if not chapters:
        report.add("warning", "no-chapter-map", spec.key,
                   "data/titles/bns_chapters.json not found - run src/pdf_titles.py --mode chapters")

    for path in sorted(paths, key=lambda p: p.name):
        rows = _read_csv_rows(path)
        if rows and rows[0][0].strip().lower() == "section_id":
            rows = rows[1:]
        report.rows_read += len(rows)

        for row in rows:
            raw_id = row[0].strip()
            match = _BNS_ID_RE.match(raw_id)
            if not match:
                report.add("error", "bad-id", raw_id[:24], "does not match 'Section N of BNS'")
                continue
            id_number = match.group(1).upper()

            text = normalise_whitespace(_merge_extra_columns(row, report, f"Section {id_number}"))

            # Strip the redundant self-reference and capture the number it claims.
            prefix = _BNS_PREFIX_RE.match(text)
            text_number = prefix.group(1).upper() if prefix else None
            if prefix:
                text = text[prefix.end():].strip()
            else:
                report.add("warning", "no-self-prefix", f"Section {id_number}",
                           "text did not repeat its own id")

            if text_number and text_number != id_number:
                report.conflicts.append((id_number, text_number))
                report.add(
                    "error", "id-conflict", f"Section {id_number}",
                    f"text is prefixed 'Section {text_number}' - the row's id and its "
                    f"content disagree about which section this is",
                )

            if not text:
                report.add("error", "empty-body", f"Section {id_number}", "no text after prefix removal")
                continue

            units.append(LegalUnit(number=id_number, title="",
                                   body=text, division=chapters.get(id_number, ""),
                                   source_key=spec.key))
            if id_number in seen:
                report.add("error", "duplicate-unit", f"Section {id_number}", "already loaded")
            seen.add(id_number)

    report.units = len(units)
    return units, report


def load_text_document(paths: list[Path], spec: SourceSpec) -> tuple[list[LegalUnit], LoadReport]:
    """Fallback for .txt / .pdf sources, using the boundary parser."""
    report = LoadReport(source=spec.key)
    units: list[LegalUnit] = []

    for path in paths:
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise SystemExit(
                    "Reading PDFs needs pypdf: pip install -r requirements-ingest.txt"
                ) from exc
            raw = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")

        parsed = parse_units(clean_text(raw), spec)
        report.rows_read += len(parsed)
        units.extend(parsed)

    report.units = len(units)
    report.titled = sum(1 for u in units if u.title)
    return units, report


# The PDF interleaves the operative text with amendment apparatus: footnote
# lines, "[... ].—Omitted by ..." notices for repealed articles, and inline
# amendment markers. None of it is law, and all of it dilutes the embedding.
_OMITTED_BLOCK_RE = re.compile(
    r"\d*\s*\[?\s*\d{1,3}[A-Z]*\s*\.\s*\[[^\]]{0,200}\]\s*\.?\s*[—–]\s*Omitted[^\]]{0,200}\]?",
    re.IGNORECASE,
)
# A sentence citing an amendment Act with a commencement date or section number
# is annotation, never operative text.
_AMENDMENT_NOTE_RE = re.compile(
    r"[^.\n]*?(?:\(w\.e\.f\.[^)]*\)|Amendment\)\s*Act,\s*\d{4},\s*s\.\s*\d+)[^.\n]*\.?",
    re.IGNORECASE,
)
# Footnote citations, wherever they land - they are not always at a line start
# once surrounding annotation has been removed.
_FOOTNOTE_RE = re.compile(
    r"\d{1,2}\s*\.\s*(?:Subs\b|Ins\b|Added\b|Omitted\b|Rep\b|Cl\b|Art\b|"
    r"Certain words|The words|Successively|Earlier|Now|Explanation added|Renumbered)"
    r"[^\n]*",
    re.IGNORECASE,
)
# Running headers and part banners repeated on every page.
_PAGE_FURNITURE_RE = re.compile(
    r"(?:THE\s+CONSTITUTION\s+OF\s+INDIA|\(\s*Part\s+[IVXLCDM]+[A-Z]*\s*\.\s*[—–][^)]{0,80}\)?)",
    re.IGNORECASE,
)
_TRAILING_STAR_RE = re.compile(r"\d+\*+")


def _clean_pdf_body(text: str) -> str:
    """Strip amendment apparatus from an article's text."""
    text = _OMITTED_BLOCK_RE.sub(" ", text)
    text = _AMENDMENT_NOTE_RE.sub(" ", text)
    # After the sentence-level sweep, footnote stubs are left stranded mid-line.
    text = _FOOTNOTE_RE.sub("", text)
    text = _PAGE_FURNITURE_RE.sub(" ", text)
    text = _TRAILING_STAR_RE.sub("", text)                    # "2***" omission markers
    text = re.sub(r"(?<=\w)\s*\d{1,2}\s*\[", " ", text)     # "1[" amendment brackets
    text = re.sub(r"\s*\]\s*", " ", text)                    # orphaned closing brackets
    text = re.sub(r"\s*\[\s*(?=[A-Za-z(])", " ", text)       # orphaned opening brackets
    return normalise_whitespace(text)


def load_constitution_pdf(paths: list[Path], spec: SourceSpec) -> tuple[list[LegalUnit], LoadReport]:
    """Load the Constitution from the official PDF rather than the CSV export.

    The CSV predates several amendments - Article 21A, the GST articles and
    Part IXB are all absent from it - so the agent answered questions about them
    from whichever indexed article looked closest. The PDF is the current text.
    """
    from src.pdf_titles import extract_constitution_articles, extract_toc_titles

    report = LoadReport(source=spec.key)
    units: list[LegalUnit] = []

    for path in paths:
        titles, _ = extract_toc_titles(path)
        articles, stats = extract_constitution_articles(path, titles)
        report.rows_read += stats["parsed"]
        report.add("warning", "pdf-parse", spec.key,
                   f"{stats['parsed']} articles from {stats['pages']} pages "
                   f"(body from p{stats['first_body_page']}); "
                   f"{len(stats['missing'])} contents entries without a matched body")

        for number, raw in articles.items():
            body = _clean_pdf_body(raw)
            if not body:
                report.add("warning", "empty-body", f"Article {number}", "no text after cleanup")
                continue
            units.append(LegalUnit(number=number, title=titles.get(number, ""),
                                   body=body, division="", source_key=spec.key))

    units.sort(key=lambda u: (int(re.match(r"(\d+)", u.number).group(1)), u.number))
    report.units = len(units)
    report.titled = sum(1 for u in units if u.title)
    return units, report


LOADERS = {
    "constitution": load_constitution_csv,
    "bns": load_bns_csv,
}


def expand_paths(target: Path) -> list[Path]:
    """Accept a file, or a directory of CSVs."""
    if target.is_dir():
        found = sorted(target.glob("*.csv"))
        if not found:
            raise SystemExit(f"No .csv files found in {target}")
        return found
    if not target.exists():
        raise SystemExit(f"Source not found: {target}")
    return [target]


def load_source(spec: SourceSpec, target: Path) -> tuple[list[LegalUnit], LoadReport]:
    paths = expand_paths(target)
    suffixes = {p.suffix.lower() for p in paths}
    if suffixes == {".pdf"} and spec.key == "constitution":
        units, report = load_constitution_pdf(paths, spec)
    elif suffixes == {".csv"} and spec.key in LOADERS:
        units, report = LOADERS[spec.key](paths, spec)
    else:
        units, report = load_text_document(paths, spec)

    units = apply_titles(units, spec.key, report)
    _check_coverage(units, spec, report)
    return units, report


def _check_coverage(units: list[LegalUnit], spec: SourceSpec, report: LoadReport) -> None:
    """Warn about gaps in the numbering sequence - a cheap corpus-completeness check."""
    numbers = sorted({int(re.match(r"(\d+)", u.number).group(1))
                      for u in units if re.match(r"(\d+)", u.number)})
    if not numbers:
        return
    missing = [n for n in range(numbers[0], numbers[-1] + 1) if n not in numbers]
    if missing:
        preview = ", ".join(str(n) for n in missing[:15])
        more = f" (+{len(missing) - 15} more)" if len(missing) > 15 else ""
        report.add("warning", "numbering-gap", spec.key,
                   f"{len(missing)} numbers absent between {numbers[0]} and {numbers[-1]}: {preview}{more}")
