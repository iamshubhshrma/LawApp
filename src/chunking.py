"""Structure-aware chunking for Indian legal text.

Blind character splitting is the wrong default here. The Constitution and the
BNS are already divided into the exact units people cite - Articles and
Sections - so the splitter parses those units first and only falls back to
character splitting for units too long to embed as a single vector.

Every emitted chunk carries a contextual header (source, Part/Chapter, unit
label and title) inside its own text. That costs a few tokens per chunk and
buys two things: the embedding sees what the passage is about even when the
body text is a bare "Whoever ... shall be punished", and a retrieved chunk is
self-describing when it lands in the model's context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from src.config import SourceSpec, MAX_CHUNK_CHARS, CHUNK_OVERLAP_CHARS

# "PART III", "CHAPTER XVII", "PART IVA"
_DIVISION_RE = re.compile(
    r"^\s*(PART|CHAPTER)\s+([IVXLCDM]+[A-Z]?|\d+[A-Z]?)\s*[.:—–-]?\s*(.*)$",
    re.IGNORECASE,
)

# "21. Protection of life ...", "31A. Saving of laws ...", "303. (1) Whoever ..."
_UNIT_RE = re.compile(r"^\s*(\d{1,3})([A-Z]{0,2})\s*\.\s+(.*)$")

# Splits "Protection of life and personal liberty.—No person shall be ..."
# into title / body. Handles em dash, en dash and the ".-" the plain-text
# editions use.
_TITLE_SPLIT_RE = re.compile(r"^(.{3,150}?)\s*\.?\s*(?:—|–|\.-|\.—)\s*(.*)$", re.DOTALL)

# Lines that are pure PDF furniture.
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")
_ROMAN_PAGE_RE = re.compile(r"^\s*[ivxlcdm]{1,7}\s*$", re.IGNORECASE)


@dataclass
class LegalUnit:
    """One Article or Section, with the division it sits under."""

    number: str  # "21", "31A", "303"
    title: str  # may be "" for BNS sections that open straight into text
    body: str
    division: str  # "PART III — FUNDAMENTAL RIGHTS"
    source_key: str

    @property
    def sort_key(self) -> tuple[int, str]:
        digits = re.match(r"(\d+)", self.number)
        return (int(digits.group(1)) if digits else 0, self.number)


# Statutory drafting separates operative provisions from worked examples.
# Illustrations are ~85% of some sections' text and dilute every chunk they
# touch, which is why a query like "punishment for theft" loses to a shorter
# neighbouring section. They are split off rather than dropped: they are part of
# the statute and answer real questions, they just should not crowd the
# operative text out of its own chunk.
_PART_MARKER_RE = re.compile(
    r"(?:^|\s)(Illustrations?|Explanations?\s*\d*|Exceptions?\s*\d*)\s*[.\-—:]",
    re.IGNORECASE,
)
# Punishment subsections are sometimes printed after the illustrations; they are
# operative wherever they appear. They can run for hundreds of characters with
# no sentence break, so they are recovered by subsection boundary rather than by
# matching a bounded sentence.
_SUBSECTION_BOUNDARY_RE = re.compile(r"(?=\(\d+\)\s)")
_OPERATIVE_HINT_RE = re.compile(r"shall be punished|is said to commit|shall be liable", re.IGNORECASE)


def _recover_operative(segment: str) -> tuple[str, str]:
    """Split a trailing operative subsection off an illustration block.

    Returns (operative_tail, remaining_segment).
    """
    pieces = _SUBSECTION_BOUNDARY_RE.split(segment)
    for index, piece in enumerate(pieces):
        if re.match(r"\(\d+\)\s", piece) and _OPERATIVE_HINT_RE.search(piece):
            return "".join(pieces[index:]).strip(), "".join(pieces[:index]).strip()
    return "", segment

PART_OPERATIVE = "operative"
PART_ILLUSTRATION = "illustration"
PART_EXPLANATION = "explanation"


def _part_kind(marker: str) -> str:
    lowered = marker.lower()
    if lowered.startswith("illustration"):
        return PART_ILLUSTRATION
    return PART_EXPLANATION


def split_body_parts(body: str) -> list[tuple[str, str]]:
    """Separate a unit's operative text from its explanations and illustrations.

    Returns [(part_kind, text), ...] with the operative part first. Nothing is
    discarded - every part is still chunked and indexed, just under its own
    label so retrieval can prefer the operative statement.
    """
    body = body.strip()
    if not body:
        return []

    matches = list(_PART_MARKER_RE.finditer(body))
    if not matches:
        return [(PART_OPERATIVE, body)]

    operative = body[: matches[0].start()].strip()
    parts: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        segment = body[match.start(): end].strip()
        if segment:
            parts.append((_part_kind(match.group(1)), segment))

    # Recover operative subsections stranded after the illustrations.
    rebuilt: list[tuple[str, str]] = []
    trailing: list[str] = []
    for kind, segment in parts:
        tail, remainder = _recover_operative(segment)
        if tail:
            trailing.append(tail)
        if remainder:
            rebuilt.append((kind, remainder))
    if trailing:
        operative = (operative + " " + " ".join(trailing)).strip()

    result = [(PART_OPERATIVE, operative)] if operative else []
    return result + rebuilt


@dataclass
class Chunk:
    """A single vector's worth of text plus the metadata that lets the agent
    cite it and the eval harness score it."""

    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def clean_text(raw: str) -> str:
    """Strip PDF furniture and normalise whitespace, without touching structure."""
    lines: list[str] = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _PAGE_NUMBER_RE.match(stripped) or _ROMAN_PAGE_RE.match(stripped):
            continue  # bare page number
        # de-hyphenate words broken across a line end
        lines.append(stripped)

    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "punish-\nment" -> "punishment"
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_title_and_body(remainder: str) -> tuple[str, str]:
    """Separate a marginal-note title from the operative text."""
    match = _TITLE_SPLIT_RE.match(remainder.strip())
    if match:
        title, body = match.group(1).strip(), match.group(2).strip()
        # A "title" full of sentence punctuation is really just body text.
        if title and len(title) <= 150 and title.count(".") <= 1:
            return title, body
    return "", remainder.strip()


def parse_units(text: str, spec: SourceSpec) -> list[LegalUnit]:
    """Walk the cleaned text and cut it at Article/Section boundaries.

    Guard against numbered lists inside a unit's body being mistaken for a new
    unit by requiring unit numbers to be non-decreasing through the document.
    """
    units: list[LegalUnit] = []
    division = ""
    current: LegalUnit | None = None
    buffer: list[str] = []
    last_number = 0

    def flush() -> None:
        nonlocal current, buffer
        if current is not None:
            body = "\n".join(buffer).strip()
            current.body = (current.body + "\n" + body).strip() if current.body else body
            if current.body or current.title:
                units.append(current)
        current, buffer = None, []

    lines = text.split("\n")
    for line in lines:
        stripped = line.strip()
        if not stripped:
            buffer.append("")
            continue

        division_match = _DIVISION_RE.match(stripped)
        if division_match and division_match.group(1).upper() == spec.division_word.upper():
            flush()
            label = f"{division_match.group(1).upper()} {division_match.group(2).upper()}"
            trailing = division_match.group(3).strip()
            division = f"{label} — {trailing}" if trailing else label
            continue

        # A division title often sits on the line after the division number.
        if division and division.endswith(tuple("IVXLCDM0123456789")) and stripped.isupper() and len(stripped) < 80:
            if current is None and not buffer:
                division = f"{division} — {stripped}"
                continue

        unit_match = _UNIT_RE.match(stripped)
        if unit_match:
            number_digits = int(unit_match.group(1))
            number = unit_match.group(1) + unit_match.group(2)
            # Non-decreasing check: rejects "2. " inside an enumerated clause.
            if number_digits >= last_number:
                flush()
                title, body = _split_title_and_body(unit_match.group(3))
                current = LegalUnit(
                    number=number,
                    title=title,
                    body=body,
                    division=division,
                    source_key=spec.key,
                )
                last_number = number_digits
                continue

        if current is None:
            continue  # preamble / front matter before the first unit
        buffer.append(stripped)

    flush()
    return units


def _character_split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on the largest natural boundary that fits, preferring paragraph >
    sentence > word."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            for boundary in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(boundary)
                if cut > max_chars * 0.5:
                    end = start + cut + len(boundary)
                    break
            else:
                # No boundary past the halfway mark. Fall back to the last space
                # anywhere in the window rather than slicing through a word.
                cut = window.rfind(" ")
                if cut > 0:
                    end = start + cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        # Align the overlap to a word boundary too, or the next chunk opens
        # mid-word ("housand rupees ...").
        next_start = max(end - overlap, start + 1)
        if 0 < next_start < len(text) and not text[next_start - 1].isspace():
            space = text.find(" ", next_start)
            if 0 < space < end:
                next_start = space + 1
        start = next_start
    return [p for p in pieces if p]


def unit_label(spec: SourceSpec, number: str) -> str:
    """The citation string, e.g. 'Article 21' or 'Section 303'."""
    return f"{spec.unit_label_prefix} {number}"


_PART_SUFFIX = {
    PART_OPERATIVE: "",
    PART_EXPLANATION: " — Explanation",
    PART_ILLUSTRATION: " — Illustrations",
}


def _context_header(spec: SourceSpec, unit: LegalUnit, part_kind: str = PART_OPERATIVE) -> str:
    parts = [spec.display_name]
    if unit.division:
        parts.append(unit.division)
    label = unit_label(spec, unit.number)
    parts.append(f"{label}: {unit.title}" if unit.title else label)
    return "[" + " | ".join(parts) + _PART_SUFFIX.get(part_kind, "") + "]"


def chunk_units(units: list[LegalUnit], spec: SourceSpec,
                max_chars: int = MAX_CHUNK_CHARS,
                overlap: int = CHUNK_OVERLAP_CHARS) -> list[Chunk]:
    """Turn parsed units into embeddable chunks with citation metadata."""
    chunks: list[Chunk] = []
    short_prefix = "art" if spec.unit_type == "article" else "sec"

    for unit in units:
        body = unit.body.strip()
        if not body and unit.title:
            body = unit.title
        parts = split_body_parts(body) or [(PART_OPERATIVE, body)]

        # Build every piece first so n_chunks reflects the whole unit.
        staged: list[tuple[str, str, str]] = []  # (part_kind, header, piece)
        for part_kind, part_text in parts:
            header = _context_header(spec, unit, part_kind)
            budget = max(max_chars - len(header) - 2, 200)
            for piece in _character_split(part_text, budget, overlap):
                staged.append((part_kind, header, piece))

        for index, (part_kind, header, piece) in enumerate(staged):
            chunk_id = f"{spec.key}-{short_prefix}-{unit.number}-c{index}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=f"{header}\n{piece}",
                    metadata={
                        "chunk_id": chunk_id,
                        "source": spec.key,
                        "source_name": spec.display_name,
                        "unit_type": spec.unit_type,
                        "unit_number": unit.number,
                        "unit_label": unit_label(spec, unit.number),
                        "title": unit.title,
                        "division": unit.division,
                        "unit_part": part_kind,
                        "chunk_index": index,
                        "n_chunks": len(staged),
                        "char_count": len(piece),
                    },
                )
            )
    return chunks


def iter_chunks(text: str, spec: SourceSpec, **kwargs) -> Iterator[Chunk]:
    yield from chunk_units(parse_units(clean_text(text), spec), spec, **kwargs)
