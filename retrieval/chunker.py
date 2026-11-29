"""
chunker.py  --  STEP 2: pages -> overlapping chunks, each tagged with its page numbers.

Why cut the text into chunks at all?
  1. The embedding model reads at most 512 tokens; anything longer is cut off.
  2. qwen-agent has an 8,192-token context. We can hand it a few passages,
     not a whole prospectus.
  3. A vector for a short passage about ONE topic is sharper than a vector
     for a page that mixes five topics.

Why overlap neighbouring chunks?
  If an answer sits right on a chunk boundary, it would be split in half.
  With an overlap of CHUNK_OVERLAP characters, any sentence shorter than the
  overlap appears whole in at least one chunk.

How the cutting works:
  * Sections first: a chunk never crosses a section heading (the "# ..."
    lines marked by the parser), so each chunk stays on one topic. A chunk
    that continues a section is prefixed with that section's heading, so it
    still says what it is about.
  * Inside a section: split into pieces at paragraph, line and sentence ends
    (words only as a last resort), then pack whole pieces into chunks of up
    to CHUNK_SIZE characters. The next chunk starts a few pieces back, which
    creates the overlap.
  * Page numbers: all pages are joined into one long string and we remember
    where each page starts, so every chunk knows its first and last page.
"""

import bisect
import re

from . import config

HEADING_LINE = re.compile(r"^# (.+)$", re.MULTILINE)
# A piece ends at a blank line, a line break, or a sentence end
# (". " followed by a capital letter or digit, so "7.5" or "e.g. the" are not cut).
BOUNDARY = re.compile(r"\n\s*\n|\n|(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
PAGE_SEPARATOR = "\n\n"


# ======================================================================
# Pages -> one string + where each page starts
# ======================================================================

def join_pages(doc):
    """Return (full_text, page_starts, page_numbers)."""
    parts, page_starts, page_numbers = [], [], []
    offset = 0
    for page in doc["pages"]:
        text = page["text"].strip()
        if not text:
            continue
        page_starts.append(offset)
        page_numbers.append(page["page"])
        parts.append(text)
        offset += len(text) + len(PAGE_SEPARATOR)
    return PAGE_SEPARATOR.join(parts), page_starts, page_numbers


def _page_at(offset, page_starts, page_numbers):
    return page_numbers[bisect.bisect_right(page_starts, offset) - 1]


# ======================================================================
# Sections
# ======================================================================

def _sections(text, use_headings=True):
    """Split into (start, end, heading) spans. A heading with no text of its own
    (e.g. "# 5. Attendance Policy" directly followed by "# 5.1 General") is merged
    into the next section, giving a label like "5. Attendance Policy > 5.1 General"."""
    if not use_headings:
        return [(0, len(text), "")]

    heads = list(HEADING_LINE.finditer(text))
    if not heads:
        return [(0, len(text), "")]

    raw = []
    if text[:heads[0].start()].strip():
        raw.append([0, heads[0].start(), []])               # text before the first heading
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        raw.append([h.start(), end, [h.group(1).strip()]])

    merged = []
    carry = None                                              # a heading-only section waiting to merge
    for start, end, titles in raw:
        if carry is not None:
            start, titles = carry[0], carry[2] + titles
            carry = None
        body = HEADING_LINE.sub("", text[start:end]).strip()
        if titles and len(body) < 20 and end < len(text):
            carry = [start, end, titles]                      # nothing here but headings
            continue
        merged.append((start, end, " > ".join(titles)))
    if carry is not None:
        merged.append((carry[0], carry[1], " > ".join(carry[2])))
    return merged


# ======================================================================
# Pieces and packing
# ======================================================================

def _pieces(text, start, end, max_len):
    """Split text[start:end] into (start, end) pieces no longer than max_len."""
    spans, pos = [], start
    for m in BOUNDARY.finditer(text, start, end):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < end:
        spans.append((pos, end))

    pieces = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        while e - s > max_len:                                # very long sentence: cut at a space
            cut = text.rfind(" ", s, s + max_len)
            if cut <= s:
                cut = s + max_len                             # one enormous "word": hard cut
            pieces.append((s, cut))
            s = cut
            while s < e and text[s].isspace():
                s += 1
        if s < e:
            pieces.append((s, e))
    return pieces


def _pack(pieces, size, overlap):
    """Greedily pack whole pieces into chunks of at most `size` characters.
    Each new chunk starts with the last pieces of the previous one, as long as
    they fit inside `overlap` characters."""
    chunks = []
    i, n = 0, len(pieces)
    while i < n:
        start = pieces[i][0]
        j = i
        while j + 1 < n and pieces[j + 1][1] - start <= size:
            j += 1
        chunks.append((start, pieces[j][1]))
        if j == n - 1:
            break
        k = j + 1
        while k - 1 > i and pieces[j][1] - pieces[k - 1][0] <= overlap:
            k -= 1
        i = k
    return chunks


# ======================================================================
# The public function
# ======================================================================

# ======================================================================
# Table-aware splitting (added after the mid-semester review)
# ======================================================================

# A table row from the parser starts with its table's caption in brackets:
#     "[ECE203: Signals and Systems] 1. Classification and representation of ..."
CAPTION = re.compile(r"^\[([^\]\n]{2,100})\] ")
# A plain course-title line written just above a syllabus box: "ECE203: Signals and Systems"
# A table row without a caption: "S. No.: 1; Course Code: ECE351; ..."
TABLE_ROW = re.compile(r"^[^;:]{1,40}: [^;]*; [^;:]{1,60}: ")
COURSE_TITLE_LINE = re.compile(r"^[A-Z]{2,4}\s?\d{3}[A-Z]?\s*:\s*\S.{0,90}$")


def _caption_groups(text, start, end):
    """Split one section into runs of lines that belong to the same table / syllabus box.

    Returns [(start, end, caption)]; caption is "" for ordinary prose. A new run
    starts whenever the caption changes, so one chunk never mixes the rows of two
    different tables (or the syllabi of two different courses)."""
    groups = []
    pos = start
    current_caption, group_start = None, start
    for line in text[start:end].split("\n"):
        line_start, pos = pos, pos + len(line) + 1
        stripped = line.strip()
        if not stripped:
            continue
        m = CAPTION.match(stripped)
        if m:
            caption = m.group(1).strip()
        elif COURSE_TITLE_LINE.match(stripped) and len(stripped) < 100:
            caption = stripped                    # the title line belongs to the box below it
        elif HEADING_LINE.match(stripped):
            caption = current_caption if current_caption is not None else ""
        else:
            # an ordinary line continues the current box (syllabus boxes often lose
            # the [caption] prefix on lines that run on from the previous page)
            caption = "" if current_caption is None else current_caption
            if TABLE_ROW.match(stripped):
                caption = ""                      # a row of a different, caption-less table
        if current_caption is None:
            current_caption, group_start = caption, line_start
        elif caption.lower() != current_caption.lower():
            groups.append((group_start, line_start, current_caption))
            current_caption, group_start = caption, line_start
    if current_caption is not None:
        groups.append((group_start, end, current_caption))
    return [(s, e, c) for s, e, c in groups if text[s:e].strip()]


def chunk_document(doc, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP, use_headings=True,
                   table_aware=config.TABLE_AWARE_CHUNKS):
    """Turn a parsed document (from pdf_parser.parse_pdf) into a list of chunks.

    Each chunk is a dict: id, source, page_start, page_end, section,
    chunk_index, text, start, end   (start/end = position in the joined text)

    table_aware=True (new): inside a section, each table / syllabus box is chunked
    on its own and labelled with its caption, e.g. section "ECE203: Signals and
    Systems" instead of the page-level heading "Syllabus of offered courses".
    table_aware=False reproduces the mid-semester chunks exactly.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    text, page_starts, page_numbers = join_pages(doc)
    stem = doc["source"].rsplit(".", 1)[0]
    chunks = []

    spans = []
    for sec_start, sec_end, section in _sections(text, use_headings):
        if not table_aware:
            spans.append((sec_start, sec_end, section))
            continue
        for g_start, g_end, caption in _caption_groups(text, sec_start, sec_end):
            spans.append((g_start, g_end, caption if caption else section))

    for sec_start, sec_end, section in spans:
        last_title = section.split(" > ")[-1] if section else ""
        prefix = f"# {last_title}\n" if last_title else ""
        body_size = max(size - len(prefix), 200)          # leave room for the heading prefix
        pieces = _pieces(text, sec_start, sec_end, body_size)

        for start, end in _pack(pieces, body_size, overlap):
            body = text[start:end].strip()
            if not body or HEADING_LINE.fullmatch(body):
                continue
            # Chunks that begin mid-section get the section heading in front
            chunk_text = body if body.startswith("# ") else prefix + body
            chunks.append({
                "id": f"{stem}-{len(chunks):04d}",
                "source": doc["source"],
                "page_start": _page_at(start, page_starts, page_numbers),
                "page_end": _page_at(end - 1, page_starts, page_numbers),
                "section": section,
                "chunk_index": len(chunks),
                "text": chunk_text,
                "start": start,
                "end": end,
            })
    return chunks


def pages_label(chunk):
    """'p. 7' or 'pp. 7-8'."""
    a, b = chunk["page_start"], chunk["page_end"]
    return f"p. {a}" if a == b else f"pp. {a}-{b}"
