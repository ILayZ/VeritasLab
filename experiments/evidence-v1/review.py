"""Turn an E1 sheet into one offline page for a human reviewer, and put the marks back.

`page` writes review.html next to the sheet. It needs no network and contains only what the
reviewer may see: no verdicts, match scores, thresholds, claim IDs or URLs. `apply` checks
the saved marks and writes them into the sheet. Run it on the machine that has the folders.
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from veritaslab.evidence_ranking import (Protocol, _audit_protocol, _audit_sheet, _flag_sheet, _protocol_bytes,
                                         _protocol_document, load_sources, required_marks)
from veritaslab.evidence_run import existing_private_directory, read_rows, require, write_private
from veritaslab.runner import canonical, sha256, strict_json

STATEMENT = ("I am a person, not an AI assistant. I have not seen or looked up the verdicts for these claims, "
             "and I made these marks myself.")
KINDS = {
    "flags": {
        "file": "flags.jsonl", "id": "text_sha256", "mark": "keep",
        "title": "Pages that mention a fact check",
        "rule": ["Keep a page only if every mention is a menu, link or other boilerplate, and the page reports no "
                 "fact-checker's finding.",
                 "If it is unclear, drop it. Open the full text to check. Please do not search the web."],
        "excerpt_title": "Each mention, in context", "yes": "Keep", "no": "Drop"},
    "audit": {
        "file": "sheet.jsonl", "id": "source_id", "mark": "relevant",
        "title": "Is this source relevant to the claim?",
        "rule": ["Relevant: the source gives information that would help someone check whether the claim is correct, "
                 "whether it supports or contradicts it.",
                 "Not relevant: it only shares a topic, a name or a few words with the claim, or it is an error page, "
                 "menu or empty page.",
                 "Judge the source, not whether the claim is true. The excerpt is only the closest match, so open "
                 "the full text when it does not settle the question. Please do not search the web."],
        "excerpt_title": "Closest passage", "yes": "Relevant", "no": "Not relevant"},
}


def highlighted(text, pattern):
    """Split into [plain, match, plain, match, ..., plain]."""
    parts, end = [], 0
    for match in re.finditer(pattern, text, re.I):
        parts += [text[end:match.start()], match[0]]
        end = match.end()
    return [*parts, text[end:]]


def read_sheet(kind, folder):
    """The rows of a sheet nobody has marked yet."""
    rows = read_rows((folder / KINDS[kind]["file"]).read_bytes())
    require(rows and all(r[KINDS[kind]["mark"]] is None for r in rows),
            "This sheet is empty or already marked. Make a new one rather than showing someone's earlier marks")
    raw = b"".join(map(canonical, rows))
    require(raw == (folder / KINDS[kind]["file"]).read_bytes(), "This sheet was edited")
    return raw, rows


def check_sheet(kind, sources_folder, folder, raw):
    """Rebuild the sheet from these sources, so the text shown is the text the audit will use."""
    if kind == "flags":
        rebuilt = _flag_sheet(sources_folder, Protocol.load())
    else:
        protocol = (folder / "protocol.json").read_bytes()
        require(protocol == _protocol_bytes(), "Protocol changed since the sheet")
        _, _, rebuilt, receipt, _ = _audit_sheet(sources_folder, _audit_protocol(), protocol,
                                                 (folder / "flags.jsonl").read_bytes())
        require(strict_json((folder / "receipt.json").read_text()) == receipt,
                "This sheet was made from other sources or page decisions")
    require(rebuilt == raw, "This sheet was made from other sources")


@contextmanager
def locked(folder):
    """Only one command at a time may change a review folder."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another command is using this folder") from None
        yield
    finally:
        os.close(handle)


def rows_needed(kind, rows):
    """(rows that always count, true marks among them that make the rest unnecessary)"""
    if kind == "flags":
        return len(rows), 0
    audit = _protocol_document()["threshold_audit"]
    return min(audit["review_rows"], len(rows)), audit["min_relevant"]


def page_data(kind, sources_folder, folder):
    raw, rows = read_sheet(kind, folder)
    check_sheet(kind, sources_folder, folder, raw)
    sources, pattern = load_sources(sources_folder)[1], Protocol.load().fact_check_pattern
    items, texts, index = [], [], {}
    by_id = {s.text_sha256 if kind == "flags" else s.id: s for s in sources}
    for row in rows:
        source = by_id[row[KINDS[kind]["id"]]]
        if kind == "flags":
            where, excerpts = pattern, [highlighted(m, pattern) for m in row["mentions"]]
        else:       # the passage joins the page's words with single spaces
            where, excerpts = r"\s+".join(map(re.escape, row["closest_passage"].split())), [[row["closest_passage"]]]
        shown = (source.text_sha256, where)
        if shown not in index:
            index[shown] = len(texts)
            texts.append(highlighted(source.text, where) if where else [source.text])
        items.append({"id": row[KINDS[kind]["id"]], "claim": row.get("claim"), "excerpts": excerpts,
                      "text": index[shown]})
    first, enough = rows_needed(kind, rows)
    labels = {k: KINDS[kind][k] for k in ("title", "rule", "excerpt_title", "yes", "no")}
    return {"kind": kind, "review_id": secrets.token_hex(16), "sheet_sha256": sha256(raw),
            "statement": STATEMENT, **labels,
            "first": first, "enough": enough, "items": items, "texts": texts}


def write_page(kind, sources_folder, folder):
    folder = existing_private_directory(folder)
    data = page_data(kind, sources_folder, folder)
    require(not (folder / "review.html").exists(),
            "This folder already has a page. For a new review, make a new sheet")
    # `<` is escaped so that page text can never end the data block or start a tag.
    embedded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    before, after = (Path(__file__).parent / "review.html").read_text(encoding="utf-8").split("__DATA__")
    (folder / "review_id").unlink(missing_ok=True)      # left by an interrupted run without a page
    write_private(folder / "review_id", data["review_id"].encode())
    write_private(folder / "review.html", (before + embedded + after).encode("utf-8"))
    return {"page": str(folder / "review.html"), "items": len(data["items"]), "mark_first": data["first"],
            "sheet_sha256": data["sheet_sha256"]}


def apply_marks(kind, folder, marks_file):
    folder = existing_private_directory(folder)
    with locked(folder):        # the sheet is read inside the lock, so finished marks are never replaced
        return _apply_marks(kind, folder, marks_file)


def _apply_marks(kind, folder, marks_file):
    spec = KINDS[kind]
    raw, rows = read_sheet(kind, folder)
    saved = strict_json(Path(marks_file).read_text(encoding="utf-8"))
    require(saved.get("kind") == kind and saved.get("sheet_sha256") == sha256(raw), "These marks are for another sheet")
    review_id = (folder / "review_id").read_text()
    require(saved.get("review_id") == review_id, "These marks are from another review, not from this folder's page")
    require(saved.get("attested") is True and saved.get("statement") == STATEMENT,
            "The reviewer has not confirmed the statement at the top of the page")
    marks, ids = saved.get("marks"), [r[spec["id"]] for r in rows]
    require(type(marks) is dict and set(marks) <= set(ids) and all(type(m) is bool for m in marks.values()),
            "Unknown or invalid marks")
    if kind == "flags":
        require(set(marks) == set(ids), "Mark every page")
    else:
        required_marks([(i, marks.get(i)) for i in ids], _protocol_document()["threshold_audit"])
    marked = b"".join(canonical({**r, spec["mark"]: marks.get(r[spec["id"]])}) for r in rows)
    receipt = {"kind": kind, "review_id": review_id, "statement": STATEMENT, "attested": True,
               "sheet_sha256": sha256(raw),
               "marked_sheet_sha256": sha256(marked), "marked": len(marks), "true": sum(marks.values())}
    for name in ("marked.partial", "review.json"):
        (folder / name).unlink(missing_ok=True)     # left by an interrupted apply: the sheet is still unmarked
    write_private(folder / "review.json", canonical(receipt))
    write_private(folder / "marked.partial", marked)
    (folder / "marked.partial").replace(folder / spec["file"])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    page = commands.add_parser("page", help="write review.html next to an unmarked sheet")
    applying = commands.add_parser("apply", help="write the saved marks into the sheet")
    for command in (page, applying):
        command.add_argument("kind", choices=KINDS)
        command.add_argument("--folder", type=Path, required=True, help="folder that flag-sheet or audit-sheet made")
    page.add_argument("--sources", type=Path, required=True)
    applying.add_argument("--marks", type=Path, required=True, help="file saved from the page")
    args = parser.parse_args()
    result = (write_page(args.kind, args.sources, args.folder) if args.command == "page"
              else apply_marks(args.kind, args.folder, args.marks))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
