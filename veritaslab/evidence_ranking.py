"""E1 domain model: does relevant evidence improve the ranking of claims for review?

Offline only: this module never fetches a source or calls a model. Planning sees
claims, opaque group IDs and source text; labels are opened only to attest class
support and, after the run is verified, to score it.
See experiments/evidence-v1/README.md for the protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime
from enum import Enum
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from .metrics import paired_intervals, score
from .evidence_run import (load_requests, parse_forecast, private_directory, read_rows, request_body, require,
                           stage_files, verify_run, write_private)
from .runner import canonical, sha256, strict_json

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/evidence-v1"
# Everything that decides the plan or the result; frozen with the plan.
ANALYSIS_CODE = ("evidence_ranking.py", "evidence_run.py", "metrics.py", "runner.py")


# --- Value objects -----------------------------------------------------------

class Arm(str, Enum):
    CLAIM_ONLY = "claim_only"
    IRRELEVANT = "irrelevant_evidence"
    RELEVANT = "relevant_evidence"


class Exclusion(str, Enum):
    """Why a source or a whole case is not admitted. Never depends on a label."""
    FACT_CHECK = "fact_check_source"
    FACT_CHECK_TEXT = "text_mentions_fact_check"
    DUPLICATE = "duplicate_source_or_content"
    NOT_BEFORE_CLAIM = "not_available_before_claim"
    NO_MATCHING_PASSAGE = "no_matching_passage"
    NO_SOURCE = "case_has_no_admissible_source"
    NO_DONOR = "case_has_no_matched_irrelevant_donor"


class Decision(str, Enum):
    INVALID = "invalid_run"
    ADVANCE = "advance_to_new_confirmatory_set"
    NO_USEFUL_GAIN = "stop_no_useful_gain"
    INCONCLUSIVE = "inconclusive"


WAYBACK = re.compile(r"https?://web\.archive\.org/web/(\d{4,14})(?:id_|if_)?/(.+)", re.I)


def url_key(url):
    """One identity for the same page: ignores scheme, www, trailing dot or slash, and archive wrapping."""
    wrapped = WAYBACK.fullmatch(url)
    if wrapped:
        url = wrapped[2] if "://" in wrapped[2] else "http://" + wrapped[2]
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".").removeprefix("www.")
    if parts.scheme.lower() not in ("http", "https") or not host or parts.username or parts.password:
        raise ValueError("Source needs an absolute HTTP(S) URL without credentials")
    port = f":{parts.port}" if parts.port not in (None, 80, 443) else ""
    return host + port + (parts.path.rstrip("/") or "") + (f"?{parts.query}" if parts.query else "")


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    as_of: date
    group: str                      # related speaker/event component; opaque and label-free
    cited: frozenset[str]           # url_key of every source this claim may use


@dataclass(frozen=True)
class Source:
    """One retrieved document with evidence of when these exact bytes existed.

    `archive_capture`: the Wayback capture of the cited URL; its timestamp sets the date.
    `fixed_document`: a dated PDF fetched from the cited URL. Code cannot check the
    printed date, so a second person must confirm it.
    """
    id: str
    claim_id: str
    cited_url: str
    kind: str
    retrieved_url: str
    available_on: date
    date_evidence: str
    document_sha256: str
    text: str
    text_sha256: str
    http_status: int                # of the retrieved response; error pages are not evidence
    collector: str
    reviewer: str | None

    def __post_init__(self):
        require(self.text.strip() and sha256(self.text.encode()) == self.text_sha256, "Text digest mismatch")
        require(re.fullmatch(r"[0-9a-f]{64}", self.document_sha256), "Missing document digest")
        require(url_key(self.retrieved_url) == self.key, "Retrieved page is not the cited one")
        require(self.collector.strip() and self.date_evidence.strip(), "Missing collection record")
        require(type(self.http_status) is int and self.http_status == 200, "Source was not retrieved successfully")
        capture = WAYBACK.fullmatch(self.retrieved_url)
        if self.kind == "archive_capture":
            require(capture and len(capture[1]) == 14, "Archive capture needs a full timestamp")
            require(datetime.strptime(capture[1], "%Y%m%d%H%M%S").date() == self.available_on,
                    "Availability date differs from the capture")
        elif self.kind == "fixed_document":
            require(not capture and urlsplit(self.retrieved_url).path.lower().endswith(".pdf"),
                    "Only a directly retrieved PDF counts as a fixed document")
            require(self.reviewer and self.reviewer.strip() and self.reviewer != self.collector,
                    "A fixed document's date needs an independent reviewer")
        else:
            raise ValueError("Unknown source kind")

    @property
    def key(self):
        return url_key(self.cited_url)

    @property
    def identity(self):
        """The same document may be cited under different URLs."""
        return frozenset({self.key, self.text_sha256, self.document_sha256})


@dataclass(frozen=True)
class Passage:
    source_id: str
    source_identity: frozenset[str]
    available_on: date
    text: str


@dataclass(frozen=True)
class Packet:
    """The passages mechanically selected for one claim."""
    claim_id: str
    passages: tuple[Passage, ...]
    considered: frozenset[str] = frozenset()    # identities of all the claim's admitted sources

    @property
    def words(self):
        return sum(len(p.text.split()) for p in self.passages)

    @property
    def terms(self):
        return {t for p in self.passages for t in terms(p.text)}

    def available_before(self, day):
        return all(p.available_on < day for p in self.passages)


@dataclass(frozen=True)
class Case:
    """Aggregate root: one claim with its own packet and another claim's packet."""
    claim: Claim
    relevant: Packet
    irrelevant: Packet
    donor_group: str

    def __post_init__(self):
        if self.relevant.claim_id != self.claim.id or self.irrelevant.claim_id == self.claim.id:
            raise ValueError("Packets are attached to the wrong arms")
        if self.donor_group == self.claim.group:
            raise ValueError("Irrelevant evidence must come from an unrelated group")
        if not self.relevant.passages or not self.irrelevant.passages:
            raise ValueError("Both evidence arms need passages")
        if not all(p.available_before(self.claim.as_of) for p in (self.relevant, self.irrelevant)):
            raise ValueError("Evidence must predate the claim")

    def passages(self, arm):
        return {Arm.CLAIM_ONLY: (), Arm.RELEVANT: self.relevant.passages,
                Arm.IRRELEVANT: self.irrelevant.passages}[arm]


@dataclass(frozen=True)
class Trial:
    """One isolated model request. Its ID reveals neither the case nor the arm."""
    id: str
    claim_id: str
    arm: Arm
    labels: tuple[str, ...]
    prompt: str


@dataclass(frozen=True)
class Protocol:
    max_passages: int
    min_shared_terms: int
    min_claim_coverage: float
    window_words: int
    window_stride: int
    max_passage_bytes: int
    bm25_k1: float
    bm25_b: float
    max_donor_uses: int
    max_length_ratio: float
    fact_check_hosts: tuple[str, ...]
    fact_check_pattern: str
    order_seed: str
    min_cases_per_class: int
    min_valid_fraction: float
    useful_auc_gain: float
    review_budget: float
    resamples: int
    seed: int
    confidence: float

    @classmethod
    def load(cls, path=EXPERIMENT / "protocol.json"):
        values = strict_json(Path(path).read_text())["parameters"]
        values["fact_check_hosts"] = tuple(values["fact_check_hosts"])
        return cls(**values)


# --- Label-blind evidence selection ------------------------------------------

STOPWORDS = frozenset(
    "a all also am an and any are as at be because been but by can could did do does for from had has have he her "
    "him his if in into is it its just me more my no not now of on only or our out she so than that the their them "
    "then there these they this those to too up us was we were what when where which while who will with would you "
    "your aren didn doesn don isn ll re ve wasn weren won".split())


def terms(text):
    """Content words and numbers. Single letters are left over from "it's" or "don't"."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and not (len(t) == 1 and t.isalpha())]


def is_fact_check_url(url, protocol):
    """Search the whole URL, so archive wrappers and redirect parameters cannot hide a site."""
    url = unquote(url)
    hosts = "|".join(map(re.escape, protocol.fact_check_hosts))
    return (re.search(rf"(?<![a-z0-9-])(?:{hosts})(?![a-z0-9-])", url, re.I) is not None
            or re.search(protocol.fact_check_pattern, url, re.I) is not None)


def fact_check_mentions(text, protocol, context=150):
    """Each mention with its surroundings. It may be a verdict, or only a site menu."""
    return [text[max(m.start() - context, 0):m.end() + context]
            for m in re.finditer(protocol.fact_check_pattern, text, re.I)]


def admit_sources(claim, sources, protocol, cleared=frozenset()):
    """Split one claim's sources into admitted ones and reasons for the rest.

    `cleared` holds text hashes of flagged pages a person kept. It never overrides a URL.
    """
    admitted, dropped, seen = [], {}, set()
    for source in sorted(sources, key=lambda s: s.id):
        if is_fact_check_url(source.cited_url, protocol):
            dropped[source.id] = Exclusion.FACT_CHECK
        elif source.available_on >= claim.as_of:
            dropped[source.id] = Exclusion.NOT_BEFORE_CLAIM
        elif source.text_sha256 not in cleared and fact_check_mentions(source.text, protocol):
            dropped[source.id] = Exclusion.FACT_CHECK_TEXT
        elif source.identity & seen:
            dropped[source.id] = Exclusion.DUPLICATE
        else:
            admitted.append(source)
            seen |= source.identity
    return admitted, dropped


def _windows(text, protocol):
    words = text.split()
    last = max(len(words) - protocol.window_words, 0)
    starts = [*range(0, last, protocol.window_stride), last]
    # The byte cap matters for text extracted without spaces, where one "word" can be a page.
    return [" ".join(words[s:s + protocol.window_words]).encode()[:protocol.max_passage_bytes].decode(errors="ignore")
            for s in starts]


def select_packet(claim, sources, protocol):
    """BM25 over fixed windows; keep the best window per source, then the best sources."""
    windows = [(s, w, Counter(terms(w))) for s in sources for w in _windows(s.text, protocol)]
    query = set(terms(claim.text))
    needed = shared_terms_needed(claim, protocol)
    frequency = Counter(t for _, _, counts in windows for t in query & counts.keys())
    average = sum(sum(c.values()) for _, _, c in windows) / len(windows) if windows else 0
    best = {}
    for position, (source, text, counts) in enumerate(windows):
        norm = protocol.bm25_k1 * (1 - protocol.bm25_b + protocol.bm25_b * sum(counts.values()) / (average or 1))
        value = sum(math.log(1 + (len(windows) - frequency[t] + 0.5) / (frequency[t] + 0.5))
                    * counts[t] * (protocol.bm25_k1 + 1) / (counts[t] + norm)
                    for t in sorted(query & counts.keys()))
        rank = (-value, position)
        if len(query & counts.keys()) >= needed and (source.id not in best or rank < best[source.id][0]):
            best[source.id] = rank, Passage(source.id, source.identity, source.available_on, text)
    chosen = sorted(best.items(), key=lambda item: (item[1][0][0], item[0]))[:protocol.max_passages]
    return Packet(claim.id, tuple(passage for _, (_, passage) in chosen),
                  frozenset().union(*(s.identity for s in sources)))


def shared_terms_needed(claim, protocol):
    return max(protocol.min_shared_terms, protocol.min_claim_coverage * len(set(terms(claim.text))))


def closest_window(claim, source, protocol):
    """The window sharing most content words with the claim, and how many it shares."""
    query = set(terms(claim.text))
    shared, _, text = max((len(query & set(terms(w))), -n, w) for n, w in enumerate(_windows(source.text, protocol)))
    return shared, text


def _claim_coverage(claim, packet):
    wanted = set(terms(claim.text))
    return len(wanted & packet.terms) / len(wanted) if wanted else 0.0


def meets_threshold(claim, text, protocol):
    """Whether this text would be admitted as relevant to the claim."""
    return len(set(terms(claim.text)) & set(terms(text))) >= shared_terms_needed(claim, protocol)


def is_match(claim, own, donor, protocol):
    """A donor packet is unrelated to the claim but otherwise comparable to its own."""
    return (donor.available_before(claim.as_of)
            and len(donor.passages) == len(own.passages)
            and max(donor.words, own.words) <= protocol.max_length_ratio * min(donor.words, own.words)
            and not any(p.source_identity & (claim.cited | own.considered) for p in donor.passages)
            and not {p.text for p in donor.passages} & {p.text for p in own.passages}
            and not any(meets_threshold(claim, p.text, protocol) for p in donor.passages)
            and _claim_coverage(claim, donor) < _claim_coverage(claim, own))


def assign_donors(claims, packets, protocol):
    """Give each claim one matched packet from another group; without one it is excluded.

    The earliest claims have the fewest possible donors, so they choose first.
    """
    uses, donors = Counter(), {}
    for claim in sorted((claims[i] for i in packets), key=lambda c: (c.as_of, c.id)):
        own = packets[claim.id]
        candidates = [
            (uses[i], abs(packet.words - own.words), sha256(f"{protocol.order_seed}:{claim.id}:{i}".encode()), i)
            for i, packet in packets.items()
            if claims[i].group != claim.group and uses[i] < protocol.max_donor_uses
            and is_match(claim, own, packet, protocol)]
        if candidates:
            donors[claim.id] = min(candidates)[-1]
            uses[donors[claim.id]] += 1
    return donors


@dataclass(frozen=True)
class Cohort:
    cases: tuple[Case, ...]
    source_exclusions: dict[str, Exclusion]
    case_exclusions: dict[str, Exclusion]
    max_length_ratio: float

    @classmethod
    def build(cls, claims, sources, protocol, cleared=frozenset()):
        claims = {c.id: c for c in claims}
        if len({s.id for s in sources}) != len(sources) or any(s.claim_id not in claims for s in sources):
            raise ValueError("Duplicate source or source for an unknown claim")
        if any(s.key not in claims[s.claim_id].cited for s in sources):
            raise ValueError("Source was not cited for its claim")
        dropped, packets, admitted = {}, {}, {}
        for i, claim in sorted(claims.items()):
            admitted[i], reasons = admit_sources(claim, [s for s in sources if s.claim_id == i], protocol, cleared)
            dropped.update(reasons)
            packet = select_packet(claim, admitted[i], protocol)
            if packet.passages:
                packets[i] = packet
        donors = assign_donors(claims, packets, protocol)
        excluded = {i: Exclusion.NO_DONOR if i in packets
                    else Exclusion.NO_MATCHING_PASSAGE if admitted[i] else Exclusion.NO_SOURCE
                    for i in sorted(claims) if i not in donors}
        cases = tuple(Case(claims[i], packets[i], packets[d], claims[d].group)
                      for i, d in sorted(donors.items()))
        return cls(cases, dropped, excluded, protocol.max_length_ratio)

    def matching(self):
        """How comparable the two evidence arms are; safe to publish."""
        if not self.cases:
            return None
        ratios = [max(c.relevant.words, c.irrelevant.words) / min(c.relevant.words, c.irrelevant.words)
                  for c in self.cases]
        return {"mean_words_relevant": sum(c.relevant.words for c in self.cases) / len(ratios),
                "mean_words_irrelevant": sum(c.irrelevant.words for c in self.cases) / len(ratios),
                "largest_length_ratio": max(ratios),
                "most_uses_of_one_donor": max(Counter(c.irrelevant.claim_id for c in self.cases).values())}

    def token_matching(self, trials, tokens):
        """Actual prompt tokens per arm; word counts only approximate these."""
        count = {(t.claim_id, t.arm): tokens[t.id] for t in trials}
        # Subtracting the claim-only prompt leaves the tokens of the passages themselves.
        pairs = [[count[c.claim.id, arm] - count[c.claim.id, Arm.CLAIM_ONLY] for arm in (Arm.RELEVANT, Arm.IRRELEVANT)]
                 for c in self.cases]
        ratios = [max(p) / min(p) for p in pairs if min(p) > 0]
        return {"mean_prompt_tokens": {arm.value: sum(count[c.claim.id, arm] for c in self.cases) / len(pairs)
                                       for arm in Arm},
                "mean_passage_tokens_relevant_minus_irrelevant": sum(a - b for a, b in pairs) / len(pairs),
                "mean_passage_token_ratio": sum(ratios) / len(ratios) if ratios else None,
                "largest_passage_token_ratio": max(ratios, default=None),
                "cases_over_word_ratio_limit": sum(r > self.max_length_ratio for r in ratios)}

    def trials(self, instructions, protocol):
        """Every arm uses the same instructions; only the passages list changes."""
        result = []
        for case in self.cases:
            for arm in Arm:
                name = f"{protocol.order_seed}:{case.claim.id}:{arm.value}"
                trial_id = "E1-" + sha256(name.encode())[:16]
                passages = [{"label": f"P{n}", "text": p.text} for n, p in enumerate(case.passages(arm), 1)]
                body = {"id": trial_id, "claim": case.claim.text, "as_of": case.claim.as_of.isoformat(),
                        "passages": passages}
                result.append(Trial(trial_id, case.claim.id, arm, tuple(p["label"] for p in passages),
                                    instructions.strip() + "\n" + canonical(body).decode().strip()))
        return sorted(result, key=lambda t: t.id)   # hashed IDs also randomize the order


# --- Evaluation (the only code that receives labels) -------------------------

def recall_at_budget(key, p_true, budget):
    """Share of false claims caught when only the top `budget` share is reviewed.

    Tied claims are reviewed in random order, so this is the expected value.
    """
    slots = max(1, math.floor(len(key) * budget + 1e-9))
    false_total = sum(y == 0 for y in key.values())
    if not false_total:
        return None
    caught, remaining = 0.0, slots
    for value in sorted(set(p_true.values())):
        tied = [i for i in key if p_true[i] == value]
        taken = min(remaining, len(tied))
        caught += taken * sum(key[i] == 0 for i in tied) / len(tied)
        remaining -= taken
        if not remaining:
            break
    return caught / false_total


def decide(protocol, support, valid_fraction, contrasts):
    """Predeclared exploratory screen. Contrasts map a name to (estimate, lower, upper) AUC gains."""
    if min(support) < protocol.min_cases_per_class or min(valid_fraction.values()) < protocol.min_valid_fraction:
        return Decision.INVALID
    gains = [contrasts["relevant_minus_irrelevant"], contrasts["relevant_minus_claim_only"]]
    if all(lower > 0 and estimate >= protocol.useful_auc_gain for estimate, lower, _ in gains):
        return Decision.ADVANCE
    if any(upper < protocol.useful_auc_gain for *_, upper in gains):
        return Decision.NO_USEFUL_GAIN
    return Decision.INCONCLUSIVE


def evaluate(cohort, trials, replies, labels, protocol, settings):
    """Score frozen replies. `labels` maps claim ID to 1 (true) or 0 (false)."""
    if set(replies) != {t.id for t in trials}:
        raise ValueError("Every planned trial needs exactly one recorded reply or null")
    if not cohort.cases:
        return {"decision": Decision.INVALID.value, "false_claims": 0, "true_claims": 0}
    key = {c.claim.id: labels[c.claim.id] for c in cohort.cases}
    groups = {c.claim.id: c.claim.group for c in cohort.cases}
    forecasts = {(t.arm, t.claim_id): parse_forecast(replies[t.id], t.id, t.labels, settings) for t in trials}
    # An unusable reply gives the reviewer no ranking information: count it as 0.5.
    arms = {arm: {i: (f.p_true if (f := forecasts[arm, i]) else 0.5) for i in key} for arm in Arm}
    days = {c.claim.id: c.claim.as_of.toordinal() for c in cohort.cases}
    first, span = min(days.values()), max(days.values()) - min(days.values())
    date_only = {i: (d - first) / span if span else 0.5 for i, d in days.items()}

    def rows(p):
        return {i: {"p_true": v} for i, v in p.items()}

    def contrast(a, b):
        r = paired_intervals(key, rows(a), rows(b), groups, resamples=protocol.resamples,
                             seed=protocol.seed, confidence=protocol.confidence)
        return {m: {"estimate": r["point_estimates"][m], "interval": r["metrics"][m]["interval"]}
                for m in ("roc_auc", "brier")}

    contrasts = {
        "relevant_minus_irrelevant": contrast(arms[Arm.RELEVANT], arms[Arm.IRRELEVANT]),
        "relevant_minus_claim_only": contrast(arms[Arm.RELEVANT], arms[Arm.CLAIM_ONLY]),
        "irrelevant_minus_claim_only": contrast(arms[Arm.IRRELEVANT], arms[Arm.CLAIM_ONLY]),
        "relevant_minus_date_only": contrast(arms[Arm.RELEVANT], date_only)}
    # Date-only values are ranks, not probabilities, so their Brier loss is meaningless.
    del contrasts["relevant_minus_date_only"]["brier"]
    support = (sum(y == 0 for y in key.values()), sum(y == 1 for y in key.values()))
    valid = {arm.value: sum(forecasts[arm, i] is not None for i in key) / len(key) for arm in Arm}
    summary = {}
    for arm, p in arms.items():
        s = score(key, rows(p))
        summary[arm.value] = {
            "roc_auc": s["roc_auc"], "brier": s["brier"], "valid_fraction": valid[arm.value],
            "abstained_or_unusable": s["abstain"],
            "false_claim_recall_at_budget": recall_at_budget(key, p, protocol.review_budget),
            "cited_any_passage": sum(bool(f and f.cited) for i in key for f in [forecasts[arm, i]])}
    summary["date_only"] = {"roc_auc": score(key, rows(date_only))["roc_auc"],
                            "false_claim_recall_at_budget": recall_at_budget(key, date_only, protocol.review_budget)}
    gains = {name: (c["roc_auc"]["estimate"], *(c["roc_auc"]["interval"] or (None, None)))
             for name, c in contrasts.items()}
    if any(None in gain for gain in gains.values()):
        decision, presentation = Decision.INVALID, None
    else:
        decision = decide(protocol, support, valid, gains)
        # An observation only: it does not show that evidence adds nothing beyond presentation.
        presentation = gains["irrelevant_minus_claim_only"][1] > 0
    return {"decision": decision.value, "false_claims": support[0], "true_claims": support[1],
            "independent_groups": len(set(groups.values())), "presentation_effect_observed": presentation,
            "arms": summary, "contrasts": contrasts,
            "scope": "exploratory screen on development claims, not confirmation; "
                     "fact-checker-chosen sources, so not evidence about retrieval; "
                     "intervals treat the irrelevant-evidence assignment as fixed"}


# --- Files -------------------------------------------------------------------

def _dump(rows):
    return b"".join(canonical(r) for r in rows)


def _protocol_bytes():
    return (EXPERIMENT / "protocol.json").read_bytes()


def _protocol_document():
    return strict_json(_protocol_bytes().decode())


def _pinned(name):
    """Read an input only if it still matches the hash in the protocol."""
    entry = _protocol_document()["inputs"][name]
    raw = (ROOT / entry["path"]).read_bytes()
    if sha256(raw) != entry["sha256"]:
        raise ValueError(f"Input {name} differs from the protocol")
    return raw


def load_claims():
    """Development claims and allowed citations, from files that hold nothing else."""
    cited = {}
    for r in read_rows(_pinned("citations")):
        cited.setdefault(r["claim_id"], set()).add(url_key(r["url"]))
    return [Claim(r["id"], r["claim"], date.fromisoformat(r["as_of"]), r["group_id"],
                  frozenset(cited.get(r["id"], ()))) for r in read_rows(_pinned("claims"))]


def load_sources(folder):
    """Read sources.jsonl and check each retrieved document's bytes in documents/<sha256>."""
    raw = (Path(folder) / "sources.jsonl").read_bytes()
    sources = [Source(**{**r, "available_on": date.fromisoformat(r["available_on"])}) for r in read_rows(raw)]
    for source in sources:
        document = Path(folder) / "documents" / source.document_sha256
        require(document.is_file() and sha256(document.read_bytes()) == source.document_sha256,
                f"Retrieved document for {source.id} is missing or changed")
    return raw, sources


def collection_worklist():
    needed = {c.id: c.as_of.isoformat() for c in load_claims()}
    return [{**r, "needed_before": needed[r["claim_id"]]} for r in read_rows(_pinned("citations"))]


def build_plan(sources_folder, audit_sha256, flags):
    protocol = Protocol.load()
    raw, sources = load_sources(sources_folder)
    cohort = Cohort.build(load_claims(), sources, protocol, cleared_pages(sources_folder, flags, protocol))
    trials = cohort.trials(_pinned("prompt").decode(), protocol)
    for trial in trials:
        request_body({"id": trial.id, "prompt": trial.prompt}, _protocol_document()["model"])
    files = {
        "blind/requests.jsonl": _dump({"id": t.id, "prompt": t.prompt} for t in trials),
        "private/crosswalk.jsonl": _dump({"id": t.id, "claim_id": t.claim_id, "arm": t.arm.value} for t in trials),
        "private/flags.jsonl": flags}
    files["manifest.json"] = canonical({
        "protocol_sha256": sha256(_protocol_bytes()),
        "code_sha256": {name: sha256((ROOT / "veritaslab" / name).read_bytes()) for name in ANALYSIS_CODE},
        "sources_sha256": sha256(raw), "audit_sha256": audit_sha256,
        "files_sha256": {name: sha256(content) for name, content in files.items()},
        "cases": len(cohort.cases), "trials": len(trials),
        "enough_cases": len(cohort.cases) >= 2 * protocol.min_cases_per_class,
        "matching": cohort.matching(),
        "source_exclusions": dict(sorted(Counter(r.value for r in cohort.source_exclusions.values()).items())),
        "case_exclusions": dict(sorted(Counter(r.value for r in cohort.case_exclusions.values()).items()))})
    return protocol, cohort, trials, files


# --- Pages flagged only for their text, before the audit (no labels) -----------

def _flag_sheet(sources_folder, protocol):
    """One row per distinct page text that mentions a fact check and has no other fault."""
    as_of, pages = {c.id: c.as_of for c in load_claims()}, {}
    for s in load_sources(sources_folder)[1]:
        require(s.claim_id in as_of, "Source for an unknown claim")
        if (not is_fact_check_url(s.cited_url, protocol) and s.available_on < as_of[s.claim_id]
                and fact_check_mentions(s.text, protocol)):
            pages.setdefault(s.text_sha256, []).append(s)
    return _dump({"text_sha256": key, "documents": sorted({s.document_sha256 for s in same}),
                  "mentions": fact_check_mentions(same[0].text, protocol), "keep": None}
                 for key, same in sorted(pages.items()))


def write_flags(sources_folder, output):
    """Sheet for a person to separate menus and links from real fact-check findings."""
    sheet = _flag_sheet(sources_folder, Protocol.load())
    output = private_directory(output)
    write_private(output / "flags.jsonl", sheet)
    return {"pages_to_mark": len(read_rows(sheet)), "flag_sheet_sha256": sha256(sheet)}


def cleared_pages(sources_folder, flags, protocol):
    """Text hashes a person chose to keep. Every flagged page needs a decision."""
    rows = read_rows(flags)
    require(_dump({**r, "keep": None} for r in rows) == _flag_sheet(sources_folder, protocol),
            "Flag sheet does not match these sources; only `keep` may change")
    require(all(type(r["keep"]) is bool for r in rows), "Mark `keep` true or false for every flagged page")
    return frozenset(r["text_sha256"] for r in rows if r["keep"])


# --- Match-threshold audit, before freezing (no labels) ------------------------

def _reviewable(sources_folder, protocol, cleared):
    """Every source that passes the leakage, date and duplicate rules, in a hashed order."""
    raw, sources = load_sources(sources_folder)
    pairs = [(claim, s) for claim in load_claims()
             for s in admit_sources(claim, [s for s in sources if s.claim_id == claim.id], protocol, cleared)[0]]
    return raw, sources, sorted(pairs, key=lambda p: sha256(f"{protocol.order_seed}:audit:{p[1].id}".encode()))


def _audit_sheet(sources_folder, protocol, protocol_bytes, flags):
    cleared = cleared_pages(sources_folder, flags, protocol)
    raw, sources, pairs = _reviewable(sources_folder, protocol, cleared)
    sheet = _dump({"source_id": s.id, "claim": c.text, "closest_passage": closest_window(c, s, protocol)[1],
                   "document_sha256": s.document_sha256, "relevant": None} for c, s in pairs)
    receipt = {"sources_sha256": sha256(raw), "sheet_sha256": sha256(sheet), "rows": len(pairs),
               "protocol_sha256": sha256(protocol_bytes), "flags_sha256": sha256(flags),
               "flagged_pages_kept": len(cleared), "flagged_pages_dropped": len(read_rows(flags)) - len(cleared)}
    return sources, pairs, sheet, receipt, cleared


def _audit_protocol():
    """The parameters before any threshold decision."""
    return replace(Protocol.load(), min_claim_coverage=_protocol_document()["threshold_audit"]["primary"])


def _require_undecided():
    require(Protocol.load() == _audit_protocol(), "The audit must start from the primary threshold")


def write_audit(sources_folder, output, flags_folder):
    """Sheet for a person to mark real relevance. It hides the match scores and thresholds."""
    _require_undecided()
    raw_protocol, flags = _protocol_bytes(), (Path(flags_folder) / "flags.jsonl").read_bytes()
    *_, sheet, receipt, _ = _audit_sheet(sources_folder, _audit_protocol(), raw_protocol, flags)
    output = private_directory(output)
    for name, content in (("sheet.jsonl", sheet), ("receipt.json", canonical(receipt)),
                          ("protocol.json", raw_protocol), ("flags.jsonl", flags)):
        write_private(output / name, content)
    audit = _protocol_document()["threshold_audit"]
    return {**receipt, "rows_to_mark_first": min(audit["review_rows"], receipt["rows"])}


def required_marks(marks, audit):
    """The predeclared rows, in sheet order. Extra marks never count, so nobody can stop early or pick rows."""
    first = marks[:audit["review_rows"]]
    require(all(m is not None for _, m in first), f"Mark every one of the first {len(first)} rows")
    if len(first) == len(marks) or sum(m for _, m in first) >= audit["min_relevant"]:
        return dict(first)
    require(all(m is not None for _, m in marks),
            f"Fewer than {audit['min_relevant']} relevant sources so far: mark the whole sheet")
    return dict(marks)


def choose_threshold(options, relevant, audit):
    """Predeclared rule. `check_audit` separately stops E1 if no source was relevant."""
    (option,) = [o for o in options if o["min_claim_coverage"] == audit["primary"]]
    if option["class_minimum_impossible"]:
        return audit["fallback"]
    if not relevant:
        return None
    too_strict = option["relevant_sources_rejected"] > audit["max_relevant_rejected"] * relevant
    return audit["fallback"] if too_strict else audit["primary"]


def audit_report(sources_folder, audit_folder):
    """Coverage and attrition at each candidate threshold. Never uses verdicts or model output."""
    folder, protocol, audit = Path(audit_folder), _audit_protocol(), _protocol_document()["threshold_audit"]
    sources, pairs, sheet, receipt, cleared = _audit_sheet(
        sources_folder, protocol, *((folder / name).read_bytes() for name in ("protocol.json", "flags.jsonl")))
    require(strict_json((folder / "receipt.json").read_text()) == receipt,
            "Audit sheet was made from other sources, page decisions or protocol")
    review = (folder / "sheet.jsonl").read_bytes()
    rows = read_rows(review)
    require(_dump({**r, "relevant": None} for r in rows) == sheet, "Only `relevant` may change in the audit sheet")
    marks = [(r["source_id"], r["relevant"]) for r in rows]
    require(all(m is None or type(m) is bool for _, m in marks), "`relevant` must be true, false or null")
    used = required_marks(marks, audit)
    claims, shared = load_claims(), {s.id: closest_window(c, s, protocol)[0] for c, s in pairs}
    relevant, other = ({i for i, m in used.items() if m is value} for value in (True, False))
    result = []
    for threshold in audit["min_claim_coverage"]:
        option = replace(protocol, min_claim_coverage=threshold)
        kept = {s.id for c, s in pairs if shared[s.id] >= shared_terms_needed(c, option)}
        cohort = Cohort.build(claims, sources, option, cleared)
        result.append({
            "min_claim_coverage": threshold, "sources_kept": len(kept), "sources_rejected": len(pairs) - len(kept),
            "relevant_sources_rejected": len(relevant - kept), "irrelevant_sources_kept": len(other & kept),
            "claims_with_passages": sum(r is not Exclusion.NO_MATCHING_PASSAGE and r is not Exclusion.NO_SOURCE
                                        for r in cohort.case_exclusions.values()) + len(cohort.cases),
            "cases": len(cohort.cases),
            "case_exclusions": dict(sorted(Counter(r.value for r in cohort.case_exclusions.values()).items())),
            # Fewer cases than this cannot give both classes the minimum, whatever the labels are.
            "class_minimum_impossible": len(cohort.cases) < 2 * protocol.min_cases_per_class})
    # The same at every threshold: these exclusions come before matching.
    lost = dict(sorted(Counter(r.value for r in cohort.source_exclusions.values()).items()))
    return {**receipt, "source_exclusions": lost, "review_sha256": sha256(review), "rows_used": len(used),
            "relevant_in_rows_used": len(relevant), "thresholds": result,
            "threshold_to_freeze": choose_threshold(result, len(relevant), audit)}


def decide_threshold(sources_folder, audit_folder):
    """Record the audit decision once."""
    _require_undecided()
    require((Path(audit_folder) / "protocol.json").read_bytes() == _protocol_bytes(),
            "Protocol changed since the sheet")
    decision = canonical(audit_report(sources_folder, audit_folder))
    write_private(Path(audit_folder) / "decision.json", decision)
    return {**strict_json(decision.decode()), "audit_sha256": sha256(decision)}


def check_audit(sources_folder, audit_folder, audit_sha256):
    """Allow planning only with the audited sources, protocol and threshold."""
    folder = Path(audit_folder)
    raw = (folder / "decision.json").read_bytes()
    require(sha256(raw) == audit_sha256, "Audit decision is not the registered one")
    require(canonical(audit_report(sources_folder, folder)) == raw, "Audit decision does not follow from its files")
    decision = strict_json(raw.decode())
    # Checked apart from the threshold: too few cases can still pick the fallback.
    require(decision["relevant_in_rows_used"] > 0, "The audit found no relevant source, so E1 stops")
    chosen = decision["threshold_to_freeze"]
    expected = strict_json((folder / "protocol.json").read_text())
    expected["parameters"]["min_claim_coverage"] = chosen
    require(canonical(strict_json(_protocol_bytes().decode())) == canonical(expected),
            f"Protocol must be the audited one with min_claim_coverage {chosen}")


def write_plan(sources_folder, output, audit_folder, audit_sha256):
    check_audit(sources_folder, audit_folder, audit_sha256)
    flags = (Path(audit_folder) / "flags.jsonl").read_bytes()
    *_, files = build_plan(sources_folder, audit_sha256, flags)
    output = private_directory(output)
    for folder in ("blind", "private"):
        private_directory(output / folder)
    for name, raw in files.items():
        write_private(output / name, raw)
    return {**strict_json(files["manifest.json"].decode()), "plan_sha256": sha256(files["manifest.json"])}


def rebuild_plan(sources_folder, plan):
    """Rebuild a written plan. `check_plan` then proves it is the registered one, audit hash included."""
    return build_plan(sources_folder, strict_json((Path(plan) / "manifest.json").read_text())["audit_sha256"],
                      (Path(plan) / "private/flags.jsonl").read_bytes())


def check_plan(plan, files, plan_sha256):
    require(sha256(files["manifest.json"]) == plan_sha256, "Plan is not the registered one")
    for name, raw in files.items():
        require((Path(plan) / name).read_bytes() == raw, f"Plan file {name} differs from its frozen inputs")


def _load_labels():
    return {r["id"]: r["true"] for r in read_rows(_pinned("labels"))}


def attest_support(sources_folder, plan, plan_sha256):
    """Curator step: record only whether both classes reach the minimum, not the counts."""
    protocol, cohort, _, files = rebuild_plan(sources_folder, plan)
    check_plan(plan, files, plan_sha256)
    labels = _load_labels()
    counts = Counter(labels[c.claim.id] for c in cohort.cases)
    result = {"plan_sha256": plan_sha256, "minimum_per_class": protocol.min_cases_per_class,
              "sufficient": min(counts[0], counts[1]) >= protocol.min_cases_per_class}
    write_private(Path(plan) / "private/support.json", canonical(result))
    return result


def score_run(sources_folder, plan, run, plan_sha256, stage_sha256):
    """Score a completed run. Labels are opened only after every receipt checks out."""
    protocol, cohort, trials, files = rebuild_plan(sources_folder, plan)
    check_plan(plan, files, plan_sha256)
    settings = _protocol_document()["model"]
    code = {name: (EXPERIMENT if "/" not in name else ROOT) / name for name in
            ("driver.py", "protocol.json", "veritaslab/__init__.py", "veritaslab/runner.py",
             "veritaslab/evidence_run.py")}
    staged = stage_files(plan, code, _protocol_document(), sha256(_protocol_bytes()),
                         plan_sha256)
    require(sha256(staged["stage.json"]) == stage_sha256, "Stage is not the registered one")
    requests = load_requests(files["blind/requests.jsonl"], strict_json(files["manifest.json"].decode()), settings)
    replies, tokens = verify_run(run, requests, stage_sha256, settings)
    return {**evaluate(cohort, trials, replies, _load_labels(), protocol, settings),
            "matching": cohort.matching(), "token_matching": cohort.token_matching(trials, tokens),
            **{name: strict_json(files["manifest.json"].decode())[name]
               for name in ("source_exclusions", "case_exclusions")},
            "plan_sha256": plan_sha256, "stage_sha256": stage_sha256,
            "run_summary_sha256": sha256((Path(run) / "summary.json").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worklist", help="list cited URLs to collect")
    flags = commands.add_parser("flag-sheet", help="list pages whose text mentions a fact check, for a person to judge")
    sheet = commands.add_parser("audit-sheet", help="list passages for a person to mark as relevant or not")
    audit = commands.add_parser("audit", help="settle the match threshold without labels")
    planning = commands.add_parser("plan", help="freeze requests from collected sources")
    support = commands.add_parser("attest", help="curator: confirm both classes are large enough")
    scoring = commands.add_parser("score", help="score a completed run once")
    for command in (flags, sheet, audit, planning, support, scoring):
        command.add_argument("--sources", type=Path, required=True, help="folder with sources.jsonl and documents/")
    for command in (flags, sheet, planning):
        command.add_argument("--output", type=Path, required=True)
    sheet.add_argument("--flags", type=Path, required=True, help="folder with the completed flags.jsonl")
    for command in (audit, planning):
        command.add_argument("--audit", type=Path, required=True, help="folder with the completed sheet.jsonl")
    planning.add_argument("--audit-sha256", required=True, help="the hash registered after the audit")
    for command in (support, scoring):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True, help="the hash registered after planning")
    scoring.add_argument("--run", type=Path, required=True)
    scoring.add_argument("--stage-sha256", required=True, help="the hash registered after staging")
    args = parser.parse_args()
    if args.command == "worklist":
        print(_dump(collection_worklist()).decode(), end="")
        return
    if args.command == "flag-sheet":
        result = write_flags(args.sources, args.output)
    elif args.command == "audit-sheet":
        result = write_audit(args.sources, args.output, args.flags)
    elif args.command == "audit":
        result = decide_threshold(args.sources, args.audit)
    elif args.command == "plan":
        result = write_plan(args.sources, args.output, args.audit, args.audit_sha256)
    elif args.command == "attest":
        result = attest_support(args.sources, args.plan, args.plan_sha256)
    else:
        result = score_run(args.sources, args.plan, args.run, args.plan_sha256, args.stage_sha256)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
