"""E1 domain model: does relevant evidence improve the ranking of claims for review?

Offline only: this module never fetches a source or calls a model. Planning sees
claims, opaque group IDs and source text; only `evaluate` receives labels.
See experiments/evidence-v1/README.md for the protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date
from enum import Enum
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from .metrics import paired_intervals, score
from .runner import canonical, sha256, strict_json, write_exclusive

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/evidence-v1"


# --- Value objects -----------------------------------------------------------

class Arm(str, Enum):
    CLAIM_ONLY = "claim_only"
    IRRELEVANT = "irrelevant_evidence"
    RELEVANT = "relevant_evidence"


class Exclusion(str, Enum):
    """Why a source or a whole case is not admitted. Never depends on a label."""
    FACT_CHECK = "fact_check_source"
    NOT_BEFORE_CLAIM = "not_available_before_claim"
    NO_MATCHING_PASSAGE = "no_matching_passage"
    NO_SOURCE = "case_has_no_admissible_source"
    NO_DONOR = "case_has_no_irrelevant_donor"


class Decision(str, Enum):
    INVALID = "invalid_run"
    ADVANCE = "advance_to_new_confirmatory_set"
    PRESENTATION_ARTIFACT = "stop_presentation_artifact"
    NO_USEFUL_GAIN = "stop_no_useful_gain"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    as_of: date
    group: str      # related speaker/event component; opaque and label-free


@dataclass(frozen=True)
class Source:
    id: str
    claim_id: str
    url: str
    available_on: date
    availability_basis: str     # how the date is known, never "assumed"
    text: str

    BASES = ("archive_capture", "stated_publication")

    def __post_init__(self):
        if self.availability_basis not in self.BASES:
            raise ValueError("Source availability must be documented")
        if not self.text.strip() or not urlsplit(self.url).hostname:
            raise ValueError("Source needs text and an absolute URL")


@dataclass(frozen=True)
class Passage:
    source_id: str
    available_on: date
    text: str


@dataclass(frozen=True)
class Packet:
    """The passages mechanically selected for one claim."""
    claim_id: str
    passages: tuple[Passage, ...]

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
class Forecast:
    p_true: float
    cited: tuple[str, ...]


@dataclass(frozen=True)
class Protocol:
    max_passages: int
    window_words: int
    window_stride: int
    bm25_k1: float
    bm25_b: float
    max_donor_uses: int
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

STOPWORDS = frozenset("a an and are as at be been by for from had has have he her his in is it its of on or "
                      "our she that the their there they this to was we were who will with you".split())


def terms(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def is_fact_check(url, text, protocol):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return (any(host == h or host.endswith("." + h) for h in protocol.fact_check_hosts)
            or re.search(protocol.fact_check_pattern, parts.path + "\n" + text, re.I) is not None)


def source_exclusion(source, claim, protocol):
    if is_fact_check(source.url, source.text, protocol):
        return Exclusion.FACT_CHECK
    if source.available_on >= claim.as_of:
        return Exclusion.NOT_BEFORE_CLAIM
    return None


def _windows(text, protocol):
    words = text.split()
    last = max(len(words) - protocol.window_words, 0)
    starts = [*range(0, last, protocol.window_stride), last]
    return [" ".join(words[s:s + protocol.window_words]) for s in starts]


def select_packet(claim, sources, protocol):
    """BM25 over fixed windows; keep the best window per source, then the best sources."""
    windows = [(s, w, Counter(terms(w))) for s in sources for w in _windows(s.text, protocol)]
    query = set(terms(claim.text))
    frequency = Counter(t for _, _, counts in windows for t in query & counts.keys())
    average = sum(sum(c.values()) for _, _, c in windows) / len(windows) if windows else 0
    best = {}
    for position, (source, text, counts) in enumerate(windows):
        norm = protocol.bm25_k1 * (1 - protocol.bm25_b + protocol.bm25_b * sum(counts.values()) / (average or 1))
        value = sum(math.log(1 + (len(windows) - frequency[t] + 0.5) / (frequency[t] + 0.5))
                    * counts[t] * (protocol.bm25_k1 + 1) / (counts[t] + norm)
                    for t in sorted(query & counts.keys()))
        rank = (-value, position)
        if value > 0 and (source.id not in best or rank < best[source.id][0]):
            best[source.id] = rank, Passage(source.id, source.available_on, text)
    chosen = sorted(best.items(), key=lambda item: (item[1][0][0], item[0]))[:protocol.max_passages]
    return Packet(claim.id, tuple(passage for _, (_, passage) in chosen))


def _claim_coverage(claim, packet):
    wanted = set(terms(claim.text))
    return len(wanted & packet.terms) / len(wanted) if wanted else 0.0


def assign_donors(claims, packets, protocol):
    """Match each claim to an unrelated, equally available packet of similar length.

    The earliest claims have the fewest possible donors, so they choose first.
    """
    uses, donors = Counter(), {}
    for claim in sorted((claims[i] for i in packets), key=lambda c: (c.as_of, c.id)):
        own = packets[claim.id]
        candidates = [
            (uses[i], abs(packet.words - own.words), sha256(f"{protocol.order_seed}:{claim.id}:{i}".encode()), i)
            for i, packet in packets.items()
            if claims[i].group != claim.group and uses[i] < protocol.max_donor_uses
            and packet.available_before(claim.as_of)
            and _claim_coverage(claim, packet) < _claim_coverage(claim, own)]
        if candidates:
            donors[claim.id] = min(candidates)[-1]
            uses[donors[claim.id]] += 1
    return donors


@dataclass(frozen=True)
class Cohort:
    cases: tuple[Case, ...]
    source_exclusions: dict[str, Exclusion]
    case_exclusions: dict[str, Exclusion]

    @classmethod
    def build(cls, claims, sources, protocol):
        claims = {c.id: c for c in claims}
        if len({s.id for s in sources}) != len(sources) or any(s.claim_id not in claims for s in sources):
            raise ValueError("Duplicate source or source for an unknown claim")
        dropped, packets = {}, {}
        admitted = {i: [] for i in claims}
        for source in sorted(sources, key=lambda s: s.id):
            reason = source_exclusion(source, claims[source.claim_id], protocol)
            if reason:
                dropped[source.id] = reason
            else:
                admitted[source.claim_id].append(source)
        for i, own in sorted(admitted.items()):
            packet = select_packet(claims[i], own, protocol)
            if packet.passages:
                packets[i] = packet
        donors = assign_donors(claims, packets, protocol)
        excluded = {i: Exclusion.NO_DONOR if i in packets
                    else Exclusion.NO_MATCHING_PASSAGE if admitted[i] else Exclusion.NO_SOURCE
                    for i in sorted(claims) if i not in donors}
        cases = tuple(Case(claims[i], packets[i], packets[d], claims[d].group)
                      for i, d in sorted(donors.items()))
        return cls(cases, dropped, excluded)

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


def parse_forecast(raw, trial):
    """Return None for any malformed reply; replies are never repaired or retried."""
    try:
        row = strict_json(raw)
        if set(row) != {"id", "p_true", "cited_passages", "reason"} or row["id"] != trial.id:
            return None
        p, cited, reason = row["p_true"], row["cited_passages"], row["reason"]
        if (type(p) not in (int, float) or not 0 <= p <= 1 or not isinstance(reason, str) or not reason.strip()
                or not isinstance(cited, list) or len(set(cited)) != len(cited)
                or not set(cited) <= set(trial.labels)):
            return None
        return Forecast(float(p), tuple(cited))
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None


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
    """Predeclared rule. Contrasts map a name to its (lower, upper) AUC interval."""
    if min(support) < protocol.min_cases_per_class or min(valid_fraction.values()) < protocol.min_valid_fraction:
        return Decision.INVALID
    over_irrelevant = contrasts["relevant_minus_irrelevant"]
    over_claim = contrasts["relevant_minus_claim_only"]
    if over_irrelevant[0] > 0 and over_claim[0] > 0:
        return Decision.ADVANCE
    if contrasts["irrelevant_minus_claim_only"][0] > 0:
        return Decision.PRESENTATION_ARTIFACT
    if min(over_irrelevant[1], over_claim[1]) < protocol.useful_auc_gain:
        return Decision.NO_USEFUL_GAIN
    return Decision.INCONCLUSIVE


def evaluate(cohort, trials, replies, labels, protocol):
    """Score frozen replies. `labels` maps claim ID to 1 (true) or 0 (false)."""
    if set(replies) != {t.id for t in trials}:
        raise ValueError("Every planned trial needs exactly one recorded reply or null")
    key = {c.claim.id: labels[c.claim.id] for c in cohort.cases}
    groups = {c.claim.id: c.claim.group for c in cohort.cases}
    forecasts = {(t.arm, t.claim_id): parse_forecast(replies[t.id], t) for t in trials}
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
    intervals = {name: c["roc_auc"]["interval"] for name, c in contrasts.items()}
    if any(i is None for i in intervals.values()):
        decision = Decision.INVALID
    else:
        decision = decide(protocol, support, valid, intervals)
    return {"decision": decision.value, "false_claims": support[0], "true_claims": support[1],
            "arms": summary, "contrasts": contrasts,
            "scope": "development only; fact-checker-chosen sources are an upper bound on retrieval"}


# --- Files -------------------------------------------------------------------

def _rows(raw):
    return [strict_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _dump(rows):
    return b"".join(canonical(r) for r in rows)


def _pinned(name, experiment=EXPERIMENT):
    """Read an input only if it still matches the hash in the protocol."""
    entry = strict_json((experiment / "protocol.json").read_text())["inputs"][name]
    raw = (ROOT / entry["path"]).read_bytes()
    if sha256(raw) != entry["sha256"]:
        raise ValueError(f"Input {name} differs from the protocol")
    return raw


def load_claims():
    """Development claims only, without opening the evidence key."""
    groups = {r["id"]: r["group_id"] for r in _rows(_pinned("groups"))}
    development = {r["id"] for r in _rows(_pinned("split")) if r["split"] == "development"}
    if set(groups) != development:
        raise ValueError("Groups must cover exactly the development split")
    return [Claim(r["id"], r["claim"], date.fromisoformat(r["as_of"]), groups[r["id"]])
            for r in _rows(_pinned("claims")) if r["id"] in development]


def load_sources(raw):
    return [Source(**{**r, "available_on": date.fromisoformat(r["available_on"])}) for r in _rows(raw)]


def collection_worklist(protocol):
    """Cited URLs to collect. The audit also holds verdicts; only ID and URLs are kept."""
    development = {c.id: c for c in load_claims()}
    for row in sorted(_rows(_pinned("cited_urls")), key=lambda r: r["id"]):
        if row["id"] in development:
            for url in sorted(set(row["cited_urls"] or [])):
                if urlsplit(url).hostname and not is_fact_check(url, "", protocol):
                    yield {"claim_id": row["id"], "url": url,
                           "needed_before": development[row["id"]].as_of.isoformat()}


def _build(sources_raw):
    protocol = Protocol.load()
    cohort = Cohort.build(load_claims(), load_sources(sources_raw), protocol)
    return protocol, cohort, cohort.trials(_pinned("prompt").decode(), protocol)


def _plan_files(sources_raw):
    _, cohort, trials = _build(sources_raw)
    files = {
        "blind/requests.jsonl": _dump({"id": t.id, "prompt": t.prompt} for t in trials),
        "private/crosswalk.jsonl": _dump({"id": t.id, "claim_id": t.claim_id, "arm": t.arm.value} for t in trials)}
    manifest = {
        "protocol_sha256": sha256((EXPERIMENT / "protocol.json").read_bytes()),
        "code_sha256": sha256(Path(__file__).read_bytes()), "sources_sha256": sha256(sources_raw),
        "files_sha256": {name: sha256(raw) for name, raw in files.items()},
        "cases": len(cohort.cases), "trials": len(trials),
        "source_exclusions": dict(sorted(Counter(r.value for r in cohort.source_exclusions.values()).items())),
        "case_exclusions": dict(sorted(Counter(r.value for r in cohort.case_exclusions.values()).items()))}
    return {**files, "manifest.json": canonical(manifest)}


def write_plan(sources_path, output):
    files = _plan_files(Path(sources_path).read_bytes())
    output = Path(output)
    for folder in ("blind", "private"):
        (output / folder).mkdir(parents=True)       # never overwrite an earlier plan
    for name, raw in files.items():
        write_exclusive(output / name, raw)
    return strict_json(files["manifest.json"].decode())


def score_run(sources_path, plan, replies_path):
    """Rebuild the plan, confirm it is the frozen one, and only then open the labels."""
    sources_raw = Path(sources_path).read_bytes()
    for name, raw in _plan_files(sources_raw).items():
        if (Path(plan) / name).read_bytes() != raw:
            raise ValueError(f"Plan file {name} differs from its frozen inputs")
    protocol, cohort, trials = _build(sources_raw)
    replies_raw = Path(replies_path).read_bytes()
    recorded = _rows(replies_raw)
    replies = {r["id"]: r["response"] for r in recorded}
    if len(replies) != len(recorded):
        raise ValueError("Duplicate reply")
    labels = {r["id"]: r["true"] for r in _rows(_pinned("labels"))}
    return {**evaluate(cohort, trials, replies, labels, protocol),
            "replies_sha256": sha256(replies_raw),
            "plan_sha256": sha256((Path(plan) / "manifest.json").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worklist", help="list cited URLs to collect")
    plan = commands.add_parser("plan", help="freeze requests from collected sources")
    plan.add_argument("--sources", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score", help="score recorded replies once")
    scoring.add_argument("--sources", type=Path, required=True)
    scoring.add_argument("--plan", type=Path, required=True)
    scoring.add_argument("--replies", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worklist":
        for row in collection_worklist(Protocol.load()):
            print(canonical(row).decode(), end="")
    elif args.command == "plan":
        print(json.dumps(write_plan(args.sources, args.output), indent=2, sort_keys=True))
    else:
        print(json.dumps(score_run(args.sources, args.plan, args.replies), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
