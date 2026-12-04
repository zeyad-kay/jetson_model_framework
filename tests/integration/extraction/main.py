"""Integration test for the LLM extraction service (llm_extraction_service), on its own.

Creates a session for the extraction service, then writes
extraction/inputs/segments.json into <session>/transcript/segments.json one segment
at a time, --interval seconds apart, the way the ASR service writes closed
segments (the whole list so far, replaced atomically). After the last segment
it marks the file complete (segments.json.done, as the ASR does), waits for the
service to finish (it extracts what is left, then marks extractions/extractions.done, which
must say {"status": "ok"}), and checks:

    extractions/<category>.json       one per category: its records, [{"segment",
                                      "extractions": [{...}, ...]}, ...], one per input
                                      segment that added something, in segment order,
                                      none empty; not all empty; every quote time
                                      inside its record's segment
    extractions/medications.json      its records hold actions: a new administration
                                      ("given", "started") has its own id, and an update
                                      ("update", "rate_changed", "stopped") names an
                                      administration of an earlier segment by its ref
    extractions/medication_administrations.json
                                      each administration once, merged from those actions
    extractions/progress.json         the last input segment's id, start and end

Then it logs a score that never fails the test. It compares all the extracted items
with extraction/ground_truth/<category>.json, which holds records like the service's
(segment numbers follow inputs/segments.json), and medications by administration, from
ground_truth/medication_administrations.json (schema.merge_medications of its
medications.json), as the service writes them. Items are paired one to one, best
candidates first: two items can pair when a quote of each says the same thing (their words
overlap, Jaccard >= 0.5, or the shorter quote lies 80% inside the longer: the ground truth
often quotes the whole sentence where the model quotes the phrase; a shorter quote of under
4 words only so between items of the same kind) at about the same time (the quotes' spans,
estimated from their times and lengths, overlap: the same words said at another moment are
another mention), or, where either has no quotes, when the kind is the same. Per category,
the score counts the ground-truth items paired (recall), the extracted items paired
(precision), and how often a pair agrees on the kind (KIND_FIELDS: the entity, a medication's standard name, an
intervention's category) and on the value (vital signs, demographics: their numbers,
or for sex its words; medications: the dose, each administration's merged state, with
the quotes of all its actions). Empty items are ignored. Unparseable replies
and the service's validation errors (invalid items and quotes not found in the
transcript, both dropped) are reported from its log. The score and those counts are written
to extractions/metrics.json, next to the extractions: per category and over all of them
("all"), the counts above with precision, recall, F1, and kind and value agreement, and
the service's counts under "service". --score writes it too.

Every category is validated by the service (llm_extraction_service/schema.py), so every
quote is a {"text", "time"} object.

    docker compose run --rm llm_extraction_test
    docker compose run --rm llm_extraction_test --interval 0       # write all segments at once
    docker compose run --rm llm_extraction_test --score /sessions/<id>   # only score an earlier session
    python tests/integration/extraction/main.py --dry-run

Exits non-zero if any check fails. See harness.py for how it runs.
"""

import argparse
import functools
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tests/integration, for harness.py
import harness  # noqa: E402
from testlog import fail, log  # noqa: E402

SEGMENTS = HERE / "inputs" / "segments.json"
GROUND_TRUTH = HERE / "ground_truth"

# The categories the service writes a <category>.json for (llm_extraction_service/model.py);
# Each a list of items, in the service's output and in the ground truth.
CATEGORIES: tuple[str, ...] = ("medications", "interventions", "vital_signs", "mechanism_of_injury", "demographics", "medical_history",
              "patient_condition")

# Scoring: two quotes count as the same mention when their words overlap at least QUOTE_MATCH
# (Jaccard), or when the shorter has at least QUOTE_CONTAINED of its words in the longer.
# Jaccard alone fails a tight quote of a long sentence ("43-year-old male, about 80 kg" in
# the sentence around it: 7/17). A shorter quote of under QUOTE_CONTAINED_WORDS words
# ("my jaw", "chest") is contained in many sentences, so it matches that way only between
# items of the same kind.
QUOTE_MATCH = 0.5
QUOTE_CONTAINED = 0.8
QUOTE_CONTAINED_WORDS = 4
# Two quotes are also only the same mention when they were said at about the same time: their
# spans overlap, each running from its time (where it starts in the transcript) for
# QUOTE_SECONDS_PER_WORD a word, widened by QUOTE_TIME_SLACK on either side. Without this, quotes
# of different moments that share their phrasing match ("Roc 100 milligrams IV push." and
# "Ketamine 100 milligrams IV push, go ahead.", 80 s apart). The span is a generous estimate,
# since a tight quote can start well into a long one ("Sugar's 5.6" 19 s into a 31-word list
# of vitals).
QUOTE_SECONDS_PER_WORD = 0.7
QUOTE_TIME_SLACK = 5.0
# The field naming each category's kind of item, compared for matched items and preferred when
# matching: the entity, except where it is free text and another field is the fixed one.
KIND_FIELDS = {"medications": "standard_name", "interventions": "category"}
# The field holding each category's value, compared for matched items (None: no single value).
VALUE_FIELDS = {"medications": ("dose", "dose_unit"), "vital_signs": ("value",), "demographics": ("value",)}


def load_segments(path: Path) -> list[dict]:
    segments = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(segments, list) or not segments:
        fail(f"{path} has no segments")
    return sorted(segments, key=lambda s: s["segment_id"])


def segments_feed(segments: list[dict], interval: float) -> harness.Feed:
    """Writes the segments into <session>/transcript/segments.json one at a time, like the ASR."""
    def feed(session_dir: Path) -> tuple[bool, str]:
        path = session_dir / "transcript" / "segments.json"
        harness.write_json_atomic(path, [])  # the ASR writes an empty list when the session starts
        for n in range(1, len(segments) + 1):
            time.sleep(interval)
            harness.write_json_atomic(path, segments[:n])
            seg = segments[n - 1]
            log.info(f"wrote segment {seg['segment_id']} ({seg['start']:.1f}-{seg['end']:.1f}s, "
                     f"{len(seg.get('text') or [])} words)")
        harness.write_done(path)  # as the ASR does once it has written its last segment
        return True, f"wrote {len(segments)} segments to transcript/segments.json"
    return feed


def read_json(path: Path) -> Any:
    """The JSON in path; None if it is missing or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


ADMINISTRATIONS = "medication_administrations"


def load_extractions(directory: Path) -> dict:
    """{category: records} from extractions/<category>.json, and the medication administrations
    (extractions/medication_administrations.json, when there is one); a missing or unreadable
    file counts as empty."""
    out = {c: read_json(directory / f"{c}.json") or [] for c in CATEGORIES}
    if (directory / f"{ADMINISTRATIONS}.json").is_file():
        out[ADMINISTRATIONS] = read_json(directory / f"{ADMINISTRATIONS}.json") or []
    return out


def bad_categories(extractions: Any) -> list[str]:
    """Categories missing or not a list of records, {"segment": int, "extractions": [{...}, ...]}."""
    if not isinstance(extractions, dict):
        return list(CATEGORIES)
    def is_record(r: Any) -> bool:
        return (isinstance(r, dict) and isinstance(r.get("segment"), int)
                and isinstance(r.get("extractions"), list) and all(isinstance(it, dict) for it in r["extractions"]))
    return [c for c in CATEGORIES
            if not (isinstance(extractions.get(c), list) and all(is_record(r) for r in extractions[c]))]


def extracted(extractions: dict, category: str) -> list[dict]:
    """All the items of a category's records, in order. For medications, the administrations
    when there are any (each with all its actions' quotes), since the records hold actions."""
    if category == "medications" and ADMINISTRATIONS in extractions:
        return [a for a in extractions[ADMINISTRATIONS] if isinstance(a, dict)]
    return [it for r in extractions.get(category) or [] for it in r.get("extractions") or [] if isinstance(it, dict)]


def quotes(item: dict) -> list[str | None]:
    """An item's quotes as text, whether each is text or a {"text", "time"} object."""
    return [q.get("text") if isinstance(q, dict) else q for q in item.get("quotes") or []]


def item_times(item: dict) -> list:
    """An item's times: its "times", or its quotes' times."""
    if "times" in item:
        return list(item["times"] or [])
    return [q.get("time") for q in item.get("quotes") or [] if isinstance(q, dict)]


def value_of(item: dict, fields: tuple[str, ...]) -> frozenset[str]:
    """What item says for fields (a blood pressure's systolic and diastolic as well): its
    numbers when it has any ("140/89 mmHg" and 140, 89 agree), else its words."""
    text = " ".join(str(item.get(f) or "") for f in (*fields, "systolic", "diastolic"))
    nums = frozenset(str(float(n)) for n in re.findall(r"\d+(?:\.\d+)?", text))
    return nums or words(text)


def words(text: Any) -> frozenset[str]:
    """The lowercase alphanumeric words of text, as a set."""
    return frozenset(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def quote_span(quote: Any) -> tuple[float, float] | None:
    """When a quote was said, widened by QUOTE_TIME_SLACK (see QUOTE_SECONDS_PER_WORD); None if it
    has no time."""
    t = quote.get("time") if isinstance(quote, dict) else None
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        return None
    return t - QUOTE_TIME_SLACK, t + len(words(quote.get("text"))) * QUOTE_SECONDS_PER_WORD + QUOTE_TIME_SLACK


def quote_match(a: dict, b: dict, category: str = "") -> tuple[float, float] | None:
    """How well item a's and item b's quotes say the same: among the pairs of a quote of a and a
    quote of b that count as the same mention (their words, see QUOTE_MATCH, and their times, see
    QUOTE_SECONDS_PER_WORD), the best word overlap (Jaccard) and the smallest gap between their
    times (inf where a quote has no time); None if no pair does."""
    same_kind = bool(name(a, category)) and name(a, category) == name(b, category)
    best = None
    for qa in a.get("quotes") or []:
        wa = words(qa.get("text") if isinstance(qa, dict) else qa)
        for qb in b.get("quotes") or []:
            wb = words(qb.get("text") if isinstance(qb, dict) else qb)
            if not (wa and wb):
                continue
            shared, shorter = len(wa & wb), min(len(wa), len(wb))
            jaccard = shared / len(wa | wb)
            contained = shared / shorter >= QUOTE_CONTAINED and (shorter >= QUOTE_CONTAINED_WORDS or same_kind)
            if not (jaccard >= QUOTE_MATCH or contained):
                continue
            sa, sb = quote_span(qa), quote_span(qb)
            if sa is not None and sb is not None:
                if sa[1] < sb[0] or sb[1] < sa[0]:
                    continue  # said at different times
                gap = abs(qa["time"] - qb["time"])
            else:
                gap = float("inf")
            if best is None or (jaccard, -gap) > (best[0], -best[1]):
                best = (jaccard, gap)
    return best


def name(item: dict, category: str = "") -> frozenset[str]:
    """The words naming an item's kind (KIND_FIELDS, else its entity)."""
    return words(item.get(KIND_FIELDS.get(category, "entity")))


def has_quotes(item: dict) -> bool:
    return any(words(q) for q in quotes(item))


def scorable(item: dict, category: str = "") -> bool:
    """False for empty items, e.g. a mechanism_of_injury of {"entity": "", "quotes": []}."""
    return bool(name(item, category) or has_quotes(item))


def match(truth: list[dict], extracted: list[dict], category: str = "") -> list[tuple[dict, dict]]:
    """Pairs ground-truth items with extracted items, one to one: each item is in at most one
    pair. Items pair when a quote of each says the same thing at about the same time (see
    quote_match). The candidate pairs are taken best first: the same kind first (one utterance
    often gives several items, e.g. a set of vitals, all quoting it), then the largest word
    overlap, then the closest times, then the items' order. Then the items left over pair by kind
    where either has no quotes, in order."""
    candidates = []
    for i, t in enumerate(truth):
        kind = name(t, category)
        for j, e in enumerate(extracted):
            m = quote_match(t, e, category)
            if m is not None:
                same_kind = bool(kind) and kind == name(e, category)
                candidates.append(((not same_kind, -m[0], m[1], i, j), i, j))
    candidates.sort()
    paired: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in candidates:
        if i not in paired and j not in used:
            paired[i] = j
            used.add(j)
    for i, t in enumerate(truth):
        kind = name(t, category)
        if i in paired or not kind:
            continue
        for j, e in enumerate(extracted):
            if j not in used and not (has_quotes(t) and has_quotes(e)) and kind == name(e, category):
                paired[i] = j
                used.add(j)
                break
    return [(truth[i], extracted[j]) for i, j in sorted(paired.items())]


def same(a: dict, b: dict, fields: tuple[str, ...]) -> bool:
    """Whether a and b agree on fields (see value_of)."""
    return value_of(a, fields) == value_of(b, fields)


def score(extractions: dict, truth_dir: Path) -> dict | None:
    """Logs how the extracted items compare with the ground truth in truth_dir (<category>.json each,
    records like the service's), and returns it as the metrics (see metrics()); None if there
    is no ground truth.

    Items are matched one to one (see match()): a ground-truth item is found, and an extracted
    item supported, when it is in a pair, so found and supported are the same count. Kind and
    value agreement compare the items of each pair.
    """
    if not any((truth_dir / f"{c}.json").is_file() for c in CATEGORIES):
        log.info(f"score: no ground truth in {truth_dir}")
        return None
    truth = load_extractions(truth_dir)
    counts = {}
    for c in CATEGORIES:
        t = [it for it in extracted(truth, c) if scorable(it, c)]
        g = [it for it in extracted(extractions, c) if scorable(it, c)]
        pairs = match(t, g, c)
        counts[c] = {
            "truth": len(t),
            "found": len(pairs),
            "extracted": len(g),
            "supported": len(pairs),
            "same_kind": sum(name(a, c) == name(b, c) for a, b in pairs),
            "same_value": sum(same(a, b, VALUE_FIELDS[c]) for a, b in pairs) if c in VALUE_FIELDS else None,
        }
    result = metrics(counts, truth_dir)

    fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    log.info(f"score of the extractions against {truth_dir}:")
    log.info(f"  {'category':<20} {'truth':>5} {'found':>5} {'extr':>5} {'suppd':>5} {'prec':>5} {'recall':>6} {'f1':>5} {'kind':>5} {'value':>6}")
    for c, m in [*result["categories"].items(), ("all", result["all"])]:
        log.info(f"  {c:<20} {m['truth']:>5} {m['found']:>5} {m['extracted']:>5} {m['supported']:>5}"
                 f" {fmt(m['precision']):>5} {fmt(m['recall']):>6} {fmt(m['f1']):>5}"
                 f" {fmt(m['kind_agreement']):>5} {fmt(m['value_agreement']):>6}")
    log.info("  (items are paired one to one by quotes saying the same at about the same time; found: truth items"
             " paired; extr: extracted items; suppd: extracted items paired (= found); prec: suppd / extr, recall:"
             " found / truth; kind, value: share of pairs that agree on the kind (entity; medications: standard name;"
             " interventions: category), and on the value)")
    return result


COUNTS = ("truth", "found", "extracted", "supported", "same_kind", "same_value")


def metrics(counts: dict, truth_dir: Path) -> dict:
    """The score as written to metrics.json: {"ground_truth", "categories": {category: counts and
    ratios}, "all": the same over every category}. A ratio with nothing to divide by is None; the
    value agreement of "all" is over the categories that have a value (VALUE_FIELDS)."""
    valued = [n for n in counts.values() if n["same_value"] is not None]
    total = {k: sum(n[k] for n in counts.values()) for k in COUNTS if k != "same_value"}
    total["same_value"] = sum(n["same_value"] for n in valued)
    return {
        "ground_truth": str(truth_dir),
        "categories": {c: with_ratios(n) for c, n in counts.items()},
        "all": with_ratios(total, found_with_value=sum(n["found"] for n in valued)),
    }


def with_ratios(n: dict, found_with_value: int | None = None) -> dict:
    """Counts with their precision, recall, F1, and kind and value agreement."""
    def div(a: float | None, b: float | None) -> float | None:
        return round(a / b, 4) if a is not None and b else None
    precision, recall = div(n["supported"], n["extracted"]), div(n["found"], n["truth"])
    # None only when there is nothing on either side; nothing extracted against some truth is 0.
    p, r = precision or 0.0, recall or 0.0
    f1 = None if precision is None and recall is None else round(2 * p * r / (p + r), 4) if p + r else 0.0
    return {
        **n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "kind_agreement": div(n["same_kind"], n["found"]),
        "value_agreement": div(n["same_value"], n["found"] if found_with_value is None else found_with_value),
    }


def service_counts(log_file: Path, session_id: str) -> dict | None:
    """The service's own count, from its log, of the segments it extracted, the model replies it
    couldn't parse and its validation errors (invalid items, quotes not found); None if not logged."""
    for line in harness.session_log(log_file, session_id):
        m = re.search(r"extracted (\d+) segments \((\d+) unparseable replies, (\d+) validation errors\)", line)
        if m:
            return {"segments": int(m.group(1)), "unparseable_replies": int(m.group(2)),
                    "validation_errors": int(m.group(3))}
    return None


def write_metrics(directory: Path, result: dict | None, service: dict | None) -> None:
    """Writes the score and the service's counts to directory/metrics.json, next to the extractions."""
    path = directory / "metrics.json"
    harness.write_json_atomic(path, {**(result or {}), "service": service})
    log.info(f"metrics written to {path}")


def verify(session_dir: Path, session_id: str, checks: harness.Checks,
           segments: list[dict], log_file: Path, truth_dir: Path) -> None:
    directory = session_dir / "extractions"

    # --- <category>.json: each category's records ---
    extractions = {c: read_json(directory / f"{c}.json") for c in CATEGORIES}
    administrations = read_json(directory / f"{ADMINISTRATIONS}.json")
    bad = bad_categories(extractions)
    if not checks.check(not bad, "a <category>.json of records for every category"
                        + (f" (missing or malformed: {bad})" if bad else "")):
        return
    total = sum(len(extracted(extractions, c)) for c in CATEGORIES)
    checks.check(total > 0, f"something was extracted ({total} items in all)")

    by_id = {s["segment_id"]: s for s in segments}
    order = [s["segment_id"] for s in segments]
    problems = []
    for c in CATEGORIES:
        segment_ids = [r["segment"] for r in extractions[c]]
        if any(i not in by_id for i in segment_ids):
            problems.append(f"{c}: records for segments that weren't fed: {[i for i in segment_ids if i not in by_id]}")
        elif [i for i in order if i in segment_ids] != segment_ids:
            problems.append(f"{c}: records out of segment order or repeated: {segment_ids}")
        if any(not r["extractions"] for r in extractions[c]):
            problems.append(f"{c}: an empty record")
    checks.check(not problems, "every record is for an input segment, in order, and not empty"
                 + (f" ({'; '.join(problems)})" if problems else ""))

    # Quote times come from matching quotes to their segment's words, so they must fall inside it.
    outside, n = [], 0
    for c in CATEGORIES:
        for r in extractions[c]:
            seg = by_id.get(r["segment"])
            for it in r["extractions"]:
                for t in item_times(it):
                    n += 1
                    if seg is None or not (isinstance(t, (int, float)) and seg["start"] <= t <= seg["end"]):
                        outside.append((c, r["segment"], t))
    checks.check(not outside, f"every quote time ({n}) lies inside its record's segment"
                 + (f" (not: {outside[:5]})" if outside else ""))

    # --- medications: actions on administrations, and their merged state ---
    ids: set[Any] = set()
    bad_refs: list[tuple[Any, Any, Any]] = []
    repeated: list[Any] = []
    for r in extractions["medications"]:
        new_ids: set[Any] = set()
        for it in r["extractions"]:
            if it.get("action") in ("given", "started"):
                if it.get("id") in ids | new_ids:
                    repeated.append(it.get("id"))
                new_ids.add(it.get("id"))
            elif it.get("ref") not in ids:  # an update names an administration from an earlier segment
                bad_refs.append((r["segment"], it.get("action"), it.get("ref")))
        ids |= new_ids
    checks.check(not repeated and not bad_refs, f"every new medication administration has its own id ({len(ids)}),"
                 " and every update names an earlier one"
                 + (f" (repeated ids: {repeated}; bad refs: {bad_refs[:5]})" if repeated or bad_refs else ""))
    admin_ids = [a.get("id") for a in administrations] if isinstance(administrations, list) else None
    checks.check(admin_ids is not None and set(admin_ids) == ids and len(admin_ids) == len(ids),
                 f"{ADMINISTRATIONS}.json has each administration once"
                 + ("" if admin_ids is not None else " (missing or not a list)"))
    extractions[ADMINISTRATIONS] = administrations if isinstance(administrations, list) else []

    # --- progress.json: the last segment taken in ---
    final = segments[-1]
    progress = read_json(directory / "progress.json")
    checks.check(progress == {"segment": final["segment_id"], "start": final["start"], "end": final["end"]},
                 f"progress.json names the last segment ({final['segment_id']}); got {progress}")

    # --- the model's answers, against the ground truth (a report, never a failure) ---
    result = score(extractions, truth_dir)

    # --- the service's own count of model replies it couldn't parse ---
    service = service_counts(log_file, session_id)
    if service:
        log.info(f"service log: extracted {service['segments']} segments, {service['unparseable_replies']} unparseable"
                 f" model replies, {service['validation_errors']} validation errors (invalid items, quotes not found)")
    write_metrics(directory, result, service)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments-file", type=Path, default=SEGMENTS,
                        help=f"transcript segments to feed, ASR segments.json format (default: {SEGMENTS})")
    parser.add_argument("--interval", type=float, default=5.0,
                        help="seconds between writing one segment and the next (default: 5)")
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH,
                        help=f"ground truth to score against, one <category>.json of records each (default: {GROUND_TRUTH})")
    parser.add_argument("--score", type=Path, metavar="SESSION_DIR",
                        help="only score the extractions (SESSION_DIR/extractions/<category>.json) against the ground truth, "
                             "writing SESSION_DIR/extractions/metrics.json; the service isn't contacted")
    harness.add_common_args(parser, service="llm_extraction_service", log_name="llm_extraction", timeout=1800.0, ffmpeg=False)
    args = parser.parse_args()
    harness.setup_log("llm_extraction_service", args)

    if args.score is not None:
        directory = args.score / "extractions"
        harness.require_file(directory / "progress.json")
        result = score(load_extractions(directory), args.ground_truth)
        write_metrics(directory, result, service_counts(args.log_file, args.score.name))
        return

    segments = load_segments(harness.require_file(args.segments_file))
    dry_run = (f"write {len(segments)} segments from {args.segments_file} into "
               f"<session>/transcript/segments.json, {args.interval:g}s apart")
    verify_fn = functools.partial(verify, segments=segments, log_file=args.log_file, truth_dir=args.ground_truth)
    harness.run("llm_extraction_service", args, segments_feed(segments, args.interval), dry_run, verify_fn,
                "transcript/segments.json", "extractions/extractions")


if __name__ == "__main__":
    main()
