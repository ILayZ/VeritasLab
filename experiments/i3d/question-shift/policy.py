"""Pure, label-free support and reference policy for I3D question-shift."""
from collections import defaultdict
from statistics import median

QUESTIONS = (1, 2, 3, 4)
SEED = 52
MIN_REFERENCE = 2
# Explicit whitelist: types/token count ratio is still mechanically length-sensitive.
RESTRICTED_TEXT = (
    "lexical_diversity_id", "lexical_diversity_en", "sentiment_en",
    "subjectivity_en", "number_word_ratio",
)
# The static mean/std of acoustic summaries, not temporal derivatives or energy,
# and the dimensionless share of the answer spent in pauses.
RESTRICTED_VOICE = tuple(
    f"{p}_{s}"
    for p in (*[f"mfcc{i}" for i in range(1, 14)],
              "spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "zcr", "chroma")
    for s in ("mean", "std")
) + ("pause_pause_ratio",)
RESTRICTED = RESTRICTED_TEXT + RESTRICTED_VOICE

def references(rows, held):
    """Eligible, same-speaker, other-question records, never held question."""
    people = defaultdict(list)
    for row in rows:
        if row["question"] != held and row["features"] is not None:
            people[row["speaker"]].append(row)
    return people

def normalized(row, people, columns=RESTRICTED):
    """No labels or held-question rows in the baseline; no own-question rows."""
    ref = [r for r in people.get(row["speaker"], [])
           if r["question"] != row["question"]]
    if row["features"] is None or len(ref) < MIN_REFERENCE:
        return None
    return [row["features"][c] - median(r["features"][c] for r in ref)
            for c in columns]

def select(rows, held, test=False):
    """Keep the original planned rows; eligible support common to every arm."""
    if held not in QUESTIONS:
        raise ValueError("Invalid held question")
    people = references(rows, held)
    planned = [r for r in rows if (r["question"] == held) == test]
    eligible = [r for r in planned if normalized(r, people) is not None]
    return planned, eligible, people
