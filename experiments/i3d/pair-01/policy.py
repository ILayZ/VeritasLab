"""Pure-stdlib pairing rules, explicitly not a factuality/intent classifier."""
from collections import defaultdict
import hashlib
import math

SEED = 52
QUESTIONS = (1, 2, 3, 4)
RESTRICTED_TEXT = ("lexical_diversity_id","lexical_diversity_en","sentiment_en","subjectivity_en","number_word_ratio")
RESTRICTED_VOICE = tuple(f"{p}_{s}" for p in (*[f"mfcc{i}" for i in range(1,14)],
    "spectral_centroid","spectral_bandwidth","spectral_rolloff","zcr","chroma") for s in ("mean","std"))+("pause_pause_ratio",)
LENGTH_ONLY = ("char_count_id","word_count_id","char_count_en","word_count_en","audio_duration","pause_speech_duration","pause_total_pause_duration")
FUSION = RESTRICTED_TEXT + RESTRICTED_VOICE
COLS = FUSION + LENGTH_ONLY
ARMS = {"restricted_text":RESTRICTED_TEXT,"restricted_voice":RESTRICTED_VOICE,
        "restricted_fusion":FUSION,"length_duration_only":LENGTH_ONLY,"shuffled_fusion":FUSION}
TIE_TOLERANCE = 1e-12

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def coin(namespace, case):
    return int(digest(f"{namespace}|{SEED}|{case}"),16)&1

def pair_id(speaker, q):
    return digest(f"pair-01-v1|{speaker}|{q}")

def groups(rows):
    by=defaultdict(list)
    for r in rows:
        by[(r["speaker"],r["question"])].append(r)
    return by

def order_pair(rows, pid):
    if len(rows)!=2 or rows[0]["id"]==rows[1]["id"]:
        raise ValueError("Expected exactly two distinct planned responses")
    pair=sorted(rows,key=lambda x:x["id"])
    if coin("pair-01-order",pid):
        pair.reverse()
    return pair

def complete(a,b):
    if a["speaker"]!=b["speaker"] or a["question"]!=b["question"]:
        raise ValueError("Cross-speaker/question pairing")
    return a["features"] is not None and b["features"] is not None

def support(rows, own_question, held):
    return sum(r["features"] is not None and r["question"] not in (own_question,held) for r in rows)>=2

def difference(a,b):
    if not complete(a,b):
        return None
    d={c:float(a["features"][c]-b["features"][c]) for c in COLS}
    if not all(math.isfinite(v) for v in d.values()):
        raise ValueError("Nonfinite pair difference")
    return d

def credit(y,p):
    if p is None:
        return None
    if y not in (0,1) or not math.isfinite(p) or not 0<=p<=1:
        raise ValueError("Invalid pair outcome/probability")
    if abs(p-.5)<=TIE_TOLERANCE:
        return .5
    return float((p>.5)==bool(y))

def pair_score(a,b):
    """Conditional A probability for #54 independent rankings; separate tie rule."""
    if a is None or b is None:
        return None
    if abs(a-b)<=TIE_TOLERANCE:
        return .5
    direction = a>b
    epsilon=1e-6
    a=max(epsilon,min(1-epsilon,a)); b=max(epsilon,min(1-epsilon,b))
    p=(a*(1-b))/(a*(1-b)+b*(1-a))
    # Clipping should not turn a strict rank into a tie. Preserve order with nextafter.
    if abs(p-.5)<=TIE_TOLERANCE:
        # Cases with equal clipped extreme probabilities are still strictly ranked.
        return .5+2*TIE_TOLERANCE if direction else .5-2*TIE_TOLERANCE
    return p
