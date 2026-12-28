"""D-10 offline synthetic-only wiring for the draft A-11 visual diagnostic.

No media reader, video decoder, network or real-scoring entry point. Detector
boxes and review flags are observations, not proof of identity. The endpoint
is an invented case proxy, not verified statement truth or FacialCueNet.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import re
from statistics import fmean, pstdev
import warnings

PROTOCOLS = ("random", "speaker", "case", "component")
ARMS = ("face", "background", "box", "role", "speaker_lookup", "case_lookup", "length", "majority", "random")


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x, y):
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def intersects(self, other):
        return (max(self.x0, other.x0) < min(self.x1, other.x1)
                and max(self.y0, other.y0) < min(self.y1, other.y1))


@dataclass(frozen=True)
class Frame:
    at_ms: int | Fraction | None
    pixels: tuple[tuple[int, ...], ...]
    faces: tuple[Box, ...]
    captions: tuple[Box, ...]
    captions_reviewed: bool
    target_reviewed: bool
    mask_reviewed: bool = False  # all faces/text accounted for, independently of target identity


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str
    case: str
    source: str
    digest: str
    role: str
    duration_ms: int
    frames: tuple[Frame, ...]


@dataclass(frozen=True)
class Row:
    index: int
    face: tuple[float, ...]
    background: tuple[float, ...] | None
    length: tuple[float, ...]
    role: str
    box: tuple[float, ...]


@dataclass(frozen=True)
class Prepared:
    # Indexed by original clip position, before any face or duplicate filtering.
    groups: dict[str, tuple]
    rows: tuple[Row, ...]
    exclusions: dict[int, str]
    frame_reasons: dict[str, int]
    digests: tuple[str, ...]
    transitions: dict[int, tuple[int, int]]
    background_unavailable: dict[int, str]


def _text(x):
    return isinstance(x, str) and 0 < len(x) <= 256 and bool(x.strip())


def validate_frame(frame):
    if (not isinstance(frame, Frame) or (frame.at_ms is not None and type(frame.at_ms) not in (int, Fraction))
            or type(frame.captions_reviewed) is not bool
            or type(frame.target_reviewed) is not bool or type(frame.mask_reviewed) is not bool
            or not isinstance(frame.pixels, tuple) or not frame.pixels
            or not isinstance(frame.pixels[0], tuple) or not frame.pixels[0]):
        raise ValueError("invalid frame metadata")
    width, height = len(frame.pixels[0]), len(frame.pixels)
    if any(not isinstance(row, tuple) or len(row) != width
           or any(type(v) is not int or not 0 <= v <= 255 for v in row)
           for row in frame.pixels):
        raise ValueError("malformed grayscale pixels")
    if not isinstance(frame.faces, tuple) or not isinstance(frame.captions, tuple):
        raise ValueError("boxes must be immutable tuples")
    for box in (*frame.faces, *frame.captions):
        if (not isinstance(box, Box) or any(type(v) is not int for v in
                                            (box.x0, box.y0, box.x1, box.y1))
                or not (0 <= box.x0 < box.x1 <= width and 0 <= box.y0 < box.y1 <= height)):
            raise ValueError("invalid rectangle")
    return width, height


def frame_hash(frame):
    """Hash decoded pixels, not claimed timestamps, boxes or filenames."""
    width, height = validate_frame(frame)
    return hashlib.sha256(f"{width}x{height}:".encode()
                          + bytes(v for row in frame.pixels for v in row)).hexdigest()


def validate_clips(clips):
    if not clips:
        raise ValueError("empty manifest")
    ids = set()
    for c in clips:
        if (not isinstance(c, Clip) or not all(_text(v) for v in
                     (c.id, c.speaker, c.case, c.source, c.role))
                or not isinstance(c.digest, str) or not re.fullmatch(r"[a-f0-9]{64}", c.digest)
                or type(c.duration_ms) is not int or c.duration_ms <= 0
                or not isinstance(c.frames, tuple)):
            raise ValueError("invalid clip manifest")
        if c.id in ids:
            raise ValueError("duplicate clip identity: resolve manifest before splitting")
        ids.add(c.id)
        for frame in c.frames:
            validate_frame(frame)


def _pts_problem(clip):
    if any(f.at_ms is None for f in clip.frames):
        return "missing_pts"
    if any(b.at_ms < a.at_ms for a,b in zip(clip.frames,clip.frames[1:])):
        return "decreasing_pts"
    if clip.frames and clip.frames[-1].at_ms-clip.frames[0].at_ms >= clip.duration_ms:
        return "out_of_clip_pts"
    return None


def memberships(clips):
    """Group all original rows, not just face-eligible rows."""
    validate_clips(clips)
    return _memberships(clips, [tuple(frame_hash(f) for f in c.frames) for c in clips])


def _components(clips, keys):
    parent = list(range(len(clips)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(keys):
        for k in row:
            if k in seen:
                a,b = root(i),root(seen[k])
                parent[max(a,b)] = min(a,b)
            else:
                seen[k] = i
    component_digests = defaultdict(list)
    for i,c in enumerate(clips):
        component_digests[root(i)].append(c.digest)
    stable = {k:min(v) for k,v in component_digests.items()}
    return tuple(stable[root(i)] for i in range(len(clips)))


def _exact_keys(clips, hashes):
    return [[("file",c.digest)] + ([("sequence", hs)] if hs else [])
            for c,hs in zip(clips,hashes)]


def _memberships(clips, hashes):
    # Source is a reviewed recording-level identity, not a clip filename.
    # Single-frame equality is only a conservative overlap diagnostic; it
    # does not establish a duplicate clip or exclude the clip from support.
    groups = {k:tuple(getattr(c,k) for c in clips) for k in ("speaker","case","source")}
    exact = _exact_keys(clips,hashes)
    groups["derivative"] = _components(clips, [row+[("source",c.source)] for row,c in zip(exact,clips)])
    groups["component"] = _components(clips, [row+[(k,getattr(c,k)) for k in ("speaker","case","source")]
                                              for row,c in zip(exact,clips)])
    # Keep frame overlaps separately from reviewed/whole-clip derivative
    # grouping. The diagnostic is never used as a model input or clip filter.
    groups["pixel_overlap"] = _components(clips, [[("frame",h) for h in hs]+[("file",c.digest)]
                                                  for c,hs in zip(clips,hashes)])
    return groups


def _duplicates(clips, hashes, *, observations=None):
    groups = defaultdict(list)
    for i,g in enumerate(_components(clips,_exact_keys(clips,hashes))):
        groups[g].append(i)
    excluded = {}

    def signature(i):
        c = clips[i]
        origin = c.frames[0].at_ms if c.frames else None
        observed = (observations[i] if observations is not None else
                    tuple((f.at_ms-origin if f.at_ms is not None and origin is not None else f.at_ms,
                           f.faces,f.captions,f.captions_reviewed,f.target_reviewed,f.mask_reviewed)
                          for f in c.frames))
        return (c.speaker,c.case,c.source,c.role,c.duration_ms,hashes[i],observed)

    for ids in groups.values():
        if len(ids)<2:
            continue
        if len({signature(i) for i in ids})>1:
            excluded.update(dict.fromkeys(ids,"duplicate_metadata_conflict"))
        else:
            # Hash ties are the same file. Resolve by pre-existing opaque ID
            # (not a label or filename); document/verify this tie rule in A-11.
            keep = min(ids,key=lambda i:(clips[i].digest,clips[i].id))
            excluded.update({i:"exact_duplicate" for i in ids if i!=keep})
    return excluded


def _frame_reason(frame):
    if not frame.faces:
        return "face_missing"
    if len(frame.faces) != 1:
        return "multiple_faces"
    if not frame.target_reviewed:
        return "target_unreviewed"
    if not frame.captions_reviewed:
        return "captions_unreviewed"
    if any(frame.faces[0].intersects(box) for box in frame.captions):
        return "caption_overlaps_face"
    return None


def sample_slots(frames):
    """Exact PTS, relative to first decoded PTS, in half-open 200ms bins.

    Include all ticks through the last decoded PTS. Empty slots remain None;
    never bridge a gap. Distinct PTS with identical pixels means stillness,
    not a repeated selection. Equal PTS keeps the first decoded observation.
    """
    if not frames:
        return ()
    origin = frames[0].at_ms
    if any(f.at_ms is None for f in frames) or any(b.at_ms < a.at_ms for a,b in zip(frames,frames[1:])):
        raise ValueError("missing or decreasing PTS")
    count = int((frames[-1].at_ms-origin)//200)+1
    slots = [None]*count
    for frame in frames:
        index = int((frame.at_ms-origin)//200)
        if slots[index] is None:
            slots[index] = frame
    return tuple(slots)


def _opencv():
    import cv2
    import numpy as np
    if version("opencv-python") != "4.12.0.88" or cv2.__version__ != "4.12.0":
        raise RuntimeError("require opencv-python 4.12.0.88")
    # Its wheel declares numpy>=2,<2.3. Never silently mix it with the
    # existing experiments extra's incompatible NumPy 2.3.5.
    if np.__version__ != "2.2.6":
        raise RuntimeError("draft A-11 v2 requires NumPy 2.2.6 for pinned OpenCV")
    return cv2, np


def detect_boxes(pixels):
    """Pinned Haar adapter on original grayscale resolution, no identity claim.

    Only used with invented frames during D-10. Target and overlays still need
    independent reviewed input. Returns boxes and exact cascade SHA receipt.
    """
    cv2, np = _opencv()
    cascade = Path(cv2.data.haarcascades)/"haarcascade_frontalface_default.xml"
    sha = hashlib.sha256(cascade.read_bytes()).hexdigest()
    if sha != "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0":
        raise RuntimeError("Haar cascade digest mismatch")
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError("Haar cascade not loaded")
    gray = np.asarray(pixels, dtype=np.uint8)
    if gray.ndim != 2 or not gray.size:
        raise ValueError("expected grayscale frame")
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40,40))
    return (tuple(Box(int(x),int(y),int(x+w),int(y+h)) for x,y,w,h in boxes),
            sha)


def opencv_resize64(pixels):
    cv2, np = _opencv()
    img = cv2.resize(np.asarray(pixels,dtype=np.uint8),(64,64),interpolation=cv2.INTER_AREA)
    return tuple(tuple(int(v) for v in row) for row in img)


def fixture_resize64(pixels):
    """Dependency-free fixture resizer for integer expansion only.

    Matches the synthetic integer upsample cases; arbitrary real dimensions
    require the pinned OpenCV backend and are not accepted here.
    """
    height, width = len(pixels),len(pixels[0])
    if not (64%width==0 and 64%height==0):
        raise ValueError("fixture resize requires integer expansion")
    return tuple(tuple(pixels[y*height//64][x*width//64] for x in range(64)) for y in range(64))


def crop(frame, resize):
    b = frame.faces[0]
    return resize(tuple(tuple(row[b.x0:b.x1]) for row in frame.pixels[b.y0:b.y1]))


def motion_features(transitions):
    """Exactly 32 numbers: per 16x16 block mean and population SD of MAD.

    Inputs are adjacent pairs of already resized uint8 frames. No identity,
    detection counts, mask sizes, absolute time, role, or length enter these
    predictors.
    """
    blocks = [[] for _ in range(16)]
    for a,b in transitions:
        if any(len(img)!=64 or any(len(row)!=64 for row in img) for img in (a,b)):
            raise ValueError("expected 64x64 grayscale crop")
        totals = [0]*16
        for y in range(64):
            block_row = (y//16)*4
            for x in range(64):
                totals[block_row+x//16] += abs(a[y][x]-b[y][x])
        for k,total in enumerate(totals):
            blocks[k].append(total/(256*255))
    if not blocks[0]:
        raise ValueError("no valid transitions")
    return tuple(v for block in blocks for v in (fmean(block),pstdev(block)))


def box_features(slots, pairs):
    """Eight separate control features: normalized rectangle motion, never face predictors."""
    def geometry(f):
        b=f.faces[0]
        width,height=len(f.pixels[0]),len(f.pixels)
        return ((b.x0+b.x1)/(2*width),(b.y0+b.y1)/(2*height),
                (b.x1-b.x0)/width,(b.y1-b.y0)/height)
    vectors=[tuple(abs(a-b) for a,b in zip(geometry(slots[i]),geometry(slots[j])))
             for i,j in pairs]
    return tuple(v for column in zip(*vectors) for v in (fmean(column),pstdev(column)))


def _background(slots, pairs, resize, min_unmasked):
    """Fixed union mask across ALL present sampled slots, invalid or valid.

    Apply identical mask/fill to every timestamp of the primary transitions.
    Mask geometry can still differ by clip; not a claim of full scene removal.
    Unavailable control does not remove a primary clip or refit hidden support.
    """
    present = [f for f in slots if f is not None]
    if not all(f.captions_reviewed and f.mask_reviewed for f in present):
        return None, "background_mask_unreviewed"
    width,height = len(present[0].pixels[0]), len(present[0].pixels)
    if any(len(f.pixels)!=height or len(f.pixels[0])!=width for f in present):
        return None, "background_shape_changed"
    boxes = {b for f in present for b in (*f.faces,*f.captions)}
    # Rasterize the same union by rectangle slices: O(area + covered area)
    # instead of checking every rectangle for every pixel.
    mask = [bytearray(width) for _ in range(height)]
    for b in boxes:
        fill = b"\x01" * (b.x1-b.x0)
        for y in range(b.y0,b.y1):
            mask[y][b.x0:b.x1] = fill
    unmasked = sum(row.count(0) for row in mask)
    if not unmasked or unmasked/(width*height)<min_unmasked:
        return None, "insufficient_unmasked_background"
    transformed = {}
    for i,j in pairs:
        for index in (i,j):
            if index not in transformed:
                f = slots[index]
                transformed[index] = resize(tuple(tuple(0 if mask[y][x] else v for x,v in enumerate(row))
                                                   for y,row in enumerate(f.pixels)))
    return motion_features([(transformed[i],transformed[j]) for i,j in pairs]), None


def prepare(clips, *, min_transitions=20, min_fraction=.7, min_unmasked=.25, resize=fixture_resize64):
    """Blind primary support and explicit mask-control unavailability.

    Whole-file/full-sequence duplicates resolve before exclusions; conflicting
    metadata quarantines the duplicate group. Partial pixel overlap is recorded
    as a diagnostic only, never grounds silently excluding a clip. Reviewed
    source IDs preserve derivative links. Missing slots affect coverage.
    """
    if (type(min_transitions) is not int or min_transitions<1
            or type(min_fraction) not in (int,float) or not 0<=min_fraction<=1
            or type(min_unmasked) not in (int,float) or not 0<=min_unmasked<=1):
        raise ValueError("invalid QC thresholds")
    validate_clips(clips)
    hashes = [tuple(frame_hash(f) for f in c.frames) for c in clips]
    groups = _memberships(clips, hashes)
    duplicates = _duplicates(clips,hashes)
    rows,exclusions,counts,transitions,bg_missing = [],{},Counter(),{},{}
    for i,c in enumerate(clips):
        reason = duplicates.get(i) or _pts_problem(c)
        if reason:
            exclusions[i] = reason
            transitions[i] = (0,0)
            continue
        counts["equal_pts_ignored"] += sum(a.at_ms==b.at_ms for a,b in zip(c.frames,c.frames[1:]))
        slots = sample_slots(c.frames)
        valid,reasons = {},[]
        for index,f in enumerate(slots):
            reason = "missing_slot" if f is None else _frame_reason(f)
            if reason:
                counts[reason] += 1
                reasons.append(reason)
            else:
                counts["valid"] += 1
                valid[index] = crop(f,resize)
        pairs = [(j,j+1) for j in range(len(slots)-1) if j in valid and j+1 in valid]
        possible = max(0,len(slots)-1)
        transitions[i] = (len(pairs),possible)
        if not slots:
            exclusions[i] = "no_frames"
        elif len(pairs)<min_transitions or not possible or len(pairs)/possible<min_fraction:
            exclusions[i] = reasons[0] if not valid and reasons and len(set(reasons))==1 else "insufficient_valid_transitions"
        else:
            face = motion_features([(valid[j],valid[k]) for j,k in pairs])
            bg,reason = _background(slots,pairs,resize,min_unmasked)
            if reason:
                bg_missing[i] = reason
            rows.append(Row(i,face,bg,(c.duration_ms/1000,),c.role,box_features(slots,pairs)))
    return Prepared(groups,tuple(rows),exclusions,dict(sorted(counts.items())),
                    tuple(c.digest for c in clips),transitions,bg_missing)


def audit_partition(prepared, train, test, protocol, *, universe=None):
    """Enforce exact support, group isolation, and report all group overlaps."""
    if protocol not in PROTOCOLS:
        raise ValueError("unknown protocol")
    tr,te = tuple(train),tuple(test)
    eligible = {r.index for r in prepared.rows}
    expected = eligible if universe is None else set(universe)
    if (not tr or not te or len(set(tr))!=len(tr) or len(set(te))!=len(te)
            or set(tr)&set(te) or set(tr)|set(te)!=expected or not expected<=eligible
            or any(type(i) is not int for i in (*tr,*te))):
        raise ValueError("invalid partition")
    overlaps = {k:len({g[i] for i in tr}&{g[i] for i in te})
                for k,g in prepared.groups.items()}
    enforce = {"random": (), "speaker": ("speaker",), "case": ("case",),
               "component": ("speaker","case","source","derivative","component")}
    if any(overlaps[k] for k in enforce[protocol]):
        raise ValueError(f"{protocol} group overlap")
    return overlaps


def make_folds(prepared, labels, protocol, folds, seed):
    """Draft A-11 split construction; no hyperparameter/seed search."""
    from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
    import numpy as np

    if protocol not in PROTOCOLS or type(folds) is not int or folds<2:
        raise ValueError("invalid split configuration")
    support = sorted((r.index for r in prepared.rows),key=lambda i:prepared.digests[i])
    if set(labels)!=set(support) or any(type(labels[i]) is not int or labels[i] not in (0,1) for i in support):
        raise ValueError("label key must exactly cover eligible support")
    y = np.asarray([labels[i] for i in support])
    x = np.zeros((len(support),1))
    if protocol=="random":
        if len(set(y))!=2 or min(Counter(y).values())<folds:
            raise ValueError("too few examples per class")
        split = StratifiedKFold(folds,shuffle=True,random_state=seed).split(x,y)
    else:
        groups = np.asarray([prepared.groups[protocol][i] for i in support])
        if len(set(groups))<folds:
            raise ValueError("too few groups")
        split = StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(x,y,groups)
    result = []
    for tr,te in split:
        train,test = [support[i] for i in tr],[support[i] for i in te]
        audit_partition(prepared,train,test,protocol)
        if len({labels[i] for i in train})!=2:
            raise ValueError("training fold lacks both classes")
        result.append((train,test))
    if sorted(i for _,te in result for i in te)!=sorted(support):
        raise ValueError("nonexact outer OOF support")
    return result


def numeric_partitions(prepared, train, test, protocol, arm, *, universe=None):
    """Training/test extraction shared by actual estimator and no-dependency tests."""
    if arm not in ("face","background","length","box"):
        raise ValueError("not a numeric arm")
    audit_partition(prepared,train,test,protocol,universe=universe)
    by_index = {r.index:r for r in prepared.rows}
    tr = tuple(getattr(by_index[i],arm) for i in train)
    te = tuple(getattr(by_index[i],arm) for i in test)
    if any(row is None for row in (*tr,*te)):
        raise ValueError("control unavailable on common support")
    width = len(tr[0])
    if not width or any(len(row)!=width or not all(math.isfinite(v) for v in row) for row in (*tr,*te)):
        raise ValueError("invalid feature vector")
    return tr,te


def fold_preprocess(prepared, train, test, protocol, arm, scaler_factory, *, universe=None):
    """A scaler can see training rows only. Test vectors are transform-only."""
    tr,te = numeric_partitions(prepared,train,test,protocol,arm,universe=universe)
    fit = scaler_factory()
    fit.fit(tr)
    return fit,fit.transform(tr),fit.transform(te)


def fit_numeric(prepared,train,test,protocol,arm,labels):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from sklearn import __version__

    if __version__!="1.8.0":
        raise RuntimeError("require scikit-learn 1.8.0")
    fit,tr,te = fold_preprocess(prepared,train,test,protocol,arm,StandardScaler)
    raw,_ = numeric_partitions(prepared,train,test,protocol,arm)
    if fit.n_samples_seen_!=len(train) or not np.allclose(fit.mean_,np.mean(raw,axis=0)):
        raise RuntimeError("scaler training receipt mismatch")
    y = [labels[i] for i in train]
    if set(y)!={0,1}:
        raise ValueError("training fold lacks both classes")
    # lbfgs with default L2, C=1, no class weighting, no tuning.
    model = LogisticRegression(C=1,solver="lbfgs",max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(tr,y)
    if model.n_iter_.max()>=2000 or list(model.classes_)!=[0,1]:
        raise RuntimeError("solver did not converge / wrong class order")
    return (model.predict_proba(te)[:,1]>=.5).astype(int).tolist()


def synthetic_clips():
    """Invent case/role/background confounding and one low-coverage clip.

    20 invented cases in ten connected groups; two clips per case, each of
    30 slots, enough for the eight-fold and 20/70% design. No real footage.
    """
    clips,labels = [],{}
    for case in range(20):
        label = case%2
        for person in range(2):
            speaker = f"toy_s{case//2}" if person==0 else f"toy_{case}_{person}"
            key = f"toy_{case}_{person}"
            frames = []
            for j in range(30):
                rng = random.Random(f"{key}:{j}")
                face = Box(2,2,6,6)
                caption = Box(0,6,8,8)
                pixels = tuple(tuple(
                    rng.randrange(256) if caption.contains(x,y) else
                    max(0,min(255,60+case*6+rng.randrange(-12,13))) if face.contains(x,y) else
                    max(0,min(255,90+label*50+rng.randrange(-15,16)))
                    for x in range(8)) for y in range(8))
                faces = () if case==0 and person==0 else (face,)
                frames.append(Frame(j*200,pixels,faces,(caption,),True,True,True))
            clips.append(Clip(key,speaker,f"toy_case{case}",f"toy_source{case}",
                              hashlib.sha256(key.encode()).hexdigest(),
                              "toy_witness" if label==0 else "toy_other",
                              6000+100*label,tuple(frames)))
            labels[len(clips)-1] = label
    return tuple(clips),labels


def interval(values,groups,*,resamples=10000,seed=20261228):
    """Paired clip-weighted component bootstrap per draft A-11."""
    import numpy as np
    if len(values)!=len(groups) or len(set(groups))<2:
        raise ValueError("insufficient groups")
    members = defaultdict(list)
    for v,g in zip(values,groups):
        members[g].append(v)
    totals = np.asarray([sum(v) for v in members.values()])
    sizes = np.asarray([len(v) for v in members.values()])
    draws = np.random.default_rng(seed).integers(0,len(sizes),size=(resamples,len(sizes)))
    return np.percentile(totals[draws].sum(axis=1)/sizes[draws].sum(axis=1),[2.5,97.5],method="linear").tolist()


def d11_support(labels, groups):
    """A-11 v2 real-data size gate; toy tests may be deliberately undersized."""
    if len(labels)!=len(groups) or any(type(y) is not int or y not in (0,1) for y in labels):
        raise ValueError("invalid support")
    return len(labels)>=80 and len(set(groups))>=24 and all(labels.count(y)>=20 for y in (0,1))


def contrast_status(random_ci, majority_delta_ci, drop, drop_ci):
    """Decision rule from A-11 v2, not a significance or causality claim."""
    if random_ci[0]<=.5 or majority_delta_ci[0]<=0:
        return "initial_signal_not_established"
    if drop>=.1 and drop_ci[0]>0:
        return "project_drop_criterion_met"
    return "insufficient_direction_evidence"


def run_synthetic(*, seeds=tuple(range(10)), folds=8, bootstrap=10000, resize=fixture_resize64):
    """Only callable on built-in invented pixels; aggregate, matched clip support."""
    import numpy as np
    import sklearn
    import scipy
    if (not seeds or len(set(seeds))!=len(seeds) or not all(type(s) is int for s in seeds)
            or type(bootstrap) is not int or not 20<=bootstrap<=20000):
        raise ValueError("invalid synthetic run configuration")
    clips,labels = synthetic_clips()
    p = prepare(clips,resize=resize)
    rows = {r.index:r for r in p.rows}
    support = sorted(rows,key=lambda i:p.digests[i])
    labels = {i:labels[i] for i in support}
    groups = [p.groups["component"][i] for i in support]
    group_sizes = Counter(groups)
    largest = max(group_sizes,key=group_sizes.get)
    available = tuple(arm for arm in ARMS if arm!="background" or not p.background_unavailable)
    rng = np.random.default_rng(20261229)
    coins = {seed:dict(zip(support,rng.integers(0,2,size=len(support)).tolist())) for seed in seeds}
    result = {"synthetic_only":True,"endpoint":"invented_case_proxy_not_truth",
            "method":"draft_A11_motion_LogReg_not_FacialCueNet",
            "resize_backend":"fixture_integer" if resize is fixture_resize64 else "pinned_opencv",
            "versions":{"python":platform.python_version(),"numpy":np.__version__,
                        "scikit_learn":sklearn.__version__,"scipy":scipy.__version__},
            "manifest_clips":len(clips),"eligible_clips":len(rows),
            "exclusions":dict(Counter(p.exclusions.values())),
            "frame_reasons":p.frame_reasons,"seeds":list(seeds),"folds":folds,
            "bootstrap_resamples":bootstrap,"bootstrap_seed":20261228,
            "components":len(set(groups)),"largest_component_fraction":max(group_sizes.values())/len(support),
            "background_unavailable":dict(Counter(p.background_unavailable.values())),
            "valid_transitions":sum(v for v,_ in p.transitions.values()),
            "possible_transitions":sum(x for _,x in p.transitions.values()),"protocols":{}}
    summaries = {}
    for protocol in ("random","speaker","component"):
        correct = {arm:defaultdict(list) for arm in available}
        overlap = dict.fromkeys(p.groups,0)
        checked = 0
        fold_sizes = []
        for seed in seeds:
            predicted = {arm:{} for arm in available}
            for tr,te in make_folds(p,labels,protocol,folds,seed):
                for k,v in audit_partition(p,tr,te,protocol).items():
                    overlap[k] = max(overlap[k],v)
                train_y = [labels[i] for i in tr]
                fold_sizes.append({"seed":seed,"train":len(tr),"test":len(te),
                                   "train_positive":sum(train_y),"test_positive":sum(labels[i] for i in te)})
                for arm in ("face","background","length","box"):
                    if arm not in available:
                        continue
                    checked += 1
                    predicted[arm].update(zip(te,fit_numeric(p,tr,te,protocol,arm,labels)))
                majority = int(fmean(train_y)>.5)
                role_y = defaultdict(list)
                for i in tr:
                    role_y[rows[i].role].append(labels[i])
                predicted["role"].update({i:int(fmean(role_y[rows[i].role])>.5) if rows[i].role in role_y else majority for i in te})
                for group,arm in (("speaker","speaker_lookup"),("case","case_lookup")):
                    training_lookup=defaultdict(list)
                    ids=p.groups[group]
                    for i in tr:
                        training_lookup[ids[i]].append(labels[i])
                    predicted[arm].update({i:int(fmean(training_lookup[ids[i]])>.5) if ids[i] in training_lookup else majority for i in te})
                predicted["majority"].update(dict.fromkeys(te,majority))
                predicted["random"].update({i:coins[seed][i] for i in te})
            for arm,values in predicted.items():
                if set(values)!=set(support):
                    raise RuntimeError("nonidentical prediction support")
                for i in support:
                    correct[arm][i].append(int(values[i]==labels[i]))
        avg = {arm:[fmean(correct[arm][i]) for i in support] for arm in available}
        summaries[protocol] = avg
        result["protocols"][protocol] = {"n":len(support),"overlap":overlap,
            "train_only_preprocessors":checked,"fold_sizes":fold_sizes,"accuracy":{k:fmean(v) for k,v in avg.items()},
            "balanced_accuracy":{k:fmean([fmean([a for a,i in zip(v,support) if labels[i]==y]) for y in (0,1)])
                                 for k,v in avg.items()},
            "accuracy_component_ci":{k:interval(v,groups,resamples=bootstrap) for k,v in avg.items()},
            "face_minus_control_component_ci":{k:interval([a-b for a,b in zip(avg["face"],v)],groups,
                 resamples=bootstrap) for k,v in avg.items() if k!="face"}}
    contrast = [a-b for a,b in zip(summaries["random"]["face"],summaries["component"]["face"])]
    result["random_minus_component_face"] = fmean(contrast)
    result["random_minus_component_face_ci"] = interval(contrast,groups,resamples=bootstrap)
    result["drop_without_largest_component"] = fmean(v for v,g in zip(contrast,groups) if g!=largest)
    result["d11_support_gate_passed"] = d11_support([labels[i] for i in support],groups)
    random_report=result["protocols"]["random"]
    result["toy_contrast_rule"] = contrast_status(random_report["accuracy_component_ci"]["face"],
        random_report["face_minus_control_component_ci"]["majority"],result["random_minus_component_face"],
        result["random_minus_component_face_ci"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic",action="store_true",required=True,
                        help="invented pixels only; real input is not implemented")
    parser.add_argument("--opencv",action="store_true",help="exercise the pinned resize and Haar adapter on invented pixels")
    parser.add_argument("--bootstrap",type=int,default=10000)
    args = parser.parse_args()
    if not 20<=args.bootstrap<=20000:
        parser.error("--bootstrap must be in [20,20000]")
    if args.opencv and (platform.python_version()!="3.12.16" or version("scipy")!="1.15.3"):
        raise RuntimeError("draft A-11 v2 pinned Python/SciPy required")
    resize = opencv_resize64 if args.opencv else fixture_resize64
    report = run_synthetic(bootstrap=args.bootstrap,resize=resize)
    if args.opencv:
        boxes,cascade_hash = detect_boxes(tuple(tuple(0 for _ in range(64)) for _ in range(64)))
        if boxes:
            raise RuntimeError("unexpected face on blank invented fixture")
        report["cascade_sha256"] = cascade_hash
        report["opencv_version"] = version("opencv-python")
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
