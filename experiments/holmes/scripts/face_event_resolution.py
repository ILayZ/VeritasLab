"""Private, local-only detector stress test; export aggregate QC, no footage.

Usage: python experiments/holmes/scripts/face_event_resolution.py --wsj PATH
 --cnbc PATH --model PATH --output PATH
Dependencies pinned in face-event-resolution.md. No network, no audio decode,
no identity, emotion, factuality, or independently reviewed event score.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

import av
import mediapipe as mp
import numpy as np
from PIL import Image

SOURCE_SHA = {
    "wsj":"312fd6cf0b4b4ac93e2d5f05f81221702a2cd4339c43aa3197513ce8c22707c2",
    "cnbc":"ef6a9810a738f11273f4973efa5fa77b969ed466e3f30f5f1559c830c2e21573",
}
MODEL_SHA="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
# Physical source video stream PTS, NOT original caption/audio clocks.
INTERVALS={"wsj":(198_400_000,199_600_000),"cnbc":(471_000_000,472_200_000)}
SCALES=(1,2,4,8)
CHANNELS=("eyeBlinkLeft","eyeBlinkRight","jawOpen","browInnerUp",
          "mouthPucker","mouthStretchLeft","mouthStretchRight")


def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            d.update(chunk)
    return d.hexdigest()


def decode(path,interval):
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        if stream.time_base is None:
            raise ValueError("Missing video timebase")
        start,end=interval
        container.seek(int(start/1_000_000/stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Missing physical frame timestamp")
            t=round(frame.pts*frame.time_base*1_000_000)
            if t>=end:
                break
            if t>=start:
                yield t,frame.to_ndarray(format="rgb24")


def face_info(det,arr):
    result=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(arr)))
    widths=[(max(x.x for x in points)-min(x.x for x in points))*arr.shape[1]
            for points in result.face_landmarks]
    scores=None
    if len(widths)==1 and len(result.face_blendshapes)==1:
        v={x.category_name:x.score for x in result.face_blendshapes[0]}
        scores=[v[k] for k in CHANNELS]
    return widths,scores


def stress(det,frames,roi=None):
    outputs={}
    native_scores={}
    for scale in SCALES:
        counts=Counter()
        effective=[]
        differences=[]
        for i,(t,frame) in enumerate(frames):
            if roi:
                x0,y0,x1,y1=roi
                frame=frame[y0:y1,x0:x1,:]
            if scale!=1:
                h,w=frame.shape[:2]
                frame=np.asarray(Image.fromarray(frame).resize((max(1,w//scale),max(1,h//scale)),
                                    Image.Resampling.LANCZOS))
            widths,scores=face_info(det,frame)
            counts[len(widths)] += 1
            if len(widths)==1:
                effective.append(widths[0])
            if scale==1 and scores is not None:
                native_scores[i]=scores
            if scale!=1 and scores is not None and i in native_scores:
                differences.append([abs(a-b) for a,b in zip(scores,native_scores[i],strict=True)])
        outputs[str(scale)]={"face_count_histogram":{str(k):v for k,v in sorted(counts.items())},
          "exactly_one_face_width_median_effective_px":round(statistics.median(effective),3) if effective else None,
          "exactly_one_face_width_min_effective_px":round(min(effective),3) if effective else None,
          "exactly_one_face_width_max_effective_px":round(max(effective),3) if effective else None,
          "exactly_one_face_at_least_80px":sum(x>=80 for x in effective),
          "same_decoded_frame_single_face_pairs":len(differences) if scale!=1 else None,
          "paired_channel_mean_absolute_difference":{k:round(statistics.fmean(col),6) for k,col in
               zip(CHANNELS,zip(*differences),strict=True)} if differences else None}
    return outputs


def temporal(frames):
    result={}
    for stride in (1,2,4):
        stamps=[t for t,_ in frames[::stride]]
        gaps=[b-a for a,b in zip(stamps,stamps[1:])]
        result[str(stride)]={"samples":len(stamps),"nonpositive_gaps":sum(g<=0 for g in gaps),
            "median_gap_us":statistics.median(gaps) if gaps else None,"max_gap_us":max(gaps,default=None),
            "gaps_above_40ms":sum(g>40_000 for g in gaps)}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("wsj","cnbc","model","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if sha(a.model)!=MODEL_SHA or any(sha(getattr(a,k))!=v for k,v in SOURCE_SHA.items()):
        raise ValueError("Local source/model fingerprint mismatch")
    if a.output.exists():
        raise FileExistsError(a.output)
    opts=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(a.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=4,
        output_face_blendshapes=True)
    result={"scope":"detector_resolution_sensitivity_only_no_ground_truth_events",
            "model_sha256":MODEL_SHA,"source_sha256":SOURCE_SHA,
            "versions":{"mediapipe":mp.__version__,"av":av.__version__,"numpy":np.__version__,
                        "pillow":Image.__version__},
            "intervals_physical_pts_us":INTERVALS,"scales_are_divisors":SCALES,
            "target_identity_verified":False,"event_accuracy":"not_measured",
            "cropped_target_not_all_face_inventory":True,"captures":{}}
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for k,interval in INTERVALS.items():
            f=list(decode(getattr(a,k),interval))
            if not f:
                raise ValueError("No matching frames")
            h,w=f[0][1].shape[:2]
            if any(x.shape[:2]!=(h,w) for _,x in f):
                raise ValueError("Resolution changes within analyzed interval")
            row={"decoded_frames":len(f),"native_width_px":w,"native_height_px":h,
                 "temporal_decimation":temporal(f),"full_frame":stress(det,f)}
            if k=="cnbc":
                row["legacy_monitor_roi"]={"xyxy":[345,0,625,185],"stress":stress(det,f,(345,0,625,185))}
            result["captures"][k]=row
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
