"""Generate deterministic, artificial numeric inputs; no audio, video or people."""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from veritaslab.face_features import CHANNELS, canonical

ROLES = ("fit", "calibration", "evaluation")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def generate():
    rng = random.Random(20261224)
    cases, windows, frames, texts, voices = [], [], [], [], []
    for role, groups in zip(ROLES, (12, 6, 8), strict=True):
        for group in range(groups):
            group_id = f"SYNTHETIC_{role}_group_{group:02}"
            source = sha(group_id + ":not-a-media-file")
            for j in range(2):
                key = group_id + f"_row_{j}"
                truth = (j+group) % 2
                t0 = 3000*j
                common = {"id":key,"media_sha256":source,"start_ms":t0,"end_ms":t0+1000}
                cases.append(dict(common,group_id=group_id,speaker=group_id+"_speaker",
                                  split=role,fixture="synthetic",true=truth))
                window = dict(common, schema="blendshape_v1", alignment_reviewed=True,
                              shot_inventory_reviewed=True,
                              target_track="ephemeral-fixture-track",
                              tracking_run_sha256=sha("synthetic-numeric-detector-v1"))
                windows.append(window)
                # Artificial movement values are seeded noise, independent of the
                # toy label. These do not describe a person or even pixels.
                phase = rng.random()
                for i in range(10):
                    strength = max(0.0,min(1.0,0.35+rng.uniform(-.08,.08)))
                    frame = {"id":key,"media_sha256":source,"timestamp_ms":t0+50+100*i,
                             "track_id":"ephemeral-fixture-track","face_count":1,
                             "target_tracked":True,"cut":False,"tracking_confidence":.99,
                             "scores":{name:max(0,min(1,strength+(phase-.5)*.1+rng.uniform(-.03,.03)))
                                       for name in CHANNELS["blendshape_v1"]}}
                    if role=="evaluation" and group==1 and j==0 and i==5:
                        frame["cut"] = True
                    if role=="evaluation" and group==2 and j==1 and i==5:
                        frame.update(face_count=0,track_id=None,target_tracked=False,scores={})
                    frames.append(frame)
                text_row=dict(common,status="valid",features={
                    "p_true":max(0,min(1,.25+truth*.5+rng.uniform(-.4,.4)))})
                voice_row=dict(common,status="valid",features={
                    "f0_median_hz":rng.uniform(120,200),
                    "f0_p90_p10_hz":rng.uniform(10,55),
                    "internal_pause_total_ms":rng.uniform(0,200),
                    "speaking_rate_wpm":rng.uniform(100,250)})
                if role=="evaluation" and group==3 and j==0:
                    text_row.update(status="blocked",features=None)
                if role=="evaluation" and group==4 and j==1:
                    voice_row.update(status="blocked",features=None)
                texts.append(text_row)
                voices.append(voice_row)
    return cases, windows, frames, texts, voices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cases, windows, frames, texts, voices=generate()
    for name,rows in [("cases",cases),("windows",windows),("frames",frames),
                      ("text",texts),("voice",voices)]:
        (args.output/f"{name}.jsonl").write_text("".join(canonical(row)+"\n" for row in rows),encoding="utf-8")


if __name__=="__main__":
    main()
