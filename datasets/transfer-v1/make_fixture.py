"""Deterministic numeric domain-shift fixtures. No actual people/media/audio."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

# Domain shifts and nuisance shortcuts are deliberately imposed, not estimated.
DOMAINS = ("simulated_scripted", "simulated_spontaneous")
COUNTS = {"fit": 12, "calibration": 6, "test": 8}  # speakers; two labels each
NUISANCES = ("editing_context", "nearby_camera_cut", "subtitle_present", "background_audio_present", "character_proxy")
SEED = 36026


def clamp(value):
    return round(max(0.0,min(1.0,value)),6)


def fixture():
    rng = random.Random(SEED)
    rows = []
    labels = []
    for domain in DOMAINS:
        scripted = domain == DOMAINS[0]
        for split,n in COUNTS.items():
            for i in range(n):
                group = "SYNTHETIC_"+domain+"_"+split+"_"+str(i)+"_"
                # Slight random speaker-specific shift, shared within each speaker.
                offset = rng.uniform(-.09,.09)
                for y in (0,1):
                    direction = 2*y-1
                    # Low-level numeric signals mimic noisy observable disagreement
                    # features, not actual motion or speech detector outputs.
                    spread = .23 if scripted else .34
                    features = {
                        "signed_polarity_discrepancy":clamp(.5 + (.20 if scripted else .12)*direction+offset+rng.uniform(-spread,spread)),
                        "gesture_stability":clamp(.5 + (.15 if scripted else -.03)*direction+offset+rng.uniform(-spread,spread)),
                        "temporal_coincidence":clamp(.5 + (.13 if scripted else .21)*direction+rng.uniform(-spread,spread)),
                    }
                    # Production context flags deliberately correlate with y in
                    # script and reverse/lose correlation in simulated spontaneous.
                    align = ((.9,.8,.85,.75,.9) if scripted else (.2,.5,.3,.5,.15))
                    for name,prob in zip(NUISANCES,align,strict=True):
                        features[name] = y if rng.random()<prob else 1-y
                    quality = "valid"
                    if split == "test" and ((i,y) in ((0,1),(1,0))):
                        quality = "missing_channel" if y else "cut_spanning"
                        features = {k:features[k] for k in NUISANCES}
                    identifier = group+"case"+str(y)
                    rows.append({"id":identifier,"fixture":"synthetic","domain":domain,"endpoint":"observable_disagreement",
                        "technique_id":"EK-HEAD-SPEECH","speaker":group+"person","actor_id":group+"person",
                        "episode_id":group+"episode","character_id":group+"character","event_id":group+"event",
                        "source_sha256":sha256((group+"fixture-token-not-a-file").encode()).hexdigest(),
                        "split":split,"features":features,"quality_state":quality})
                    labels.append({"id":identifier,"label":y})
    return rows, labels


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: make_fixture.py NEW_OUTPUT_DIRECTORY")
    out = Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    rows,labels = fixture()
    for name, values in (("cases.jsonl",rows),("labels.jsonl",labels)):
        with (out/name).open("x",encoding="utf-8") as f:
            for value in values:
                f.write(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
