"""Publish only the pinned aggregate, in small report shards; never rows or forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
FULL_SHA="546dae21652f4810a0c8727e04f476afa1781c62d2093ded5400f812ee6201fc"
META={"scope","protocol_sha256","versions","private_forecast_sha256","strict_raw_media_eligible",
      "bootstrap_draw_count","planned_test_speaker_blocks"}
ENDPOINT_META={"folds","macro","macro_deltas","test_speakers_represented"}

def canonical(report):
    return (json.dumps(report,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()

def compact(report):
    return (json.dumps(report,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()

def check(condition,message):
    if not condition:raise ValueError(message)

def project(raw,dest):
    data=raw.read_bytes()
    check(hashlib.sha256(data).hexdigest()==FULL_SHA,"Unexpected report bytes")
    report=json.loads(data)
    check(set(report)==META|{"endpoints"} and set(report["endpoints"])=={"pair","single"},"Unexpected aggregate keys")
    for item in report["endpoints"].values():
        check(set(item)==ENDPOINT_META,"Unexpected endpoint aggregate keys")
    result={k:report[k] for k in META}
    result["full_report_sha256"]=FULL_SHA
    result["shard_sha256"]={}
    files={}
    for endpoint in sorted(report["endpoints"]):
        shard=compact(report["endpoints"][endpoint])
        result["shard_sha256"][endpoint]=hashlib.sha256(shard).hexdigest()
        files[dest/("report."+endpoint+".aggregate.json")]=shard
    files[dest/"report.metadata.json"]=canonical(result)
    # Preflight *all* names, including dangling links, before creating anything.
    for path in files:
        if os.path.lexists(path):raise FileExistsError(path)
    dest.mkdir(parents=True,exist_ok=True)
    created=[]
    try:
        for path,contents in files.items():
            with path.open("xb") as f:
                info=os.fstat(f.fileno())
                created.append((path,info.st_dev,info.st_ino))
                f.write(contents)
    except BaseException:
        # Preserve any existing/racing files, roll back files this call created.
        for path,device,inode in reversed(created):
            try:
                info=path.lstat()
                if (info.st_dev,info.st_ino)==(device,inode):path.unlink()
            except FileNotFoundError:pass
        raise

def reassemble(folder):
    meta=json.loads((folder/"report.metadata.json").read_bytes())
    check(set(meta)==META|{"full_report_sha256","shard_sha256"},"Unexpected receipt fields")
    check(meta["full_report_sha256"]==FULL_SHA and set(meta["shard_sha256"])=={"pair","single"},"Changed receipt")
    report={k:meta[k] for k in META}
    report["endpoints"]={}
    for endpoint,sha in meta["shard_sha256"].items():
        raw=(folder/("report."+endpoint+".aggregate.json")).read_bytes()
        check(hashlib.sha256(raw).hexdigest()==sha,"Changed report shard")
        report["endpoints"][endpoint]=json.loads(raw)
    output=canonical(report)
    check(hashlib.sha256(output).hexdigest()==FULL_SHA,"Reassembled aggregate changed")
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    project(args.raw,args.dest)
    check(reassemble(args.dest)==args.raw.read_bytes(),"Projection changed content")
