"""Private review windows for atif-evals' blind multiclass evaluation.

Public snapshots never include source IDs, turn labels or prompt text. This
opt-in export writes a bounded review dataset outside the repository, with
mode 0700 directories and 0600 files. Predictions remain separate from the
reviewer-facing trace.
"""
from __future__ import annotations

import hashlib,json,os,fcntl
from pathlib import Path
from .core import human_text,text_part
from .safe_io import DEFAULT_MAX_FILE_BYTES,ensure_private_dir,open_lock_file,read_regular_json
from .semantic import CLASSIFIER,SEMANTIC_TOPICS,RESOLUTION,EmbedClient,ResidualClient,analyze_run,compile_private_aliases
from .adapters import trajectories


def select_turns(records,n,seed):
    """Stable uniform sample of eligible human-input ordinals."""
    ranks=[]
    for sid,r in records.items():
        for ordinal in range(r["inputs"]):
            key=hashlib.sha256(f"{seed}\0{sid}\0{ordinal}".encode()).digest()
            ranks.append((key,sid,ordinal))
    return [(sid,ordinal) for _,sid,ordinal in sorted(ranks)[:max(0,n)]]


def _clip(s,limit):
    if len(s)<=limit:return s
    return s[:limit*2//3]+"\n[truncated]\n"+s[-limit//3:]


def review_window(obj,group,ordinal,prediction,cohort):
    steps=obj["steps"]
    inputs=[(i,t) for i,s in enumerate(steps) if isinstance(s,dict) and (t:=human_text(s))]
    if not 0<=ordinal<len(inputs):raise ValueError("review ordinal no longer exists")
    if prediction["topic"] not in SEMANTIC_TOPICS or prediction["resolution"] not in RESOLUTION:
        raise ValueError("invalid prediction")
    model_id=hashlib.sha256(f"{CLASSIFIER}\0{group}\0{ordinal}".encode()).hexdigest()[:24]
    sid="sample-"+model_id
    focus_original=inputs[ordinal][0]
    included=inputs[max(0,ordinal-2):min(len(inputs),ordinal+2)]
    window=[];focus=None
    for j,(i,text) in enumerate(included):
        if j:
            previous=included[j-1][0]
            prose=[text_part(s.get("message")) for s in steps[previous+1:i] if isinstance(s,dict) and s.get("source")=="agent"]
            if any(prose):window.append({"source":"agent","message":_clip(" ".join(t for t in prose if t),700)})
        window.append({"source":"user","message":_clip(text,2400 if i==focus_original else 900)})
        if i==focus_original:focus=len(window)
    for i,s in enumerate(window,1):s["step_id"]=i
    trace={"schema_version":"ATIF-v1.8","trajectory_id":sid,"agent":{"name":"collaboration-review-window","version":"1"},
           "extra":{"partial_capture":True,"capture_kind":"classification-review-window"},"steps":window}
    item={"id":sid,"group":group,"focus_step_id":focus,"prediction":prediction["topic"],"resolution":prediction["resolution"],"cohort":cohort}
    return trace,item


def write_bundle(path,rows):
    path=Path(path)
    path.mkdir(mode=0o700,parents=False,exist_ok=False)
    path.chmod(0o700); traces=path/"atif";traces.mkdir(mode=0o700)
    def save(p,data):
        fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,"O_NOFOLLOW",0),0o600)
        try:
            os.fchmod(fd,0o600)
        except BaseException:
            os.close(fd)
            raise
        with os.fdopen(fd,"w") as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
    for trace,item in rows:save(traces/(item["id"]+".json"),trace)
    save(path/"manifest.json",{"schema":"atif-classification/v1","classifier":CLASSIFIER,"classes":list(SEMANTIC_TOPICS),"samples":[item for _,item in rows]})
    return path


def export_review(config_path,output,n=40,diagnostic=20,seed="atif-topic-review-v1"):
    from .cli import expand_sources,atomic,file_fingerprint
    from .semantic_runner import cache_identity,CACHE_CONTRACT
    from .semantic import dedup_semantic
    cfg=read_regular_json(Path(config_path).expanduser(),follow_symlinks=True)
    state=ensure_private_dir(Path(cfg["state_dir"]).expanduser()).resolve()
    output=Path(output).expanduser().resolve()
    # Raw review windows must stay under the explicit local private state.
    if output.parent!=state or output.exists():raise ValueError("choose a new directory directly inside the private state directory")
    with open_lock_file(state/"semantic.lock") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache_path=state/"semantic-cache.json";cache=read_regular_json(cache_path)
        if cache.get("classifier")!=CLASSIFIER or cache.get("contract")!=CACHE_CONTRACT or cache.get("cache_identity")!=cache_identity(cfg["semantic"]):raise ValueError("refresh semantic analytics before sampling")
        sources={(str(p),fmt,h):p for p,fmt,h in expand_sources(cfg)}
        entries=sorted(cache["entries"].items())
        selected={r["id"]:r for r in dedup_semantic([r for _,e in entries if e.get("status")=="processed" for r in e["records"]])}
        best={}
        for key,entry in entries:
            if entry.get("status")!="processed":continue
            src,fmt,h=key.split("\0")
            for rec in entry["records"]:
                if rec["id"] not in best and selected.get(rec["id"])==rec:best[rec["id"]]=(key,rec)
        records={sid:r for sid,(_,r) in best.items()}
        rep=set(select_turns(records,n,seed))
        diagnostic_sessions=[]
        if diagnostic:
            # Purposeful error discovery, not a population sample. Prefer
            # sessions with the largest ambiguous input counts.
            ranked=sorted(records,key=lambda sid:(records[sid]["topics"].get("unknown",0)+records[sid]["resolution"].get("adjudicated",0),sid),reverse=True)
            diagnostic_sessions=[sid for sid in ranked[:4] if records[sid]["topics"].get("unknown",0)+records[sid]["resolution"].get("adjudicated",0)>0]
        wanted={sid for sid,_ in rep}|set(diagnostic_sessions)
        by_source={}
        for sid in wanted:by_source.setdefault(best[sid][0],set()).add(sid)
        max_bytes=int(cfg.get("max_file_bytes",DEFAULT_MAX_FILE_BYTES))
        embedding=None;residual=None;compiled=None;items=[];diag=[];seen=set()
        try:
            for key,ids in by_source.items():
                src,fmt,h=key.split("\0")
                file=sources.get((src,fmt,h))
                if file is None:raise ValueError("selected source is no longer configured")
                if file_fingerprint(file)!=cache["entries"][key]["fingerprint"]:
                    raise ValueError("selected source changed; refresh before review export")
                for obj in trajectories(file,fmt,max_bytes=max_bytes):
                    sid=obj.get("trajectory_id") or obj.get("session_id")
                    ident=hashlib.sha256((("Claude" if h=="Claude History" else h)+"\0"+str(sid)).encode()).hexdigest()
                    if ident not in ids:continue
                    record=best[ident][1]; index=record.get("turn_index")
                    if index is None:
                        if embedding is None:
                            opts=cfg["semantic"];embedding=EmbedClient(opts["python"])
                            compiled=compile_private_aliases(opts.get("topic_aliases"))
                            ro=opts.get("residual",{})
                            if ro.get("enabled"):residual=ResidualClient(ro["python"],ro["model_path"])
                        # Older aggregate-only caches can replay a selected
                        # session, but only accept it if published predictions
                        # are reproducible at the aggregate level.
                        replay=analyze_run(obj,h,embedding,residual,private_aliases=compiled)
                        if not replay or any(record[k]!=replay[k] for k in ("inputs","topics","resolution")):
                            raise ValueError("prediction replay drift; refresh with turn indexes before exporting")
                        index=replay["turn_index"];record["turn_index"]=index
                    if len(index)!=record["inputs"]:raise ValueError("review index length mismatch")
                    for ordinal,pred in enumerate(index):
                        if (ident,ordinal) in rep:items.append(review_window(obj,ident,ordinal,pred,"representative"));seen.add((ident,ordinal))
                        if ident in diagnostic_sessions and (ident,ordinal) not in rep and (pred["topic"]=="unknown" or pred["resolution"]=="adjudicated"):
                            rank=hashlib.sha256(f"{seed}-diagnostic\0{ident}\0{ordinal}".encode()).digest()
                            diag.append((rank,review_window(obj,ident,ordinal,pred,"diagnostic")))
                if file_fingerprint(file)!=cache["entries"][key]["fingerprint"]:raise ValueError("selected source changed during review export")
                # Persist only closed-label indices, not the extracted windows.
                atomic(cache_path,cache)
            if seen!=rep:raise ValueError("representative sample incomplete; nothing exported")
        finally:
            if embedding:embedding.close()
            if residual:residual.close()
        items.sort(key=lambda v:v[1]["id"])
        items.extend(row for _,row in sorted(diag,key=lambda x:x[0])[:diagnostic])
        if not items:raise ValueError("empty review sample")
        return write_bundle(output,items),len(rep),min(diagnostic,len(diag))
