"""Aggregate-only CLI, incremental cache, and explicit public JSON publisher."""
import argparse, base64, fcntl, glob, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
from .core import HARNESSES, aggregate, summarize_trajectory, validate_snapshot
from .adapters import FORMATS, trajectories

def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:json.dump(data,f,indent=2,ensure_ascii=False);f.write("\n")
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def expand_sources(config):
    seen=set();out=[]
    for source in config["sources"]:
        fmt,h=source["format"],source["harness"]
        if fmt not in FORMATS or h not in HARNESSES:raise ValueError("unsupported source")
        # Claude history index establishes interactive session provenance. Only read session IDs.
        ids=None
        if source.get("claude_history_index"):
            ids=set()
            for line in Path(source["claude_history_index"]).expanduser().open():
                try:
                    sid=json.loads(line).get("sessionId")
                    if isinstance(sid,str):ids.add(sid)
                except (ValueError,AttributeError):pass
        for pattern in source["globs"]:
            for name in glob.glob(os.path.expanduser(pattern),recursive=True):
                p=Path(name)
                if not p.is_file() and not (fmt=="harbor-job" and p.is_dir()):continue
                p=p.resolve()
                if ids is not None and p.stem not in ids:continue
                if fmt=="codex-session" and source.get("human_facing_only",False):
                    try:
                        with p.open() as file:
                            meta=json.loads(file.readline()).get("payload",{})
                            origin=meta.get("source")
                        if not isinstance(origin,str) or origin not in ("vscode","cli","desktop","exec") or meta.get("thread_source") not in (None,"user"):continue
                    except (OSError,ValueError,AttributeError):continue
                key=(str(p),fmt,h)
                if key in seen:continue
                seen.add(key);out.append((p,fmt,h))
    return out

def file_fingerprint(p):
    """Private source revision, including nested Harbor conversion inputs.

    Root directory mtime does not track edits to existing trial artifacts.
    Keep the second item as the input-byte bound used by both scanners.
    """
    p=Path(p)
    st=p.stat()
    if not p.is_dir():
        return [st.st_mtime_ns,st.st_size,st.st_ctime_ns,st.st_ino]
    names={"trajectory.json","trajectory.atif.jsonl","trajectory.atif-e.jsonl","result.json","reward.txt"}
    rows=[];size=0
    for item in sorted(p.rglob("*")):
        if item.name not in names or not item.is_file():continue
        f=item.stat();size+=f.st_size
        rows.append([item.relative_to(p).as_posix(),f.st_mtime_ns,f.st_size,f.st_ctime_ns,f.st_ino])
    return [st.st_mtime_ns,size,hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()]


def refresh(config_path,limit):
    cfg=json.loads(Path(config_path).expanduser().read_text())
    state=Path(cfg["state_dir"]).expanduser();state.mkdir(mode=0o700,parents=True,exist_ok=True)
    sources=expand_sources(cfg); discovered=len(sources)
    with (state/"refresh.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache_path=state/"cache.json"; old=json.loads(cache_path.read_text()) if cache_path.exists() else {}
        if old.get("version")!=2:old={"version":2,"entries":{}}
        cache=old["entries"]
        work=[];active={}; max_bytes=int(cfg.get("max_file_bytes",150_000_000))
        for p,fmt,h in sources:
            key=str(p)+"\0"+fmt+"\0"+h
            try:fp=file_fingerprint(p)
            except OSError:continue
            entry=cache.get(key)
            if entry and entry["fingerprint"]==fp and entry["status"]!="failed":
                active[key]=entry
            elif fp[1]>max_bytes:
                active[key]={"fingerprint":fp,"status":"skipped","records":[]}
            else:work.append((p,fmt,h,key,fp))
        # Recent changes first; capped batches bound CPU load and make backfill resumable.
        work.sort(key=lambda x:x[4][0],reverse=True)
        bytes_used=0; jobs=0
        for p,fmt,h,key,fp in work:
            if jobs>=limit or (jobs and bytes_used+fp[1]>int(cfg.get("max_batch_bytes",250_000_000))):break
            if fmt=="harbor-job": pass  # explicit only; no directory recursion by default
            try:
                recs=[r for obj in trajectories(p,fmt) if (r:=summarize_trajectory(obj,h))]
                if file_fingerprint(p)!=fp:raise ValueError("source changed during scan")
                active[key]={"fingerprint":fp,"status":"processed","records":recs}
            except Exception:
                # A converter error may contain raw prompts or paths. Only store its count.
                active[key]={"fingerprint":fp,"status":"failed","records":[]}
            bytes_used+=fp[1];jobs+=1
        end_sources=expand_sources(cfg)
        end_keys=set()
        for p,fmt,h in end_sources:
            key=str(p)+"\0"+fmt+"\0"+h;end_keys.add(key)
            if key not in active:continue
            try:unchanged=file_fingerprint(p)==active[key]["fingerprint"]
            except OSError:unchanged=False
            if not unchanged:active.pop(key)
        active={k:v for k,v in active.items() if k in end_keys}
        discovered=len(end_keys)
        status={k:sum(e["status"]==k for e in active.values()) for k in ("processed","failed","skipped")}
        status.update(discovered=discovered,pending=discovered-len(active))
        records=[r for e in active.values() for r in e["records"]]
        snapshot=aggregate(records,status)
        atomic(cache_path,{"version":2,"entries":active})
        previous=state/"public-snapshot.json"
        if not status["pending"] and not status["failed"] and snapshot["inputs"]>0 and (
            not previous.exists() or snapshot["inputs"]>=json.loads(previous.read_text()).get("inputs",0)):
            atomic(previous,snapshot)
        else:atomic(state/"candidate-public-snapshot.json",snapshot)
        return snapshot

def publish(snapshot,repo,user):
    validate_snapshot(snapshot)
    if snapshot["inputs"]==0:raise ValueError("refusing empty public snapshot")
    if snapshot["coverage"]["pending"] or snapshot["coverage"]["failed"]:return "incomplete scan; previous snapshot retained"
    if not repo.startswith(user+"/") or repo.count("/")!=1:raise ValueError("repository must be owned by the explicit publishing account")
    token=subprocess.check_output(["gh","auth","token","--user",user],text=True).strip()
    env={**os.environ,"GH_TOKEN":token}
    def api(path,*args,input=None):
        r=subprocess.run(["gh","api",path,*args],input=input,text=True,capture_output=True,env=env)
        if r.returncode:raise RuntimeError("GitHub API request failed; verify selected account and existing public data file")
        return json.loads(r.stdout)
    if api("user").get("login")!=user:raise ValueError("GitHub identity mismatch")
    path=f"repos/{repo}/contents/data/public-snapshot.json"
    old=api(path); prev=json.loads(base64.b64decode(old["content"]))
    if {k:v for k,v in prev.items() if k!="generated_at"}=={k:v for k,v in snapshot.items() if k!="generated_at"}:
        return "unchanged"
    # Never replace an earlier fuller corpus with an empty/accidentally incomplete scan.
    if prev.get("schema")==snapshot["schema"] and snapshot["inputs"]<prev.get("inputs",0) :
        return "smaller census requires explicit review; previous snapshot retained"
    body={"message":"Update aggregate ATIF analytics snapshot","sha":old["sha"],"content":base64.b64encode((json.dumps(snapshot,indent=2)+"\n").encode()).decode()}
    api(path,"--method","PUT","--input","-",input=json.dumps(body))
    return "published aggregate snapshot"

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("analyze",help="Read explicit ATIF files or directories")
    a.add_argument("paths",nargs="+",type=Path);a.add_argument("--harness",choices=HARNESSES,default="ATIF")
    dg=sub.add_parser("diagnose",help="local observable-response diagnostic report over explicit trace files")
    dg.add_argument("paths",nargs="+",type=Path);dg.add_argument("--from",dest="fmt",choices=[f for f in FORMATS if f!="harbor-job"],default="atif");dg.add_argument("--private-queue",type=Path);dg.add_argument("--queue-limit",type=int,default=10)
    dr=sub.add_parser("diagnose-receipts",help="local aggregate of independently matched partial decision outcomes")
    dr.add_argument("traces",type=Path);dr.add_argument("--receipts",type=Path,required=True);dr.add_argument("--receipt-sha256",required=True,help="digest obtained from the independent verifier")
    r=sub.add_parser("refresh",help="Incrementally convert configured sources, aggregate, and optionally publish")
    r.add_argument("--config",required=True);r.add_argument("--limit",type=int,default=250);r.add_argument("--publish",action="store_true")
    rv=sub.add_parser("review-bundle",help="export a bounded, private ATIF topic review sample for atif-evals")
    rv.add_argument("--config",required=True);rv.add_argument("--out",required=True,type=Path);rv.add_argument("--representative",type=int,default=40);rv.add_argument("--diagnostic",type=int,default=20)
    sr=sub.add_parser("semantic-refresh",help="Run offline semantic analytics over the configured sources")
    sr.add_argument("--config",required=True);sr.add_argument("--limit",type=int,default=250);sr.add_argument("--publish",action="store_true")
    c=sub.add_parser("publish",help="Publish a validated aggregate file to the configured public repo")
    c.add_argument("snapshot",type=Path);c.add_argument("--repo",required=True);c.add_argument("--user",required=True)
    ns=p.parse_args()
    if ns.command=="analyze":
        files=sorted(set(q for x in ns.paths for q in (x.glob("*.json") if x.is_dir() else [x])))
        records=[];failed=0
        for f in files:
            try:records.extend(summarize_trajectory(t,ns.harness) for t in trajectories(f,"atif"))
            except Exception:failed+=1
        print(json.dumps(aggregate(records,{"discovered":len(files),"processed":len(files)-failed,"failed":failed}),indent=2))
    elif ns.command=="diagnose":
        from .diagnose import diagnose,write_private_queue
        try:
            report,queue=diagnose(ns.paths,ns.queue_limit,ns.fmt)
            if ns.private_queue is not None:write_private_queue(ns.private_queue,queue)
        except (ValueError,OSError,ImportError) as exc:
            p.exit(1,"diagnostic failed: check ATIF inputs, installed atif-evals and queue destination; no report published\n")
        print(json.dumps(report,indent=2))
    elif ns.command=="diagnose-receipts":
        try:
            from atif_evals.receipts import join
            report=join(ns.traces,ns.receipts,ns.receipt_sha256)
        except (ValueError,OSError,ImportError):
            p.exit(1,"receipt diagnostic failed: check independent digest, inputs and atif-evals version; no report published\n")
        print(json.dumps(report,indent=2))
    elif ns.command=="refresh":
        s=refresh(ns.config,max(1,ns.limit))
        print(json.dumps({"inputs":s["inputs"],"sessions":s["sessions"],"coverage":s["coverage"]}))
        if ns.publish:
            cfg=json.loads(Path(ns.config).expanduser().read_text())["publish"]
            print(publish(s,cfg["repo"],cfg["user"]))
        regular_config=json.loads(Path(ns.config).expanduser().read_text())
        if regular_config.get("semantic",{}).get("enabled"):
            run_semantic(ns.config,ns.limit,ns.publish)
    elif ns.command=="semantic-refresh":run_semantic(ns.config,ns.limit,ns.publish)
    elif ns.command=="review-bundle":
        from .review_bridge import export_review
        out,n,d=export_review(ns.config,ns.out,max(1,ns.representative),max(0,ns.diagnostic))
        print(json.dumps({"bundle":str(out),"representative":n,"diagnostic":d}))
    else:print(publish(json.loads(ns.snapshot.read_text()),ns.repo,ns.user))

def run_semantic(config,limit,do_publish):
    from .semantic_runner import refresh_semantic,publish_semantic,read_ready_flow
    s=refresh_semantic(config,max(1,limit))
    print(json.dumps({"semantic_inputs":s["inputs"],"semantic_sessions":s["sessions"],"coverage":s["coverage"]}))
    cfg=json.loads(Path(config).expanduser().read_text())
    flow=read_ready_flow(Path(cfg["state_dir"]).expanduser(),s)
    project=None
    project_enabled=cfg.get("projects",{}).get("publish",False)
    if project_enabled and flow is not None:
        from .project import refresh_projects
        try:
            project=refresh_projects(cfg,s)
        except (ValueError,OSError):
            print("project attribution incomplete; previous public snapshot retained")
            return
        print(json.dumps({"project_inputs":sum(p["inputs"] for p in project["projects"]),"project_groups":len(project["projects"])}))
    if do_publish:
        if not cfg.get("semantic",{}).get("publish_paired",False):
            print("paired publication disabled; enable after reviewing the complete local snapshot")
            return
        if project_enabled and project is None:
            print("matching project aggregate unavailable; previous public snapshot retained")
            return
        print(publish_semantic(s,cfg["publish"]["repo"],cfg["publish"]["user"],flow,project))
