"""Incremental local semantic scan and publication of a dedicated aggregate."""
import base64,fcntl,json,os,subprocess
from pathlib import Path
from .cli import atomic,expand_sources
from .adapters import trajectories
from .semantic import CLASSIFIER,EmbedClient,ResidualClient,analyze_run,aggregate_semantic,validate_semantic

def refresh_semantic(config_path,limit=250):
    cfg=json.loads(Path(config_path).expanduser().read_text())
    options=cfg["semantic"]
    state=Path(cfg["state_dir"]).expanduser()
    state.mkdir(mode=0o700,parents=True,exist_ok=True)
    sources=expand_sources(cfg)
    with (state/"semantic.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=state/"semantic-cache.json"
        old=json.loads(path.read_text()) if path.exists() else {}
        cache=old.get("entries",{}) if old.get("classifier")==CLASSIFIER else {}
        active={};work=[]
        for p,fmt,h in sources:
            try:st=p.stat()
            except OSError:continue
            key=str(p)+"\0"+fmt+"\0"+h; fp=[st.st_mtime_ns,st.st_size]
            entry=cache.get(key)
            if entry and entry["fingerprint"]==fp and entry["status"]!="failed":active[key]=entry
            elif st.st_size>int(cfg.get("max_file_bytes",150000000)):active[key]={"fingerprint":fp,"status":"skipped","records":[]}
            else:work.append((p,fmt,h,key,fp))
        work.sort(key=lambda x:x[4][0],reverse=True)
        # History projection is large in turns but small on disk. Schedule
        # other recent changes after it, and resume incomplete scans.
        work.sort(key=lambda x:x[1]!="claude-history")
        model=None; residual=None;used=0;jobs=0
        try:
            if work:
                model=EmbedClient(options["python"])
                ro=options.get("residual",{})
                if ro.get("enabled"):residual=ResidualClient(ro["python"],ro["model_path"])
            for p,fmt,h,key,fp in work:
                if jobs>=limit or (jobs and used+fp[1]>int(options.get("max_batch_bytes",750000000))):break
                try:
                    records=[r for obj in trajectories(p,fmt) if (r:=analyze_run(obj,h,model,residual))]
                    active[key]={"fingerprint":fp,"status":"processed","records":records}
                except Exception:
                    active[key]={"fingerprint":fp,"status":"failed","records":[]}
                used+=fp[1];jobs+=1
                if jobs%10==0:atomic(path,{"classifier":CLASSIFIER,"entries":{**cache,**active}})
        finally:
            if model:model.close()
            if residual:residual.close()
        status={k:sum(e["status"]==k for e in active.values()) for k in ("processed","failed","skipped")}
        status.update(discovered=len(sources),pending=len(sources)-len(active))
        s=aggregate_semantic([r for e in active.values() for r in e["records"]],status)
        atomic(path,{"classifier":CLASSIFIER,"entries":active})
        atomic(state/"semantic-snapshot.json",s)
        return s

def publish_semantic(snapshot,repo,user):
    validate_semantic(snapshot)
    if snapshot["inputs"]==0 or snapshot["coverage"]["pending"] or snapshot["coverage"]["failed"]:
        return "incomplete semantic scan; public snapshot retained"
    if not repo.startswith(user+"/") or repo.count("/")!=1:raise ValueError("repo identity mismatch")
    token=subprocess.check_output(["gh","auth","token","--user",user],text=True).strip()
    env={**os.environ,"GH_TOKEN":token}
    def api(path,*args,input=None):
        return subprocess.run(["gh","api",path,*args],input=input,text=True,capture_output=True,env=env)
    ident=api("user")
    if ident.returncode or json.loads(ident.stdout).get("login")!=user:raise ValueError("GitHub identity mismatch")
    # Fixed path and fixed schema; no dynamic file names or transcript text.
    path=f"repos/{repo}/contents/data/semantic-snapshot.json"
    old=api(path)
    body={"message":"Update aggregate semantic collaboration analytics","content":base64.b64encode((json.dumps(snapshot,indent=2)+"\n").encode()).decode()}
    if old.returncode==0:
        remote=json.loads(old.stdout); prev=json.loads(base64.b64decode(remote["content"]))
        if {k:v for k,v in snapshot.items() if k!="generated_at"}=={k:v for k,v in prev.items() if k!="generated_at"}:return "semantic aggregate unchanged"
        if prev.get("inputs",0)>snapshot["inputs"]:return "smaller corpus; public semantic snapshot retained"
        body["sha"]=remote["sha"]
    elif "HTTP 404" not in old.stderr:raise RuntimeError("semantic snapshot read failed")
    result=api(path,"--method","PUT","--input","-",input=json.dumps(body))
    if result.returncode:raise RuntimeError("semantic snapshot publish failed")
    return "published semantic aggregate"
