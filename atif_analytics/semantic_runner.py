"""Incremental local semantic scan and atomic paired aggregate publication."""
import base64,contextlib,fcntl,hashlib,json,os,re,subprocess,time
from pathlib import Path
from .cli import GH_TIMEOUT,atomic,encode_github_branch,expand_sources,file_fingerprint,read_cache,snapshots_substantively_equal,validate_github_target
from .adapters import converter_identity,trajectories
from .core import validate_snapshot
from .flow import SCHEMA as FLOW_SCHEMA, aggregate_flow, paired_privacy_audit, validate_flow
from .safe_io import DEFAULT_MAX_FILE_BYTES,ensure_private_dir,open_lock_file,read_regular_json
from .semantic import SCHEMA as SEMANTIC_SCHEMA,CLASSIFIER,EmbedClient,ResidualClient,analyze_run,aggregate_semantic,validate_semantic,dedup_semantic,compile_private_aliases

CACHE_CONTRACT="flow-cache-v2"
MAX_WORKER_RESPAWNS=3


def _worker_dead(client):
    if client is None:return True
    alive=getattr(client,"alive",None)
    if alive is not None:return not alive
    child=getattr(client,"child",None)
    if child is not None:return child.poll() is not None
    return False

def cache_identity(options):
    """Private cache fingerprint: config + model/algorithm + shared converter."""
    version,converter_digest=converter_identity()
    # The aliases and local model paths remain local; their digest is *not*
    # part of the published snapshot, where private terms must not appear.
    value={"contract":CACHE_CONTRACT,"classifier":CLASSIFIER,"flow":FLOW_SCHEMA,
           "converter":version,"converter_digest":converter_digest,
           "topic_aliases":options.get("topic_aliases",{}),
           "python":options.get("python"),"residual":options.get("residual",{})}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def complete(snapshot):
    return (snapshot["inputs"]>0 and snapshot["coverage"]["pending"]==0
            and snapshot["coverage"]["failed"]==0)

def refresh_semantic(config_path,limit=250,*,now_ns=None,_locked=False):
    cfg=read_regular_json(Path(config_path).expanduser(),follow_symlinks=True)
    options=cfg["semantic"]
    compiled=compile_private_aliases(options.get("topic_aliases"))
    identity=cache_identity(options)
    state=ensure_private_dir(Path(cfg["state_dir"]).expanduser())
    scan_now=time.time_ns() if now_ns is None else now_ns
    lock_ctx=contextlib.nullcontext() if _locked else open_lock_file(state/"semantic.lock")
    with lock_ctx as lock:
        if lock is not None:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A staging cache can be incomplete and never replaces the last good
        # cache or aggregate pair. Resume by contract + private config identity.
        path=state/"semantic-cache.json"; staging=state/"semantic-work-cache.json"
        def entries(p):
            o=read_cache(p)
            return o.get("entries",{}) if (o.get("classifier")==CLASSIFIER and o.get("cache_identity")==identity and o.get("contract")==CACHE_CONTRACT) else {}
        cache={**entries(path),**entries(staging)}
        valid_cache={k:v for k,v in cache.items()
                     if isinstance(v,dict) and v.get("status")!="failed"
                     and all("flow" in r for r in v.get("records",[]))}
        unsettled_retained=set()
        sources=expand_sources(cfg,now_ns=scan_now,settled_fallback=valid_cache,unsettled_out=unsettled_retained)
        start_keys={str(p)+"\0"+fmt+"\0"+h for p,fmt,h in sources}
        active={};work=[];max_bytes=int(cfg.get("max_file_bytes",DEFAULT_MAX_FILE_BYTES))
        for p,fmt,h in sources:
            key=str(p)+"\0"+fmt+"\0"+h
            if key in unsettled_retained:
                active[key]=valid_cache[key]
                continue
            try:fp=file_fingerprint(p)
            except OSError:continue # remains pending, never silently dropped
            entry=cache.get(key)
            if (entry and entry["fingerprint"]==fp and entry["status"]!="failed"
                and all("flow" in r for r in entry["records"])):active[key]=entry
            elif fp[1]>max_bytes:active[key]={"fingerprint":fp,"status":"skipped","records":[]}
            else:work.append((p,fmt,h,key,fp))
        work.sort(key=lambda x:x[4][0],reverse=True)
        # History projection is large in turns but small on disk. Process it
        # first, then recent changes, within explicit count and byte bounds.
        work.sort(key=lambda x:x[1]!="claude-history")
        def envelope(entries):
            return {"classifier":CLASSIFIER,"cache_identity":identity,"contract":CACHE_CONTRACT,"entries":entries}
        model=None; residual=None;used=0;jobs=0
        embed_respawns=0;residual_respawns=0
        ro=options.get("residual",{})
        residual_enabled=bool(ro.get("enabled"))
        worker_exhausted=False
        try:
            if work:
                model=EmbedClient(options["python"])
                if residual_enabled:residual=ResidualClient(ro["python"],ro["model_path"])
            for p,fmt,h,key,fp in work:
                if jobs>=limit or (jobs and used+fp[1]>int(options.get("max_batch_bytes",750000000))):break
                if worker_exhausted:break
                if _worker_dead(model):
                    if embed_respawns>=MAX_WORKER_RESPAWNS:
                        worker_exhausted=True;break
                    if model is not None:model.close()
                    try:model=EmbedClient(options["python"])
                    except Exception:
                        model=None;worker_exhausted=True;break
                    embed_respawns+=1
                if residual_enabled and _worker_dead(residual):
                    if residual_respawns>=MAX_WORKER_RESPAWNS:
                        worker_exhausted=True;break
                    if residual is not None:residual.close()
                    try:residual=ResidualClient(ro["python"],ro["model_path"])
                    except Exception:
                        residual=None;worker_exhausted=True;break
                    residual_respawns+=1
                try:
                    records=[r for obj in trajectories(p,fmt,max_bytes=max_bytes) if (r:=analyze_run(obj,h,model,residual,private_aliases=compiled))]
                    if file_fingerprint(p)!=fp:raise ValueError("source changed during scan")
                    active[key]={"fingerprint":fp,"status":"processed","records":records}
                except Exception:
                    # Never persist error text; it can contain private input.
                    active[key]={"fingerprint":fp,"status":"failed","records":[]}
                used+=fp[1];jobs+=1
                if jobs%10==0:atomic(staging,envelope({**cache,**active}))
        finally:
            if model:model.close()
            if residual:residual.close()
        # Final source census: do not publish if a previously cached source
        # changed, was deleted, or a new eligible source appeared mid-scan.
        end_sources=expand_sources(cfg,now_ns=scan_now,include_unsettled=start_keys-unsettled_retained,settled_fallback=valid_cache)
        end_keys=set()
        for p,fmt,h in end_sources:
            key=str(p)+"\0"+fmt+"\0"+h;end_keys.add(key)
            if key in unsettled_retained:continue
            e=active.get(key)
            if e is not None:
                try:unchanged=file_fingerprint(p)==e["fingerprint"]
                except OSError:unchanged=False
                if not unchanged:active.pop(key,None)
        active={key:e for key,e in active.items() if key in end_keys}
        status={k:sum(e["status"]==k for e in active.values()) for k in ("processed","failed","skipped")}
        status.update(discovered=len(end_sources),pending=len(end_sources)-len(active))
        rows=dedup_semantic([r for e in active.values() for r in e["records"]])
        flow_k=options.get("flow_min_count",5)
        s=aggregate_semantic(rows,status,min_count=flow_k,min_sessions=flow_k)
        # Only close-label caches stay on disk. An incomplete scan can be
        # reported to the caller, but the last complete snapshots stay intact.
        atomic(staging,envelope(active))
        if complete(s):
            flow=aggregate_flow(rows,s,k=flow_k)
            validate_semantic(s);validate_flow(flow,s)
            if not paired_privacy_audit(s,flow)["ok"]:
                raise ValueError("paired privacy audit failed")
            previous=state/"semantic-snapshot.json"
            if previous.exists() and read_regular_json(previous).get("inputs",0)>s["inputs"]:
                # A completed smaller census is available for explicit review,
                # not automatic promotion or publication.
                atomic(state/"candidate-flow-snapshot.json",flow)
                atomic(state/"candidate-semantic-snapshot.json",s)
                return s
            # Preserve one original cache for private before/after diagnostics.
            if path.exists():
                existing_cache=read_cache(path)
                if existing_cache and existing_cache.get("classifier")!=CLASSIFIER:
                    backup=state/"semantic-cache-before-flow.json"
                    if not backup.exists():atomic(backup,existing_cache)
            # Each file uses atomic replacement. The shared metadata and
            # digest allow readers to reject any momentary mismatched pair.
            atomic(state/"flow-snapshot.json",flow)
            atomic(previous,s)
            atomic(path,envelope(active))
        return s

def read_ready_flow(state,semantic):
    if not complete(semantic):return None
    p=Path(state)/"flow-snapshot.json"
    if not p.exists():return None
    v=read_regular_json(p)
    try:return validate_flow(v,semantic)
    except ValueError:return None

def publish_semantic(snapshot,repo,user,flow=None,project=None,public=None,branch=None):
    """Commit all complete matching snapshots atomically to a fixed branch.

    Git data API builds one tree/commit with all files, then fast-forwards
    the ref without force. A conflict leaves the published set unchanged.
    """
    validate_semantic(snapshot)
    if snapshot["schema"]!=SEMANTIC_SCHEMA:raise ValueError("legacy semantic snapshots are readable but not publishable")
    if not complete(snapshot):return "incomplete semantic scan; public snapshot retained"
    if flow is None:return "matching flow snapshot unavailable; public snapshot retained"
    validate_flow(flow,snapshot)
    if flow["privacy"]["min_count"]<snapshot["privacy"]["min_count"]:raise ValueError("flow threshold is below the semantic threshold")
    if project is not None:
        from .project import validate_project_snapshot
        validate_project_snapshot(project,snapshot)
    if public is not None:
        validate_snapshot(public)
        if public["inputs"]==0 or public["coverage"]["pending"] or public["coverage"]["failed"]:
            return "incomplete scan; previous snapshot retained"
        if (public["inputs"],public["sessions"])!=(snapshot["inputs"],snapshot["sessions"]):
            return "lexical and semantic corpus differ; previous public snapshots retained"
    if not paired_privacy_audit(snapshot,flow,project,public=public)["ok"]:
        raise ValueError("paired privacy audit failed")
    validate_github_target(repo,user)
    if branch is not None:
        encode_github_branch(branch)
    token=subprocess.check_output(["gh","auth","token","--user",user],text=True,timeout=GH_TIMEOUT).strip()
    env={**os.environ,"GH_TOKEN":token}
    def api(path,*args,input=None,missing=False):
        result=subprocess.run(["gh","api",path,*args],input=json.dumps(input) if input is not None else None,text=True,capture_output=True,env=env,timeout=GH_TIMEOUT)
        if result.returncode:
            if missing and "HTTP 404" in result.stderr:return None
            raise RuntimeError("paired aggregate GitHub API operation failed")
        return json.loads(result.stdout)
    if api("user").get("login")!=user:raise ValueError("GitHub identity mismatch")
    remote=api(f"repos/{repo}")
    if remote.get("owner",{}).get("login")!=user:raise ValueError("repo ownership mismatch")
    target_branch=branch if branch is not None else remote.get("default_branch")
    encoded_branch=encode_github_branch(target_branch)
    ref_path=f"repos/{repo}/git/refs/heads/{encoded_branch}"
    head=api(ref_path)["object"]["sha"]
    if not isinstance(head,str) or not re.fullmatch(r"[A-Za-z0-9._-]+",head) or head.startswith("-") or ".." in head:
        raise ValueError("invalid head revision")
    commit=api(f"repos/{repo}/git/commits/{head}")
    folders={"data/semantic-snapshot.json":snapshot,"data/flow-snapshot.json":flow}
    if project is not None:folders["data/project-snapshot.json"]=project
    if public is not None:folders["data/public-snapshot.json"]=public
    # Existing named-project companions must never silently become stale.
    if project is None and api(f"repos/{repo}/contents/data/project-snapshot.json?ref={head}",missing=True):
        return "matching project aggregate required; previous public snapshots retained"
    if public is None and api(f"repos/{repo}/contents/data/public-snapshot.json?ref={head}",missing=True):
        return "matching lexical aggregate required; publish with refresh --publish"
    prev={}
    for name in folders:
        old=api(f"repos/{repo}/contents/{name}?ref={head}",missing=True)
        if old:prev[name]=json.loads(base64.b64decode(old["content"]))
    old_sem=prev.get("data/semantic-snapshot.json",{})
    if old_sem.get("inputs",0)>snapshot["inputs"]:return "smaller corpus; public snapshot retained"
    if any((old_sem.get("privacy") or {}).get(k,0)>snapshot["privacy"][k] for k in ("min_count","min_sessions")):
        return "lower privacy threshold requires explicit review; public snapshot retained"
    if public is not None and "data/public-snapshot.json" in prev:
        old_pub=prev["data/public-snapshot.json"]
        if old_pub.get("schema")==public["schema"] and public["inputs"]<old_pub.get("inputs",0):
            return "smaller corpus; public snapshot retained"
    if project is not None and "data/project-snapshot.json" in prev:
        from .project import public_project_update_safe
        if not public_project_update_safe(prev["data/project-snapshot.json"],project):
            return "project count change below privacy threshold; public companion retained"

    if all(name in prev and snapshots_substantively_equal(prev[name],value) for name,value in folders.items()):
        return "aggregate unchanged; public snapshot retained"
    tree=[]
    for name,value in folders.items():
        content=base64.b64encode((json.dumps(value,indent=2,allow_nan=False)+"\n").encode()).decode()
        blob=api(f"repos/{repo}/git/blobs","--method","POST","--input","-",input={"content":content,"encoding":"base64"})
        tree.append({"path":name,"mode":"100644","type":"blob","sha":blob["sha"]})
    new_tree=api(f"repos/{repo}/git/trees","--method","POST","--input","-",input={"base_tree":commit["tree"]["sha"],"tree":tree})
    message="Refresh matched ATIF analytics aggregates" if public is not None else "Refresh matched semantic and conversation flow aggregates"
    new_commit=api(f"repos/{repo}/git/commits","--method","POST","--input","-",input={"message":message,"tree":new_tree["sha"],"parents":[head]})
    # Avoid knowingly updating a changed remote ref; the service also rejects
    # non-fast-forward changes if another writer wins after this check.
    if api(ref_path)["object"]["sha"]!=head:return "public branch changed; paired aggregate retained"
    api(ref_path,"--method","PATCH","--input","-",input={"sha":new_commit["sha"],"force":False})
    return "published paired semantic and flow aggregates"
