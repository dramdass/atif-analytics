"""Aggregate-only CLI, incremental cache, and explicit public JSON publisher."""
import argparse, base64, contextlib, errno, fcntl, glob, hashlib, json, math, os, re, stat, subprocess, sys, tempfile, time, urllib.parse
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from . import __version__
from .core import HARNESSES, aggregate, summarize_trajectory, validate_snapshot
from .adapters import FORMATS, converter_identity, trajectories
from .safe_io import (
    DEFAULT_MAX_FILE_BYTES,
    ensure_private_dir,
    has_symlink_under,
    open_lock_file,
    read_regular_json,
    read_regular_lines_prefix,
    read_regular_text,
    split_lines,
    static_glob_prefix,
)

GH_USER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
GH_REPO_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
GH_BRANCH = re.compile(r"^[A-Za-z0-9._/-]{1,255}$")
GH_TIMEOUT = 60


def snapshots_substantively_equal(prev, cur):
    """Compare public snapshots ignoring timestamps, digests, and zero-input coverage churn."""
    if not isinstance(prev, dict) or not isinstance(cur, dict):
        return False
    pc = prev.get("coverage")
    cc = cur.get("coverage")
    ignore_processed = (
        isinstance(pc, dict) and isinstance(cc, dict)
        and type(pc.get("failed")) is int and pc.get("failed") == 0
        and type(pc.get("pending")) is int and pc.get("pending") == 0
        and type(cc.get("failed")) is int and cc.get("failed") == 0
        and type(cc.get("pending")) is int and cc.get("pending") == 0
    )
    def _normalize(obj):
        out = {}
        for k, v in obj.items():
            if k in ("generated_at", "snapshot_digest", "semantic_digest"):
                continue
            if k == "coverage" and ignore_processed and isinstance(v, dict):
                out[k] = {ck: cv for ck, cv in v.items() if ck not in ("discovered", "processed")}
            else:
                out[k] = v
        return out
    return _normalize(prev) == _normalize(cur)


def validate_github_target(repo, user):
    if not isinstance(user, str) or not GH_USER.fullmatch(user):
        raise ValueError("invalid GitHub user")
    if not isinstance(repo, str) or not repo.startswith(user + "/") or repo.count("/") != 1:
        raise ValueError("repository must be owned by the explicit publishing account")
    name = repo.split("/", 1)[1]
    if not GH_REPO_NAME.fullmatch(name) or name in (".", "..") or ".." in name or name.startswith("-"):
        raise ValueError("invalid GitHub repository")


def encode_github_branch(branch):
    if (not isinstance(branch, str) or not GH_BRANCH.fullmatch(branch)
            or branch.startswith(("/", "-", ".")) or branch.endswith(("/", "."))
            or ".." in branch or "//" in branch or branch.endswith(".lock")):
        raise ValueError("invalid GitHub branch")
    return urllib.parse.quote(branch, safe="")


def settle_window_ns(config):
    val = config.get("settle_seconds", 0)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise ValueError("settle_seconds must be a non-negative number")
    return int(val * 1_000_000_000)


def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def expand_sources(config, *, now_ns=None, include_unsettled=None, settled_fallback=None, unsettled_out=None):
    seen=set();out=[]
    max_bytes=int(config.get("max_file_bytes",DEFAULT_MAX_FILE_BYTES))
    settle_ns=settle_window_ns(config)
    if now_ns is None:now_ns=time.time_ns()
    for source in config["sources"]:
        fmt,h=source["format"],source["harness"]
        if fmt not in FORMATS or h not in HARNESSES:raise ValueError("unsupported source")
        # Claude history index establishes interactive session provenance. Only read session IDs.
        ids=None
        if source.get("claude_history_index"):
            ids=set()
            hist_text=read_regular_text(Path(source["claude_history_index"]).expanduser(),max_bytes=max_bytes)
            for line in split_lines(hist_text):
                try:
                    sid=json.loads(line).get("sessionId")
                    if isinstance(sid,str):ids.add(sid)
                except (ValueError,AttributeError,RecursionError):pass
        for pattern in source["globs"]:
            base=static_glob_prefix(pattern)
            for name in glob.glob(os.path.expanduser(pattern),recursive=True):
                p=Path(name)
                if has_symlink_under(p,base):continue
                try:lst=os.lstat(p)
                except OSError:continue
                is_harbor=fmt=="harbor-job" and stat.S_ISDIR(lst.st_mode)
                if not stat.S_ISREG(lst.st_mode) and not is_harbor:continue
                p=p.resolve()
                if ids is not None and p.stem not in ids:continue
                key_str=str(p)+"\0"+fmt+"\0"+h
                retained_unsettled=False
                if settle_ns>0:
                    if is_harbor:
                        try:mtime_ns=file_fingerprint(p)[0]
                        except OSError:continue
                    else:mtime_ns=lst.st_mtime_ns
                    if now_ns-mtime_ns<settle_ns:
                        if include_unsettled is not None and key_str in include_unsettled:
                            pass
                        elif settled_fallback is not None and key_str in settled_fallback:
                            retained_unsettled=True
                        else:
                            continue
                if not retained_unsettled and fmt=="codex-session" and source.get("human_facing_only",False):
                    try:
                        lines,_=read_regular_lines_prefix(p,1,max_bytes=max_bytes,check_file_size=False)
                        meta=json.loads(lines[0]).get("payload",{}) if lines else {}
                        origin=meta.get("source")
                        if not isinstance(origin,str) or origin not in ("vscode","cli","desktop","exec") or meta.get("thread_source") not in (None,"user"):continue
                    except (OSError,ValueError,AttributeError):continue
                key=(str(p),fmt,h)
                if key in seen:continue
                seen.add(key);out.append((p,fmt,h))
                if retained_unsettled and unsettled_out is not None:
                    unsettled_out.add(key_str)
    return out

def file_fingerprint(p):
    """Private source revision, including nested Harbor conversion inputs.

    Root directory mtime does not track edits to existing trial artifacts.
    Keep the second item as the input-byte bound used by both scanners.
    """
    p=Path(p)
    st=os.lstat(p)
    if stat.S_ISLNK(st.st_mode):
        raise OSError(errno.ELOOP,"symlink not allowed",os.fspath(p))
    if stat.S_ISREG(st.st_mode):
        return [st.st_mtime_ns,st.st_size,st.st_ctime_ns,st.st_ino]
    if not stat.S_ISDIR(st.st_mode):
        raise OSError(errno.EINVAL,"not a regular file or directory",os.fspath(p))
    names={"trajectory.json","trajectory.atif.jsonl","trajectory.atif-e.jsonl","trajectory.atif.jsonl.gz","trajectory.atif-e.jsonl.gz","result.json","reward.txt"}
    rows=[];size=0;latest_mtime=st.st_mtime_ns
    for root,dirs,files in os.walk(p,followlinks=False):
        dirs.sort()
        for d in list(dirs):
            if stat.S_ISLNK(os.lstat(os.path.join(root,d)).st_mode):
                dirs.remove(d)
        for fname in sorted(files):
            if fname not in names:continue
            item=Path(root)/fname
            f=os.lstat(item)
            if stat.S_ISLNK(f.st_mode):
                raise OSError(errno.ELOOP,"symlink not allowed",os.fspath(item))
            if not stat.S_ISREG(f.st_mode):
                raise OSError(errno.EINVAL,"not a regular file",os.fspath(item))
            size+=f.st_size
            if f.st_mtime_ns>latest_mtime:latest_mtime=f.st_mtime_ns
            rows.append([item.relative_to(p).as_posix(),f.st_mtime_ns,f.st_size,f.st_ctime_ns,f.st_ino])
    rows.sort(key=lambda r:r[0])
    return [latest_mtime,size,hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()]


def lexical_cache_identity():
    """Digest of everything that determines a cached lexical record except the source.

    Without it, records counted under older rules or converters stay cached
    until their source changes, and one snapshot mixes several rule versions.
    """
    root=Path(__file__).parent
    parts=[*converter_identity(),*(hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ("core.py","adapters.py"))]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def read_cache(path):
    """Read a disposable private cache; a truncated or invalid file means a rescan."""
    if not path.exists():return {}
    try:data=read_regular_json(path)
    except ValueError:return {}
    return data if isinstance(data,dict) else {}


def refresh(config_path,limit,*,now_ns=None,_locked=False):
    cfg=read_regular_json(Path(config_path).expanduser(),follow_symlinks=True)
    state=ensure_private_dir(Path(cfg["state_dir"]).expanduser())
    scan_now=time.time_ns() if now_ns is None else now_ns
    lock_ctx=contextlib.nullcontext() if _locked else open_lock_file(state/"refresh.lock")
    with lock_ctx as lock:
        if lock is not None:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache_path=state/"cache.json"; old=read_cache(cache_path);identity=lexical_cache_identity()
        if old.get("version")!=3 or old.get("identity")!=identity:old={"entries":{}}
        cache=old["entries"]
        valid_cache={k:v for k,v in cache.items() if isinstance(v,dict) and v.get("status")!="failed"}
        unsettled_retained=set()
        sources=expand_sources(cfg,now_ns=scan_now,settled_fallback=valid_cache,unsettled_out=unsettled_retained)
        start_keys={str(p)+"\0"+fmt+"\0"+h for p,fmt,h in sources}
        work=[];active={}; max_bytes=int(cfg.get("max_file_bytes",DEFAULT_MAX_FILE_BYTES))
        for p,fmt,h in sources:
            key=str(p)+"\0"+fmt+"\0"+h
            if key in unsettled_retained:
                active[key]=valid_cache[key]
                continue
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
                recs=[r for obj in trajectories(p,fmt,max_bytes=max_bytes) if (r:=summarize_trajectory(obj,h))]
                if file_fingerprint(p)!=fp:raise ValueError("source changed during scan")
                active[key]={"fingerprint":fp,"status":"processed","records":recs}
            except Exception:
                # A converter error may contain raw prompts or paths. Only store its count.
                active[key]={"fingerprint":fp,"status":"failed","records":[]}
            bytes_used+=fp[1];jobs+=1
        end_sources=expand_sources(cfg,now_ns=scan_now,include_unsettled=start_keys-unsettled_retained,settled_fallback=valid_cache)
        end_keys=set()
        for p,fmt,h in end_sources:
            key=str(p)+"\0"+fmt+"\0"+h;end_keys.add(key)
            if key not in active or key in unsettled_retained:continue
            try:unchanged=file_fingerprint(p)==active[key]["fingerprint"]
            except OSError:unchanged=False
            if not unchanged:active.pop(key)
        active={k:v for k,v in active.items() if k in end_keys}
        discovered=len(end_keys)
        status={k:sum(e["status"]==k for e in active.values()) for k in ("processed","failed","skipped")}
        status.update(discovered=discovered,pending=discovered-len(active))
        records=[r for e in active.values() for r in e["records"]]
        flow_k=cfg.get("semantic",{}).get("flow_min_count",5)
        snapshot=aggregate(records,status,min_count=flow_k,min_sessions=flow_k)
        atomic(cache_path,{"version":3,"identity":identity,"entries":active})
        previous=state/"public-snapshot.json"
        if not status["pending"] and not status["failed"] and snapshot["inputs"]>0 and (
            not previous.exists() or snapshot["inputs"]>=read_regular_json(previous).get("inputs",0)):
            atomic(previous,snapshot)
        else:atomic(state/"candidate-public-snapshot.json",snapshot)
        return snapshot

def publish(snapshot,repo,user,branch=None):
    validate_snapshot(snapshot)
    if snapshot["inputs"]==0:raise ValueError("refusing empty public snapshot")
    if snapshot["coverage"]["pending"] or snapshot["coverage"]["failed"]:return "incomplete scan; previous snapshot retained"
    validate_github_target(repo,user)
    if branch is not None:
        encode_github_branch(branch)
    token=subprocess.check_output(["gh","auth","token","--user",user],text=True,timeout=GH_TIMEOUT).strip()
    env={**os.environ,"GH_TOKEN":token}
    def api(path,*args,input=None,missing=False):
        r=subprocess.run(["gh","api",path,*args],input=input,text=True,capture_output=True,env=env,timeout=GH_TIMEOUT)
        if r.returncode:
            if missing and "HTTP 404" in r.stderr:return None
            raise RuntimeError("GitHub API request failed; verify selected account and existing public data file")
        return json.loads(r.stdout)
    if api("user").get("login")!=user:raise ValueError("GitHub identity mismatch")
    remote=api(f"repos/{repo}")
    if remote.get("owner",{}).get("login")!=user:raise ValueError("repo ownership mismatch")
    target_branch=branch if branch is not None else remote.get("default_branch")
    encoded_branch=encode_github_branch(target_branch)
    path=f"repos/{repo}/contents/data/public-snapshot.json"
    # A paired branch moves only through publish_semantic, which audits all files
    # together. Updating this file alone would leave its companions stale.
    if api(f"repos/{repo}/contents/data/semantic-snapshot.json?ref={encoded_branch}",missing=True) is not None:
        return "paired snapshots present; publish them together with refresh --publish"
    old=api(f"{path}?ref={encoded_branch}",missing=True)
    if old is not None:
        prev=json.loads(base64.b64decode(old["content"]))
        if snapshots_substantively_equal(prev,snapshot):
            return "aggregate unchanged; public snapshot retained"
        # Never replace an earlier fuller corpus with an empty/accidentally incomplete scan.
        if prev.get("schema")==snapshot["schema"] and snapshot["inputs"]<prev.get("inputs",0):
            return "smaller census requires explicit review; previous snapshot retained"
    body={"message":"Update aggregate ATIF analytics snapshot","content":base64.b64encode((json.dumps(snapshot,indent=2,allow_nan=False)+"\n").encode()).decode(),"branch":target_branch}
    if old is not None:body["sha"]=old["sha"]
    api(path,"--method","PUT","--input","-",input=json.dumps(body))
    return "published aggregate snapshot"

def retained_note(state,name,inputs):
    """Explain a scan that did not replace the last complete snapshot."""
    try:kept=read_regular_json(Path(state)/f"{name}-snapshot.json").get("inputs",0)
    except (OSError,ValueError,AttributeError):return None
    if type(kept) is int and kept>inputs:
        return f"{name} census shrank from {kept} to {inputs} inputs; the earlier snapshot is kept until you review candidate-{name}-snapshot.json"
    return None

def main():
    """Run the CLI; report expected failures as one line instead of a traceback."""
    try:_main()
    except BlockingIOError:sys.exit("another atif-analytics run holds the state lock; try again later")
    except KeyError as exc:sys.exit(f"missing required setting: {exc}")
    except OSError as exc:sys.exit(f"cannot read or write a required file: {exc.strerror or type(exc).__name__}: {exc.filename}")
    except subprocess.SubprocessError:sys.exit("a gh or local worker command failed or timed out; nothing was published")
    except (ValueError,RuntimeError) as exc:
        # Decoder errors keep the whole document in exc.doc; print the position only.
        sys.exit(f"invalid JSON at line {exc.lineno}" if isinstance(exc,json.JSONDecodeError) else "invalid UTF-8 input" if isinstance(exc,UnicodeError) else str(exc))

def _main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--version",action="version",version=__version__);sub=p.add_subparsers(dest="command",required=True)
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
    c.add_argument("snapshot",type=Path);c.add_argument("--repo",required=True);c.add_argument("--user",required=True);c.add_argument("--branch",default=None)
    ns=p.parse_args()
    if ns.command=="analyze":
        files=sorted(set(q for x in ns.paths for q in (x.glob("*.json") if (not x.is_symlink() and x.is_dir()) else [x])))
        records=[];failed=0
        for f in files:
            try:records.extend(summarize_trajectory(t,ns.harness) for t in trajectories(f,"atif"))
            except Exception:failed+=1
        print(json.dumps(aggregate(records,{"discovered":len(files),"processed":len(files)-failed,"failed":failed}),indent=2))
        if failed==len(files):p.exit(1,"no input could be analyzed; check that the paths are ATIF v1 JSON\n")
        if failed:print(f"{failed} of {len(files)} inputs could not be analyzed",file=sys.stderr)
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
        regular_config=read_regular_json(Path(ns.config).expanduser(),follow_symlinks=True)
        state=ensure_private_dir(Path(regular_config["state_dir"]).expanduser())
        with open_lock_file(state/"refresh.lock") as refresh_lock:
            fcntl.flock(refresh_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scan_now=time.time_ns()
            s=refresh(ns.config,max(1,ns.limit),now_ns=scan_now,_locked=True)
            print(json.dumps({"inputs":s["inputs"],"sessions":s["sessions"],"coverage":s["coverage"]}))
            if note:=retained_note(state,"public",s["inputs"]):print(note,file=sys.stderr)
            sem_cfg=regular_config.get("semantic",{})
            sem_enabled=bool(sem_cfg.get("enabled"))
            paired_gate=sem_enabled and bool(sem_cfg.get("publish_paired",False))
            if ns.publish and not paired_gate:
                pub=regular_config["publish"]
                if pub.get("branch") is not None:
                    print(publish(s,pub["repo"],pub["user"],branch=pub["branch"]))
                else:
                    print(publish(s,pub["repo"],pub["user"]))
            if sem_enabled:
                if paired_gate and ns.publish:
                    if s["inputs"]==0 or s["coverage"]["pending"] or s["coverage"]["failed"]:
                        run_semantic(ns.config,ns.limit,False,now_ns=scan_now)
                        print("incomplete scan; previous snapshot retained")
                    else:
                        sem_status,sem=run_semantic(
                            ns.config,ns.limit,True,
                            now_ns=scan_now,
                            expected_corpus=(s["inputs"],s["sessions"]),
                            public_snapshot=s,
                        )
                        if not (
                            sem_status in ("published paired semantic and flow aggregates","aggregate unchanged; public snapshot retained")
                            and isinstance(sem,dict) and s["inputs"]==sem.get("inputs") and s["sessions"]==sem.get("sessions")
                        ):
                            print("paired semantic snapshot not ready; public snapshot retained")
                else:
                    run_semantic(ns.config,ns.limit,ns.publish,now_ns=scan_now)
    elif ns.command=="semantic-refresh":run_semantic(ns.config,ns.limit,ns.publish)
    elif ns.command=="review-bundle":
        from .review_bridge import export_review
        out,n,d=export_review(ns.config,ns.out,max(1,ns.representative),max(0,ns.diagnostic))
        print(json.dumps({"bundle":str(out),"representative":n,"diagnostic":d}))
    else:
        if ns.branch is not None:
            print(publish(read_regular_json(ns.snapshot),ns.repo,ns.user,branch=ns.branch))
        else:
            print(publish(read_regular_json(ns.snapshot),ns.repo,ns.user))

def run_semantic(config,limit,do_publish,*,now_ns=None,expected_corpus=None,public_snapshot=None):
    from .semantic_runner import complete,refresh_semantic,publish_semantic,read_ready_flow
    cfg=read_regular_json(Path(config).expanduser(),follow_symlinks=True)
    state=ensure_private_dir(Path(cfg["state_dir"]).expanduser())
    scan_now=time.time_ns() if now_ns is None else now_ns
    with open_lock_file(state/"semantic.lock") as sem_lock:
        fcntl.flock(sem_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=refresh_semantic(config,max(1,limit),now_ns=scan_now,_locked=True)
        print(json.dumps({"semantic_inputs":s["inputs"],"semantic_sessions":s["sessions"],"coverage":s["coverage"]}))
        if note:=retained_note(state,"semantic",s["inputs"]):print(note,file=sys.stderr)
        flow=read_ready_flow(state,s)
        project=None
        project_enabled=cfg.get("projects",{}).get("publish",False)
        if project_enabled and flow is not None:
            from .project import refresh_projects
            try:
                project=refresh_projects(cfg,s,now_ns=scan_now,_semantic_locked=True)
            except (ValueError,OSError):
                msg="project attribution incomplete; previous public snapshot retained"
                print(msg)
                return msg,s
            print(json.dumps({"project_inputs":sum(p["inputs"] for p in project["projects"]),"project_groups":len(project["projects"])}))
        if do_publish:
            if not cfg.get("semantic",{}).get("publish_paired",False):
                msg="paired publication disabled; enable after reviewing the complete local snapshot"
                print(msg)
                return msg,s
            if not complete(s):
                msg="incomplete semantic scan; public snapshot retained"
                print(msg)
                return msg,s
            if expected_corpus is not None and (s["inputs"],s["sessions"])!=expected_corpus:
                msg="lexical and semantic corpus differ; previous public snapshots retained"
                print(msg)
                return msg,s
            if flow is None:
                msg="matching flow snapshot unavailable; public snapshot retained"
                print(msg)
                return msg,s
            if project_enabled and project is None:
                msg="matching project aggregate unavailable; previous public snapshot retained"
                print(msg)
                return msg,s
            pub=cfg["publish"]
            msg=publish_semantic(s,pub["repo"],pub["user"],flow,project,public=public_snapshot,branch=pub.get("branch"))
            print(msg)
            return msg,s
    return None,s
