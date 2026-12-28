"""Local attribution of ATIF inputs to explicitly approved public projects.

Exact public project name references take precedence over known workspace
roots. Ambiguity abstains. A reference does not prove work on the project.
Private per-turn labels are cached locally; only thresholded counts leave.
"""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
from collections import Counter, defaultdict

from .flow import INTERVENTION_INTENTS, ACTIONS, MOVES, semantic_digest, snapshot_digest
from .safe_io import (
    DEFAULT_MAX_FILE_BYTES,
    ensure_private_dir,
    open_lock_file,
    read_regular_bytes_with_stat,
    read_regular_json,
    read_regular_lines_prefix,
    split_lines,
)

LEGACY_SCHEMA = "atif-analytics/projects-v1"
SCHEMA = "atif-analytics/projects-v2"
PARTITION_POLICY = "distinct-sessions-v1"
PROJECT_CACHE = "project-labels-v1"
ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
ROW_FIELDS = {"id","inputs","sessions","direct_inputs","workspace_inputs","interventions","observable","verification_like"}
SNAP_FIELDS = {"schema","classifier","generated_at","inputs","sessions","coverage","privacy","semantic_digest","snapshot_digest","projects","unattributed_inputs"}


def compile_projects(config):
    """Public IDs and literal aliases are opt-in. Workspace roots stay local."""
    if not isinstance(config, dict) or not config:
        raise ValueError("configure approved public projects")
    rules={}
    for slug, p in config.items():
        if not isinstance(slug,str) or not ID.fullmatch(slug) or not isinstance(p,dict) or set(p)-{"aliases","roots"}:
            raise ValueError("invalid project configuration")
        aliases=p.get("aliases",[])
        roots=p.get("roots",[])
        if not isinstance(aliases,list) or not isinstance(roots,list) or not all(isinstance(x,str) and 3<=len(x)<=120 and x.strip()==x for x in aliases):
            raise ValueError("invalid project aliases")
        if not all(isinstance(x,str) and os.path.isabs(os.path.expanduser(x)) for x in roots):
            raise ValueError("project roots must be absolute")
        pattern=re.compile(r"(?<![\w-])(?:"+"|".join(re.escape(x) for x in aliases)+r")(?![\w-])",re.I) if aliases else None
        rules[slug]={"pattern":pattern,"roots":tuple(os.path.normpath(os.path.expanduser(x)) for x in roots)}
    return rules


def explicit_project(text,rules):
    matches=[k for k,r in rules.items() if r["pattern"] and r["pattern"].search(text)]
    return matches[0] if len(matches)==1 else "mixed" if matches else None


def workspace_project(value,rules):
    if not isinstance(value,str) or not os.path.isabs(value):
        return None
    value=os.path.normpath(value)
    entries=[(len(root),slug) for slug,r in rules.items() for root in r["roots"] if value==root or value.startswith(root+os.sep)]
    if not entries:return None
    longest=max(n for n,_ in entries)
    labels={slug for n,slug in entries if n==longest}
    return next(iter(labels)) if len(labels)==1 else None


def classify_project(text,workspace,rules):
    direct=explicit_project(text,rules)
    if direct=="mixed":return None,None
    if direct:return direct,"direct"
    return (workspace,"workspace") if workspace in rules else (None,None)


def _safe_split(a,b,k):
    return (a,b) if all(x==0 or x>=k for x in (a,b)) else (None,None)


def aggregate_projects(records,semantic,k=5,allowed_ids=None):
    if type(k)is not int or k<5:raise ValueError("minimum five distinct sessions required")
    counts=defaultdict(Counter);sessions=defaultdict(set);bins=defaultdict(lambda:defaultdict(set));seen=set();inputs=0
    sid_slugs=defaultdict(set);sid_item_parts=[];total_i=total_o=total_v=0
    for r in records:
        sid=r["id"]
        if not isinstance(sid,str) or sid in seen:raise ValueError("duplicate record")
        seen.add(sid)
        for slug,method,intent,action in r["items"]:
            inputs+=1
            if intent not in MOVES or action not in ACTIONS:
                raise ValueError("invalid project label")
            partition="nonintervention" if intent not in INTERVENTION_INTENTS else ("unobserved" if action=="not_observable" else "verified" if action=="verification_like" else "other_observed")
            if intent in INTERVENTION_INTENTS:
                total_i+=1
                if action!="not_observable":total_o+=1
                if action=="verification_like":total_v+=1
            if slug is None:
                if method is not None:raise ValueError("invalid unassigned item")
                sid_slugs[sid].add(None)
                sid_item_parts.append((sid,None,partition))
                continue
            if not ID.fullmatch(slug) or method not in ("direct","workspace"):
                raise ValueError("invalid project label")
            sid_slugs[sid].add(slug)
            sid_item_parts.append((sid,slug,partition))
            c=counts[slug];c["inputs"]+=1;c[method]+=1;sessions[slug].add(sid)
            bins[slug][method].add(sid)
            bins[slug][partition].add(sid)
            if intent in INTERVENTION_INTENTS:
                c["interventions"]+=1
                if action!="not_observable":c["observable"]+=1
                if action=="verification_like":c["verification_like"]+=1
    if inputs!=semantic["inputs"] or len(seen)!=semantic["sessions"]:raise ValueError("project and semantic populations differ")
    if "intents" in semantic and "followthrough" in semantic:
        sem_i=sum(semantic["intents"][m] for m in INTERVENTION_INTENTS)
        sem_o=sum(semantic["followthrough"][m] for m in ("tool_activity","response_only","no_response"))
        sem_v=semantic["followthrough"]["verification_activity"]
        if (total_i,total_o,total_v)!=(sem_i,sem_o,sem_v):
            raise ValueError("project and semantic populations differ")
    public=[]
    for slug,c in counts.items():
        n=c["inputs"];ns=len(sessions[slug])
        if ns<k or (allowed_ids is not None and slug not in allowed_ids):continue
        direct,workspace=_safe_split(c["direct"],c["workspace"],k)
        if any(0<len(bins[slug][b])<k for b in ("direct","workspace")):direct=workspace=None
        i,o,v=c["interventions"],c["observable"],c["verification_like"]
        # Release all nested counts together only if each distinguishable bin
        # has at least k inputs, or is zero. No complementary rare counts.
        if any(0<x<k for x in (n-i,i-o,o-v,v)) or any(0<len(bins[slug][b])<k for b in ("nonintervention","unobserved","other_observed","verified")):i=o=v=None
        public.append({"id":slug,"inputs":n,"sessions":ns,"direct_inputs":direct,"workspace_inputs":workspace,"interventions":i,"observable":o,"verification_like":v})
    # Complementary suppression on the unattributed pool: prevent small
    # unattributed_inputs or <k distinct unattributed sessions when projects
    # are disclosed.
    while public:
        disclosed_ids={r["id"] for r in public}
        unattr_inputs=inputs-sum(r["inputs"] for r in public)
        unattr_sessions=sum(1 for slugs in sid_slugs.values() if any(sl not in disclosed_ids for sl in slugs))
        if unattr_inputs==0 or (unattr_inputs>=k and unattr_sessions>=k):
            break
        victim=min(public,key=lambda r:(r["inputs"],r["sessions"],r["id"]))
        public.remove(victim)
    # Cross-snapshot residual suppression on disclosed (interventions,
    # observable, verification_like): subtracting disclosed project rows from
    # semantic totals must never isolate 1..k-1 residual counts or sessions.
    while True:
        disclosed_iov=[r for r in public if r["interventions"] is not None]
        if not disclosed_iov:break
        disclosed_iov_ids={r["id"] for r in disclosed_iov}
        res_in=inputs-sum(r["inputs"] for r in disclosed_iov)
        res_i=total_i-sum(r["interventions"] for r in disclosed_iov)
        res_o=total_o-sum(r["observable"] for r in disclosed_iov)
        res_v=total_v-sum(r["verification_like"] for r in disclosed_iov)
        res_counts=(res_i,res_o,res_v,res_i-res_o,res_o-res_v,res_in-res_i)
        res_parts=defaultdict(set)
        for sid,slug,part in sid_item_parts:
            if slug not in disclosed_iov_ids:
                res_parts[part].add(sid)
        res_i_sess=res_parts["unobserved"]|res_parts["other_observed"]|res_parts["verified"]
        res_o_sess=res_parts["other_observed"]|res_parts["verified"]
        res_v_sess=res_parts["verified"]
        res_sess=(len(res_i_sess),len(res_o_sess),len(res_v_sess),len(res_parts["unobserved"]),len(res_parts["other_observed"]),len(res_parts["nonintervention"]))
        if all(x==0 or x>=k for x in res_counts) and all(x==0 or x>=k for x in res_sess):
            break
        victim=min(disclosed_iov,key=lambda r:(r["interventions"],r["inputs"],r["id"]))
        victim["interventions"]=victim["observable"]=victim["verification_like"]=None
    public.sort(key=lambda r:(-r["inputs"],r["id"]))
    result={"schema":SCHEMA,"classifier":semantic["classifier"],"generated_at":semantic["generated_at"],"inputs":inputs,"sessions":len(seen),"coverage":semantic["coverage"],"privacy":{"min_sessions":k,"partition_support":PARTITION_POLICY},"semantic_digest":semantic_digest(semantic),"projects":public,"unattributed_inputs":inputs-sum(r["inputs"] for r in public)}
    result["snapshot_digest"]=snapshot_digest(result)
    return validate_project_snapshot(result,semantic)


def validate_project_snapshot(s,semantic=None,*,allow_legacy=False):
    def req(ok):
        if not ok:raise ValueError("invalid public project aggregate")
    def count(x):return type(x)is int and x>=0
    req(isinstance(s,dict) and set(s)==SNAP_FIELDS and (s["schema"]==SCHEMA or (allow_legacy and s["schema"]==LEGACY_SCHEMA)))
    req(isinstance(s["classifier"],str) and re.fullmatch(r"[a-z0-9._-]{1,100}",s["classifier"]))
    req(isinstance(s["generated_at"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",s["generated_at"]))
    req(count(s["inputs"]) and count(s["sessions"]) and s["sessions"]<=s["inputs"] and count(s["unattributed_inputs"]))
    req(isinstance(s["coverage"],dict) and set(s["coverage"])=={"discovered","processed","failed","skipped","pending"} and all(count(v) for v in s["coverage"].values()) and s["coverage"]["discovered"]==sum(s["coverage"][x] for x in ("processed","failed","skipped","pending")) and not s["coverage"]["failed"] and not s["coverage"]["pending"])
    req(isinstance(s["privacy"],dict))
    if s["schema"]==SCHEMA:
        req(set(s["privacy"])=={"min_sessions","partition_support"} and s["privacy"]["partition_support"]==PARTITION_POLICY)
    else:req(set(s["privacy"])=={"min_sessions"})
    k=s["privacy"]["min_sessions"];req(type(k)is int and k>=5)
    req(isinstance(s["projects"],list));seen=set()
    for r in s["projects"]:
        req(isinstance(r,dict) and set(r)==ROW_FIELDS and isinstance(r["id"],str) and ID.fullmatch(r["id"]) and r["id"] not in seen)
        seen.add(r["id"]);n,ns=r["inputs"],r["sessions"]
        req(count(n) and count(ns) and k<=ns<=min(s["sessions"],n))
        d,w=r["direct_inputs"],r["workspace_inputs"]
        req((d is None and w is None) or (count(d) and count(w) and d+w==n and all(x==0 or x>=k for x in (d,w))))
        i,o,v=r["interventions"],r["observable"],r["verification_like"]
        req((i is None and o is None and v is None) or (all(count(x) for x in (i,o,v)) and 0<=v<=o<=i<=n and all(x==0 or x>=k for x in (n-i,i-o,o-v,v))))
    req(sum(r["inputs"] for r in s["projects"])+s["unattributed_inputs"]==s["inputs"])
    req(s["unattributed_inputs"]==0 or s["unattributed_inputs"]>=k or (not s["projects"] and s["unattributed_inputs"]==s["inputs"]))
    req(isinstance(s["semantic_digest"],str) and re.fullmatch(r"[0-9a-f]{64}",s["semantic_digest"]))
    if semantic is not None:
        req(all(s[key]==semantic[key] for key in ("classifier","generated_at","inputs","sessions","coverage")) and s["semantic_digest"]==semantic_digest(semantic))
        if "intents" in semantic and "followthrough" in semantic:
            disclosed=[r for r in s["projects"] if r["interventions"] is not None]
            if disclosed:
                sem_i=sum(semantic["intents"][m] for m in INTERVENTION_INTENTS)
                sem_o=sum(semantic["followthrough"][m] for m in ("tool_activity","response_only","no_response"))
                sem_v=semantic["followthrough"]["verification_activity"]
                res_in=s["inputs"]-sum(r["inputs"] for r in disclosed)
                res_i=sem_i-sum(r["interventions"] for r in disclosed)
                res_o=sem_o-sum(r["observable"] for r in disclosed)
                res_v=sem_v-sum(r["verification_like"] for r in disclosed)
                req(0<=res_v<=res_o<=res_i<=res_in)
                req(all(x==0 or x>=k for x in (res_i,res_o,res_v,res_i-res_o,res_o-res_v,res_in-res_i)))
    req(s["snapshot_digest"]==snapshot_digest(s))
    return s


def _key(obj,harness):
    sid=obj.get("trajectory_id") or obj.get("session_id")
    if not sid:return None
    return hashlib.sha256((("Claude" if harness=="Claude History" else harness)+"\0"+str(sid)).encode()).hexdigest()


def _fp(path):
    from .cli import file_fingerprint
    return file_fingerprint(path)


def _source_workspace_contexts(key,e,rules,max_bytes=DEFAULT_MAX_FILE_BYTES):
    """Read only session metadata for a single source entry."""
    path,fmt,h=key.split("\0");rs=e.get("records",[])
    found=defaultdict(set)
    if not rs:return found
    if _fp(path)!=e["fingerprint"]:raise ValueError("project source changed")
    if fmt not in ("claude-history","claude-session","codex-session","pi-session"):return found
    if fmt=="claude-history":
        raw,st=read_regular_bytes_with_stat(path,max_bytes=max_bytes)
        if [st.st_mtime_ns,st.st_size,st.st_ctime_ns,st.st_ino]!=e["fingerprint"]:raise ValueError("project source changed")
        for line in split_lines(raw.decode("utf-8")):
            try:r=json.loads(line);sid=r.get("sessionId");cwd=r.get("project")
            except (ValueError,AttributeError):continue
            if isinstance(sid,str) and isinstance(cwd,str):
                found[hashlib.sha256(("Claude\0"+sid).encode()).hexdigest()].add(workspace_project(cwd,rules))
    elif len(rs)==1:
        max_lines=1 if fmt in ("codex-session","pi-session") else 150
        lines,st=read_regular_lines_prefix(path,max_lines,max_bytes=max_bytes)
        if [st.st_mtime_ns,st.st_size,st.st_ctime_ns,st.st_ino]!=e["fingerprint"]:raise ValueError("project source changed")
        if fmt in ("codex-session","pi-session"):
            try:r=json.loads(lines[0]) if lines else {};meta=r.get("payload",r);cwd=meta.get("cwd")
            except (ValueError,AttributeError):cwd=None
            if isinstance(cwd,str):found[rs[0]["id"]].add(workspace_project(cwd,rules))
        else:
            # Claude session metadata is in early records. Prefer its
            # original workspace; do not infer root from tool commands.
            for line in lines:
                try:r=json.loads(line);cwd=r.get("cwd")
                except (ValueError,AttributeError):continue
                if isinstance(cwd,str):
                    found[rs[0]["id"]].add(workspace_project(cwd,rules));break
    if _fp(path)!=e["fingerprint"]:raise ValueError("project source changed")
    return found


def _workspace_contexts(entries,rules,max_bytes=DEFAULT_MAX_FILE_BYTES):
    """Read only session metadata; preserve ambiguity across source captures."""
    found=defaultdict(set)
    for key,e in entries.items():
        for sid,values in _source_workspace_contexts(key,e,rules,max_bytes=max_bytes).items():
            found[sid].update(values)
    return {sid:next(iter(values)) for sid,values in found.items() if len(values)==1}


def refresh_projects(config,semantic,*,now_ns=None,_semantic_locked=False):
    """Create an input-aligned, aggregate-only project companion snapshot.

    Reuse the complete semantic cache's precise deduplication and turn labels.
    Only replay changed sources to recover explicit name references and actions.
    """
    from .adapters import trajectories
    from .semantic import dedup_semantic, interaction_windows, human_text, aggregate_semantic
    from .cli import atomic, settle_window_ns
    options=config["projects"];rules=compile_projects(options["public"])
    k=options.get("min_sessions",5)
    max_bytes=int(config.get("max_file_bytes",DEFAULT_MAX_FILE_BYTES))
    settle_ns=settle_window_ns(config)
    scan_now=time.time_ns() if now_ns is None else now_ns
    allowed=options.get("publish_ids")
    if not isinstance(allowed,list) or not allowed or not all(x in rules for x in allowed):
        raise ValueError("explicit public project IDs required")
    state=ensure_private_dir(Path(config["state_dir"]).expanduser())
    sem_ctx=contextlib.nullcontext() if _semantic_locked else open_lock_file(state/"semantic.lock")
    with sem_ctx as sem_lock:
        if sem_lock is not None:
            fcntl.flock(sem_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        with open_lock_file(state/"project.lock") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            entries=read_regular_json(state/"semantic-cache.json")["entries"]
            rows=dedup_semantic([r for e in entries.values() for r in e.get("records",[])])
            if semantic.get("schema")=="atif-analytics/semantic-v3":
                priv=semantic.get("privacy",{})
                check=aggregate_semantic(rows,semantic["coverage"],min_count=priv.get("min_count",5),min_sessions=priv.get("min_sessions",5))
            else:
                check=aggregate_semantic(rows,semantic["coverage"])
            if semantic_digest(check)!=semantic_digest(semantic):raise ValueError("project cache and semantic snapshot differ")
            selected={r["id"]:r for r in rows}
            identity=hashlib.sha256(json.dumps([PROJECT_CACHE,options["public"]],sort_keys=True).encode()).hexdigest()
            path=state/"project-cache.json";old=read_regular_json(path) if path.exists() else {}
            prior=old.get("records",{}) if old.get("identity")==identity else {}
            prior_contexts=old.get("contexts",{}) if old.get("identity")==identity else {}
            def _is_unsettled(source):
                if settle_ns<=0:return False
                return (scan_now-_fp(source)[0])<settle_ns
            found=defaultdict(set);new_contexts={};retained_unsettled=set()
            for key,e in sorted(entries.items()):
                if not e.get("records"):continue
                source=key.split("\0",1)[0]
                cached_ctx=prior_contexts.get(key)
                can_use_cached=(
                    isinstance(cached_ctx,dict)
                    and cached_ctx.get("fingerprint")==e["fingerprint"]
                    and isinstance(cached_ctx.get("values"),dict)
                    and all(isinstance(sid,str) and isinstance(vals,list) and all(v is None or v in rules for v in vals)
                            for sid,vals in cached_ctx["values"].items())
                )
                if can_use_cached and _is_unsettled(source):
                    retained_unsettled.add(key)
                    new_contexts[key]=cached_ctx
                    for sid,vals in cached_ctx["values"].items():
                        found[sid].update(vals)
                else:
                    src_found=_source_workspace_contexts(key,e,rules,max_bytes=max_bytes)
                    serialized={sid:sorted(vals,key=lambda x:(x is None,x or "")) for sid,vals in sorted(src_found.items())}
                    new_contexts[key]={"fingerprint":e["fingerprint"],"values":serialized}
                    for sid,vals in src_found.items():
                        found[sid].update(vals)
            contexts={sid:next(iter(values)) for sid,values in found.items() if len(values)==1}
            active={};output=[]
            for key,e in sorted(entries.items()):
                source,fmt,h=key.split("\0")
                chosen={r["id"]:r for r in e.get("records",[]) if r["id"] not in active and selected.get(r["id"])==r}
                if not chosen:continue
                signatures={sid:hashlib.sha256(json.dumps([key,e["fingerprint"],r],sort_keys=True,separators=(",",":")).encode()).hexdigest() for sid,r in chosen.items()}
                fresh={sid:r for sid,r in chosen.items() if prior.get(sid,{}).get("signature")!=signatures[sid]}
                results={}
                if key not in retained_unsettled or fresh:
                    fp=_fp(source)
                    if fp!=e["fingerprint"]:raise ValueError("project source changed")
                    if fp[1]>max_bytes:raise ValueError("project source exceeds max_file_bytes")
                    if fresh:
                        for obj in trajectories(Path(source),fmt,max_bytes=max_bytes):
                            sid=_key(obj,h)
                            if sid not in fresh:continue
                            r=fresh[sid]
                            step_indices=[];matches=[]
                            for i,step in enumerate(obj["steps"]):
                                if isinstance(step,dict) and (text:=human_text(step)):
                                    step_indices.append(i);matches.append(explicit_project(text,rules))
                            if len(step_indices)!=r["inputs"] or len(r["turn_index"])!=r["inputs"]:raise ValueError("project turn alignment failed")
                            windows=list(interaction_windows(obj,r["capture"],step_indices))
                            actions=[w.action for w in windows]
                            results[sid]={"signature":signatures[sid],"matches":matches,"actions":actions}
                    if _fp(source)!=e["fingerprint"]:raise ValueError("project source changed during replay")
                for sid,r in chosen.items():
                    c=results.get(sid,prior.get(sid))
                    if not c or c.get("signature")!=signatures[sid] or len(c["matches"])!=r["inputs"] or len(c["actions"])!=r["inputs"]:raise ValueError("project replay missing record")
                    active[sid]=c
                    items=[]
                    for direct,move,action in zip(c["matches"],r["turn_index"],c["actions"]):
                        if direct=="mixed":slug=method=None
                        elif direct in rules:slug,method=direct,"direct"
                        elif contexts.get(sid) in rules:slug,method=contexts[sid],"workspace"
                        else:slug=method=None
                        items.append((slug,method,move["intent"],action))
                    output.append({"id":sid,"items":items})
            if set(active)!=set(selected):raise ValueError("project replay incomplete")
            # Verify every settled source with selected records remained stable, including
            # history metadata from sessions superseded by fuller trajectories.
            for key,e in entries.items():
                if e.get("records") and key not in retained_unsettled and _fp(key.split("\0")[0])!=e["fingerprint"]:raise ValueError("project source changed")
            snapshot=aggregate_projects(output,semantic,k,set(allowed))
            atomic(path,{"identity":identity,"records":active,"contexts":new_contexts})
            atomic(state/"project-snapshot.json",snapshot)
            return snapshot


def public_project_update_safe(previous,current):
    """Conservatively batch repeated named-project count releases.

    A published Git history is observable, so per-snapshot cell suppression
    alone is insufficient. For each changed existing row require a change
    of at least k distinct associated sessions, plus at least k in each
    changed disclosed integer count and each changed complementary bin.
    Removed rows, newly emitted rows, and newly disclosed cells all require
    explicit review so a suppressed project at k-1 sessions cannot emerge
    on a single new session. This reduces temporal differencing risk; it is
    not a formal differential-privacy guarantee.
    """
    if current["privacy"]["min_sessions"]<previous["privacy"]["min_sessions"]:return False
    k=max(previous["privacy"]["min_sessions"],current["privacy"]["min_sessions"])
    for field in ("unattributed_inputs","inputs","sessions"):
        a,b=previous.get(field),current.get(field)
        if (a is None)!=(b is None):return False
        if a is not None:
            if type(a) is not int or type(b) is not int:return False
            if 0<abs(b-a)<k:return False
    before={r["id"]:r for r in previous["projects"]}
    after={r["id"]:r for r in current["projects"]}
    if set(before)!=set(after):return False
    for slug,old in before.items():
        new=after[slug]
        if old==new:continue
        # A policy upgrade may withhold formerly disclosed cells without
        # releasing any new numbers or changing row counts. That is pure
        # redaction, not a fresh count.
        if all(new[field]==old[field] or (field not in {"id","inputs","sessions"} and new[field] is None)
               for field in ROW_FIELDS):continue
        if abs(new["sessions"]-old["sessions"])<k:return False
        for field in ROW_FIELDS-{"id"}:
            a,b=old[field],new[field]
            if a is None and type(b)is int:return False # new disclosures require review
            if type(a)is int and b is None:return False # int->None on changed row leaks 1..k-1 arrival
            if type(a)is int and type(b)is int and a!=b and abs(a-b)<k:return False
        for hi,lo in (("inputs","interventions"),("interventions","observable"),("observable","verification_like")):
            if all(type(r[f])is int for r in (old,new) for f in (hi,lo)):
                delta=abs((new[hi]-new[lo])-(old[hi]-old[lo]))
                if 0<delta<k:return False
    return True
