"""Deterministic conversation paths and privacy-safe, versioned aggregates.

A path describes recorded events, never a causal outcome or passing check.
No raw messages, session identifiers, tool arguments, or paths leave this module.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
from .core import harness_capture_kind, validate_snapshot

SCHEMA = "atif-analytics/flow-v1"
MIN_COUNT = 5
MAX_INPUTS = 4
INTERVENTION_INTENTS = ("hypothesis","experimental_design","correction","architecture","implementation")
MOVES = (*INTERVENTION_INTENTS,"question","approval","other","unknown")
CAPTURES = ("full","history_only","message_only")
ACTIONS = ("not_observable","verification_like","tool_activity","response_only","no_response")
TERMINALS = ("end_of_capture","continues_beyond_prefix")
NEXT_MOVES = (*MOVES,"none")
SUPPRESSED = "suppressed"
QUALITY = ("classified","explicit_other","abstained")
COVERAGE = ("discovered","processed","failed","skipped","pending")


def record_paths(capture, moves, actions):
    """Private closed-label paths from a single normalized session.

    actions contains one action per accepted human input. The ordered
    sequence is literal: no matching of independently aggregated edges.
    """
    if capture not in CAPTURES or len(moves)!=len(actions) or not moves:
        raise ValueError("invalid per-session flow")
    if any(m not in MOVES for m in moves):
        raise ValueError("invalid human move")
    if any(a not in ACTIONS or (a=="not_observable")!=(capture!="full") for a in actions):
        raise ValueError("invalid capture/action")
    counts=Counter((m,capture,a,moves[i+1] if i+1<len(moves) else "none")
                   for i,(m,a) in enumerate(zip(moves,actions)) if m in INTERVENTION_INTENTS)
    terminal="continues_beyond_prefix" if len(moves)>MAX_INPUTS else "end_of_capture"
    quality=Counter("abstained" if m=="unknown" else "explicit_other" if m=="other" else "classified" for m in moves)
    return {
        "intervention":[list(path)+[count] for path,count in sorted(counts.items())],
        "trajectory":[capture,*moves[:MAX_INPUTS],terminal],
        "intent_resolution":{k:quality[k] for k in QUALITY},
    }


def _coarsen_interventions(counts,k,*,stratum_sessions=None,path_sessions=None,force_pool=None):
    """Whole-stratum suppression prevents rare next-label subtraction.

    If any next-move bin is small (fewer than k turns or fewer than k distinct
    sessions), release only that stratum's total, so subtracting its released
    paths from its known total cannot identify a rare next bin. Tiny strata
    (<k turns or <k distinct sessions) and strata in force_pool (suppressed in
    paired semantic-v3) are pooled without their labels.
    Complementary suppression is enforced independently for observable
    (capture=="full") and unobservable (capture!="full") pools so subtracting
    known paths from intervention.observable or total-observable cannot isolate
    a rare residual. Only a whole-population side total or whole-population
    pool may remain <k.
    """
    forced=force_pool or set()
    strata={}
    for (intent,capture,action,nxt),n in sorted(counts.items()):
        strata.setdefault((intent,capture,action),{})[nxt]=n
    released={}
    obs_pooled=0
    unobs_pooled=0
    obs_pooled_sessions=set()
    unobs_pooled_sessions=set()
    for key,ns in strata.items():
        total=sum(ns.values())
        s_count=len(stratum_sessions.get(key,())) if stratum_sessions is not None else total
        if key in forced or total<k or s_count<k:
            if key[1]=="full":
                obs_pooled+=total
                if stratum_sessions is not None:obs_pooled_sessions.update(stratum_sessions.get(key,()))
            else:
                unobs_pooled+=total
                if stratum_sessions is not None:unobs_pooled_sessions.update(stratum_sessions.get(key,()))
        elif any(n<k or (path_sessions is not None and len(path_sessions.get((key,nxt),()))<k) for nxt,n in ns.items()):
            released[key]={SUPPRESSED:total}
        else:
            released[key]=ns
    def _pop_smallest(pred):
        nonlocal obs_pooled,unobs_pooled
        candidates=[q for q in released if pred(q)]
        if not candidates:return False
        key=min(candidates,key=lambda q:(sum(released[q].values()),q))
        n=sum(released.pop(key).values())
        if key[1]=="full":
            obs_pooled+=n
            if stratum_sessions is not None:obs_pooled_sessions.update(stratum_sessions.get(key,()))
        else:
            unobs_pooled+=n
            if stratum_sessions is not None:unobs_pooled_sessions.update(stratum_sessions.get(key,()))
        return True
    def _pool_small(count_val,sess_set):
        if count_val<=0:return False
        if count_val<k:return True
        return stratum_sessions is not None and len(sess_set)<k
    changed=True
    while changed:
        changed=False
        if _pool_small(obs_pooled,obs_pooled_sessions) and _pop_smallest(lambda q:q[1]=="full"):
            changed=True
        if _pool_small(unobs_pooled,unobs_pooled_sessions) and _pop_smallest(lambda q:q[1]!="full"):
            changed=True
        if _pool_small(obs_pooled+unobs_pooled,obs_pooled_sessions|unobs_pooled_sessions) and _pop_smallest(lambda q:True):
            changed=True
    pooled=obs_pooled+unobs_pooled
    paths=[{"intent":key[0],"capture":key[1],"action":key[2],
            "next_move":move,"count":n}
           for key,ns in sorted(released.items()) for move,n in sorted(ns.items())]
    if pooled:paths.append({"intent":SUPPRESSED,"capture":SUPPRESSED,"action":SUPPRESSED,"next_move":SUPPRESSED,"count":pooled})
    return paths


def _coarsen_trajectories(counts,k,*,force_pool_captures=None,force_pool_paths=()):
    forced=set(force_pool_captures or ())
    strata={}
    for (capture,*moves),n in sorted(counts.items()):
        strata.setdefault(capture,{})[tuple(moves)]=n
    released={};pool=0
    for capture,paths in sorted(strata.items()):
        total=sum(paths.values())
        if capture in forced or total<k:
            pool+=total;continue
        large={m:n for m,n in paths.items() if n>=k and (capture,*m) not in force_pool_paths}
        small=total-sum(large.values())
        if 0<small<k and large:
            m=min(large,key=lambda x:(large[x],x));small+=large.pop(m)
        if small:large[(SUPPRESSED,)]=small
        released[capture]=large
    if 0<pool<k and released:
        capture=min(released,key=lambda x:(sum(released[x].values()),x))
        pool+=sum(released.pop(capture).values())
    out=[{"capture":capture,"moves":list(moves),"count":n}
         for capture,paths in sorted(released.items()) for moves,n in sorted(paths.items())]
    if pool:out.append({"capture":SUPPRESSED,"moves":[SUPPRESSED],"count":pool})
    return out


def _prefix_keys(capture,moves,terminal):
    """Yield every move, capture-specific move and adjacent pair a trajectory prefix shows."""
    for i,m in enumerate(moves):
        yield (m,)
        if m not in INTERVENTION_INTENTS:continue
        yield (capture,m)
        if i+1<len(moves):yield (capture,m,moves[i+1])
        elif terminal=="end_of_capture":yield (capture,m,"none")


def _trajectory_to_pool(records,paths,k):
    """Return one released trajectory to pool, or None.

    Trajectory prefixes and intervention paths describe the same turns. What
    the released prefixes leave over in any move or move-pair total must be
    zero, or have at least k turns from at least k distinct sessions.
    """
    released={(p["capture"],*p["moves"]):p["count"] for p in paths if p["moves"]!=[SUPPRESSED]}
    if not released:return None
    shown=set();left=Counter();sessions=defaultdict(set)
    for r in records:
        f=r["flow"];capture,*moves,terminal=f["trajectory"]
        have=Counter({(m,):n for m,n in r["intents"].items() if m!="other"})
        have[("other",)]=f["intent_resolution"]["explicit_other"]
        have[("unknown",)]=f["intent_resolution"]["abstained"]
        for m,cap,_,nxt,n in f["intervention"]:
            have[(cap,m)]+=n;have[(cap,m,nxt)]+=n
        if tuple(f["trajectory"]) in released:
            for key in _prefix_keys(capture,moves,terminal):
                shown.add(key);have[key]-=1
        for key,n in have.items():
            if n>0:left[key]+=n;sessions[key].add(r["id"])
    small={key for key in shown if left[key] and (left[key]<k or len(sessions[key])<k)}
    if not small:return None
    candidates=[(n,t) for t,n in released.items() if small.intersection(_prefix_keys(t[0],t[1:-1],t[-1]))]
    return min(candidates)[1]


def _trajectory_path_violations(semantic,flow,k):
    """Audit the same rule using published numbers only."""
    shown=Counter()
    for p in flow["trajectories"]["paths"]:
        if p["moves"]!=[SUPPRESSED]:
            for key in _prefix_keys(p["capture"],p["moves"][:-1],p["moves"][-1]):shown[key]+=p["count"]
    known={(m,):semantic["intents"][m] for m in MOVES if m in semantic["intents"] and m!="other"}
    q=flow["intent_resolution"]
    if q["explicit_other"] is not None:known[("other",)]=q["explicit_other"]
    if q["abstained"] is not None:known[("unknown",)]=q["abstained"]
    pairs=defaultdict(Counter)
    for p in flow["intervention"]["paths"]:
        if p["capture"]!=SUPPRESSED:pairs[(p["capture"],p["intent"])][p["next_move"]]+=p["count"]
    for m in INTERVENTION_INTENTS:
        row=semantic["by_intent"][m]
        for capture,columns in (("full",("tool_activity","response_only","no_response")),("history_only",("history_only",)),("message_only",("message_only",))):
            if any(row[c] is None for c in columns):continue
            total=sum(row[c] for c in columns);known[(capture,m)]=total
            nexts=pairs[(capture,m)]
            if SUPPRESSED not in nexts and sum(nexts.values())==total:
                known.update({(capture,m,n):v for n,v in nexts.items()})
    return [{"kind":"flow_trajectory_path_residual","residual":known[key]-n,"threshold":k}
            for key,n in sorted(shown.items()) if key in known and 0<known[key]-n<k]


def _trajectory_source_violations(sources,traj_paths,k,*,prefix="flow_semantic"):
    """Detect per-capture-kind subtraction leaks between source totals and flow trajectories."""
    kept_by_cap={c:0 for c in CAPTURES}
    other_sess=0
    for r in sources:
        if r["harness"]=="Other":
            other_sess+=r["sessions"]
        else:
            kept_by_cap[harness_capture_kind(r["harness"])]+=r["sessions"]
    flow_by_cap={c:0 for c in CAPTURES}
    flow_sup=0
    for p in traj_paths:
        if p["capture"]==SUPPRESSED:
            flow_sup+=p["count"]
        else:
            flow_by_cap[p["capture"]]+=p["count"]
    violations=[]
    leaked_from_other=0
    leaked_into_flow_sup=0
    for cap in CAPTURES:
        fc=flow_by_cap[cap]
        kc=kept_by_cap[cap]
        if fc>0:
            diff=fc-kc
            if 0<abs(diff)<k:
                violations.append({"kind":f"{prefix}_source_capture_residual","capture":cap,"residual":abs(diff),"threshold":k})
            if diff>0:
                leaked_from_other+=diff
        elif kc>0:
            leaked_into_flow_sup+=kc
    if leaked_from_other>0:
        other_rem=other_sess-leaked_from_other
        if other_rem<0 or 0<other_rem<k:
            violations.append({"kind":f"{prefix}_source_other_residual","residual":other_rem,"threshold":k})
    if leaked_into_flow_sup>0:
        sup_rem=flow_sup-leaked_into_flow_sup
        if sup_rem<0 or 0<sup_rem<k:
            violations.append({"kind":f"{prefix}_trajectory_pool_residual","residual":sup_rem,"threshold":k})
    return violations


def snapshot_digest(s):
    """Hash only the public aggregate; timestamp and digest itself are excluded."""
    return sha256(json.dumps({k:v for k,v in s.items() if k not in ("generated_at","snapshot_digest")},
       sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def semantic_digest(semantic):
    """Bind the companion snapshot to every fixed semantic-v2/v3 field."""
    return sha256(json.dumps({k:v for k,v in semantic.items() if k!="generated_at"},sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def _semantic_suppressed_strata(semantic):
    """Return the set of (intent, capture, action) strata suppressed in semantic-v3."""
    if semantic.get("schema")!="atif-analytics/semantic-v3":
        return set()
    forced=set()
    for m in INTERVENTION_INTENTS:
        row=semantic["by_intent"][m]
        if row["tool_activity"] is None or row["verification_activity"] is None:
            forced.add((m,"full","verification_like"))
            forced.add((m,"full","tool_activity"))
        for col,cap,act in (
            ("response_only","full","response_only"),
            ("no_response","full","no_response"),
            ("history_only","history_only","not_observable"),
            ("message_only","message_only","not_observable"),
        ):
            if row[col] is None:
                forced.add((m,cap,act))
    return forced


def aggregate_flow(records,semantic,k=MIN_COUNT):
    """Aggregate deduplicated records *only*, after validating every local path.

    Missing/legacy flow records are a hard blocker; no reconstructing paths
    from aggregate marginals. Check against the matching semantic-v2 data.
    """
    if type(k) is not int or k<2:raise ValueError("minimum count >=2 required")
    ic=Counter();tc=Counter();quality=Counter();inputs=0;sessions=0;observable=0
    stratum_sessions=defaultdict(set);path_sessions=defaultdict(set)
    # Test direct callers and integration: already chosen records must have
    # distinct stable private identities. A duplicate is never counted twice.
    identities=set()
    for r in records:
        identity=r.get("id")
        if not isinstance(identity,str) or not identity or identity in identities:raise ValueError("flow records must be deduplicated")
        identities.add(identity)
        f=r.get("flow")
        if not isinstance(f,dict) or set(f)!={"intervention","trajectory","intent_resolution"}:raise ValueError("flow cache unavailable; replay normalization")
        q=f["intent_resolution"]
        if set(q)!=set(QUALITY) or any(type(n) is not int or n<0 for n in q.values()) or sum(q.values())!=r["inputs"]:raise ValueError("invalid intent resolution")
        quality.update(q);inputs+=r["inputs"];sessions+=1
        t=f["trajectory"]
        if not isinstance(t,list) or not t or not _valid_trajectory(t[0],t[1:],allow_suppressed=False):raise ValueError("invalid local trajectory")
        tc[tuple(t)]+=1
        if len(t[1:-1])!=min(MAX_INPUTS,r["inputs"]) or t[-1]!=("continues_beyond_prefix" if r["inputs"]>MAX_INPUTS else "end_of_capture"):
            raise ValueError("trajectory length/termination mismatch")
        local=Counter()
        for path in f["intervention"]:
            if not isinstance(path,list) or len(path)!=5:raise ValueError("invalid local intervention")
            a,b,c,d,n=path
            if not _valid_intervention(a,b,c,d,allow_suppressed=False) or type(n) is not int or n<=0 or b!=t[0]:
                raise ValueError("invalid local path")
            if (a,b,c,d) in local:raise ValueError("duplicate local path")
            local[(a,b,c,d)]=n
        if sum(local.values())!=sum(r["intents"].get(m,0) for m in INTERVENTION_INTENTS):
            raise ValueError("intervention count mismatch")
        by_intent=Counter();by_action=Counter()
        for (m,cap,act,nxt),n in local.items():
            by_intent[m]+=n;by_action[(m,act)]+=n
            if cap=="full":observable+=n
            stratum_sessions[(m,cap,act)].add(identity)
            path_sessions[((m,cap,act),nxt)].add(identity)
        for m in INTERVENTION_INTENTS:
            if by_intent[m]!=r["intents"].get(m,0):raise ValueError("intent margin mismatch")
            legacy=r["by_intent"][m]
            if by_action[(m,"not_observable")]!=legacy.get("history_only",0)+legacy.get("message_only",0) or by_action[(m,"verification_like")]!=legacy.get("verification_activity",0) or by_action[(m,"tool_activity")]+by_action[(m,"verification_like")]!=legacy.get("tool_activity",0) or by_action[(m,"response_only")]!=legacy.get("response_only",0) or by_action[(m,"no_response")]!=legacy.get("no_response",0):
                raise ValueError("recorded action margin mismatch")
        ic.update(local)
    if inputs!=semantic["inputs"] or sessions!=semantic["sessions"]:raise ValueError("flow and semantic populations differ")
    total=sum(ic.values())
    if total!=sum(semantic["intents"][m] for m in INTERVENTION_INTENTS):raise ValueError("intervention total differs")
    observed=sum(semantic["followthrough"][k] for k in ("tool_activity","response_only","no_response"))
    if observable!=observed:raise ValueError("observable total differs")
    if quality["abstained"]+quality["explicit_other"]!=semantic["intents"]["other"]:raise ValueError("legacy other totals differ")
    force_pool=_semantic_suppressed_strata(semantic)
    eo,ab=quality["explicit_other"],quality["abstained"]
    if (0<eo<k) or (0<ab<k):
        intent_res={"classified":quality["classified"],"explicit_other":None,"abstained":None}
    else:
        intent_res={"classified":quality["classified"],"explicit_other":eo,"abstained":ab}
    eff_k=k
    kept_by_cap=Counter()
    is_v3=semantic.get("schema")=="atif-analytics/semantic-v3"
    if is_v3:
        eff_k=max(k,semantic["privacy"]["min_sessions"])
        for r in semantic["sources"]:
            if r["harness"]!="Other":
                kept_by_cap[harness_capture_kind(r["harness"])]+=r["sessions"]
    force_caps=set();force_paths=set()
    def _pool_source_residual(paths):
        """Pool captures whose totals would isolate a rare harness; True if any was added."""
        viols=_trajectory_source_violations(semantic["sources"],paths,eff_k)
        flow_counts=Counter()
        for p in paths:
            if p["capture"]!=SUPPRESSED:flow_counts[p["capture"]]+=p["count"]
        if not viols or not flow_counts:return False
        direct={v["capture"] for v in viols if v["kind"]=="flow_semantic_source_capture_residual"}-force_caps
        if direct:
            force_caps.update(direct);return True
        cands=sorted(flow_counts)
        if any(v["kind"]=="flow_semantic_source_other_residual" for v in viols):
            cands=[c for c in cands if flow_counts[c]>kept_by_cap[c]] or cands
        force_caps.add(min(cands,key=lambda c:(flow_counts[c],c)))
        return True
    while True:
        traj_paths=_coarsen_trajectories(tc,k,force_pool_captures=force_caps,force_pool_paths=force_paths)
        if is_v3 and _pool_source_residual(traj_paths):continue
        rare=_trajectory_to_pool(records,traj_paths,eff_k)
        if rare is None:break
        force_paths.add(rare)
    out={"schema":SCHEMA,"classifier":semantic["classifier"],"generated_at":semantic["generated_at"],
        "inputs":inputs,"sessions":sessions,"coverage":dict(semantic["coverage"]),"privacy":{"min_count":k},
        "intent_resolution":intent_res,"semantic_digest":semantic_digest(semantic),
        "intervention":{"total":total,"observable":observable,"paths":_coarsen_interventions(ic,k,stratum_sessions=stratum_sessions,path_sessions=path_sessions,force_pool=force_pool)},
        "trajectories":{"total":sessions,"max_inputs":MAX_INPUTS,"paths":traj_paths}}
    out["snapshot_digest"]=snapshot_digest(out)
    return validate_flow(out,semantic=semantic)


def _valid_intervention(i,c,a,n,allow_suppressed):
    if allow_suppressed and (i,c,a,n)==(SUPPRESSED,)*4:return True
    return (i in INTERVENTION_INTENTS and c in CAPTURES and a in ACTIONS
        and (a=="not_observable")==(c!="full") and (n in NEXT_MOVES or (allow_suppressed and n==SUPPRESSED)))


def _valid_trajectory(c,m,allow_suppressed):
    if allow_suppressed and m==[SUPPRESSED]:return c in (*CAPTURES,SUPPRESSED)
    return (c in CAPTURES and isinstance(m,list) and 2<=len(m)<=MAX_INPUTS+1
        and all(x in MOVES for x in m[:-1]) and m[-1] in TERMINALS
        and (m[-1]!="continues_beyond_prefix" or len(m)==MAX_INPUTS+1))


def validate_flow(s,semantic=None):
    """Fail closed on raw data, incorrect enums, counts, schemas, or privacy."""
    def req(x):
        if not x:raise ValueError("invalid public flow snapshot")
    def count(n):return type(n) is int and n>=0
    def table(obj,keys):return type(obj) is dict and set(obj)==set(keys)
    req(table(s,("schema","classifier","generated_at","inputs","sessions","coverage","privacy","intent_resolution","intervention","trajectories","snapshot_digest","semantic_digest")))
    from .semantic import CLASSIFIER
    req(s["schema"]==SCHEMA and s["classifier"]==CLASSIFIER)
    req(isinstance(s["semantic_digest"],str) and re.fullmatch(r"[0-9a-f]{64}",s["semantic_digest"]) is not None)
    req(isinstance(s["generated_at"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",s["generated_at"]) is not None)
    req(count(s["inputs"]) and count(s["sessions"]) and s["sessions"]<=s["inputs"])
    req(table(s["coverage"],COVERAGE) and all(count(n) for n in s["coverage"].values()) and sum(s["coverage"][k] for k in COVERAGE[1:])==s["coverage"]["discovered"])
    req(table(s["privacy"],("min_count",)));k=s["privacy"]["min_count"];req(type(k) is int and k>=2)
    q=s["intent_resolution"]
    req(table(q,QUALITY) and count(q["classified"]))
    if q["explicit_other"] is None or q["abstained"] is None:
        req(q["explicit_other"] is None and q["abstained"] is None)
        req(q["classified"]<s["inputs"])
    else:
        req(count(q["explicit_other"]) and count(q["abstained"]))
        req(q["classified"]+q["explicit_other"]+q["abstained"]==s["inputs"])
        req(q["explicit_other"]==0 or q["explicit_other"]>=k)
        req(q["abstained"]==0 or q["abstained"]>=k)
    b=s["intervention"];req(table(b,("total","observable","paths")) and count(b["total"]) and count(b["observable"]) and b["observable"]<=b["total"]<=s["inputs"] and type(b["paths"]) is list)
    seen=set();strata={}
    for p in b["paths"]:
        req(table(p,("intent","capture","action","next_move","count")))
        i,c,a,n=(p[x] for x in ("intent","capture","action","next_move"))
        req(all(isinstance(x,str) for x in (i,c,a,n)) and _valid_intervention(i,c,a,n,True))
        v=p["count"];req(count(v) and v>0 and (v>=k or ((i,c,a,n)==(SUPPRESSED,)*4 and v==b["total"])))
        req((i,c,a,n) not in seen);seen.add((i,c,a,n));strata.setdefault((i,c,a),set()).add(n)
    req(all(v=={SUPPRESSED} or SUPPRESSED not in v for v in strata.values()))
    req(sum(p["count"] for p in b["paths"])==b["total"])
    known_obs=sum(p["count"] for p in b["paths"] if p["capture"]=="full")
    known_unobs=sum(p["count"] for p in b["paths"] if p["capture"] in ("history_only","message_only"))
    pool=sum(p["count"] for p in b["paths"] if p["capture"]==SUPPRESSED)
    req(known_obs<=b["observable"]<=known_obs+pool)
    obs_res=b["observable"]-known_obs
    unobs_res=pool-obs_res
    req(known_unobs+unobs_res==b["total"]-b["observable"])
    req(not (known_obs>0 and 0<obs_res<k))
    req(not (known_unobs>0 and 0<unobs_res<k))
    t=s["trajectories"];req(table(t,("total","max_inputs","paths")) and count(t["total"]) and t["total"]==s["sessions"] and type(t["max_inputs"]) is int and t["max_inputs"]==MAX_INPUTS and type(t["paths"]) is list)
    seen=set()
    for p in t["paths"]:
        req(table(p,("capture","moves","count")) and isinstance(p["capture"],str) and type(p["moves"]) is list and all(isinstance(x,str) for x in p["moves"]))
        c,m,n=p["capture"],p["moves"],p["count"]
        req(_valid_trajectory(c,m,True) and count(n) and n>0 and (n>=k or (c==SUPPRESSED and m==[SUPPRESSED] and n==t["total"])))
        req((c,tuple(m)) not in seen);seen.add((c,tuple(m)))
    req(sum(p["count"] for p in t["paths"])==t["total"])
    if semantic is not None:
        req(all(s[k]==semantic[k] for k in ("classifier","generated_at","inputs","sessions","coverage")))
        req(s["semantic_digest"]==semantic_digest(semantic))
        req(b["total"]==sum(semantic["intents"][m] for m in INTERVENTION_INTENTS))
        req(b["observable"]==sum(semantic["followthrough"][m] for m in ("tool_activity","response_only","no_response")))
        if q["explicit_other"] is None:
            req(s["inputs"]-q["classified"]==semantic["intents"]["other"])
        else:
            req(q["explicit_other"]+q["abstained"]==semantic["intents"]["other"])
        if semantic.get("schema")=="atif-analytics/semantic-v3":
            flow_strata=Counter()
            for p in b["paths"]:
                if p["capture"]!=SUPPRESSED:
                    flow_strata[(p["intent"],p["capture"],p["action"])]+=p["count"]
            for (intent,cap,act),cnt in flow_strata.items():
                row=semantic["by_intent"][intent]
                if act in ("verification_like","tool_activity"):
                    req(row["tool_activity"] is not None and row["verification_activity"] is not None)
                    expected=row["verification_activity"] if act=="verification_like" else row["tool_activity"]-row["verification_activity"]
                else:
                    col=cap if act=="not_observable" else act
                    req(row[col] is not None)
                    expected=row[col]
                req(cnt==expected)
            eff_k=max(k,semantic["privacy"]["min_sessions"])
            req(not _trajectory_source_violations(semantic["sources"],t["paths"],eff_k))
    req(s["snapshot_digest"]==snapshot_digest(s))
    return s


def paired_privacy_audit(semantic,flow,projects=None,public=None):
    """Audit cross-artifact privacy coupling across semantic-v2/v3, flow-v1, projects-v2, and public v1.

    Validates paired digests and flags:
    - disclosed semantic.by_intent implied (intent, capture, action) strata with 0 < count < k,
    - flow/semantic stratum residuals (semantic implied minus flow released) with 0 < residual < k,
    - flow disclosing strata suppressed in semantic-v3, or cross-artifact pool subtraction
      residuals with 0 < residual < k,
    - per-capture-kind flow.trajectories vs semantic.sources session subtraction residuals,
    - small intent_resolution sub-counts splitting semantic.intents.other,
    - optional project companion unattributed or cross-snapshot residuals with 0 < residual < k_proj,
    - optional public-snapshot source pooling / cross-artifact alignment checks.
    """
    from .semantic import validate_semantic
    validate_semantic(semantic)
    validate_flow(flow,semantic=semantic)
    is_v3=semantic.get("schema")=="atif-analytics/semantic-v3"
    k=max(flow["privacy"]["min_count"],semantic["privacy"]["min_count"]) if is_v3 else flow["privacy"]["min_count"]
    findings=[]
    flow_strata=Counter()
    known_obs=0
    known_unobs=0
    for p in flow["intervention"]["paths"]:
        if p["capture"]!=SUPPRESSED:
            flow_strata[(p["intent"],p["capture"],p["action"])]+=p["count"]
            if p["capture"]=="full":known_obs+=p["count"]
            else:known_unobs+=p["count"]
    obs_leaked_from_pool=0
    unobs_leaked_from_pool=0
    for intent in INTERVENTION_INTENTS:
        row=semantic["by_intent"][intent]
        if not is_v3:
            implied=(
                ("full","verification_like",row["verification_activity"]),
                ("full","tool_activity",row["tool_activity"]-row["verification_activity"]),
                ("full","response_only",row["response_only"]),
                ("full","no_response",row["no_response"]),
                ("history_only","not_observable",row["history_only"]),
                ("message_only","not_observable",row["message_only"]),
            )
            for capture,action,val in implied:
                if 0<val<k:
                    findings.append({"kind":"semantic_by_intent_small_cell","intent":intent,"capture":capture,"action":action,"count":val,"threshold":k})
                res=val-flow_strata[(intent,capture,action)]
                if 0<res<k:
                    findings.append({"kind":"flow_semantic_stratum_residual","intent":intent,"capture":capture,"action":action,"residual":res,"threshold":k})
        else:
            if row["tool_activity"] is not None and row["verification_activity"] is not None:
                for action,val in (
                    ("verification_like",row["verification_activity"]),
                    ("tool_activity",row["tool_activity"]-row["verification_activity"]),
                ):
                    if 0<val<k:
                        findings.append({"kind":"semantic_by_intent_small_cell","intent":intent,"capture":"full","action":action,"count":val,"threshold":k})
                    fval=flow_strata[(intent,"full",action)]
                    res=val-fval
                    if 0<res<k:
                        findings.append({"kind":"flow_semantic_stratum_residual","intent":intent,"capture":"full","action":action,"residual":res,"threshold":k})
                    if val>0 and fval==0:
                        obs_leaked_from_pool+=val
            else:
                for action in ("verification_like","tool_activity"):
                    if flow_strata[(intent,"full",action)]>0:
                        findings.append({"kind":"flow_discloses_suppressed_semantic_stratum","intent":intent,"capture":"full","action":action,"count":flow_strata[(intent,"full",action)],"threshold":k})
                if row["tool_activity"] is not None:
                    val=row["tool_activity"]
                    if 0<val<k:
                        findings.append({"kind":"semantic_by_intent_small_cell","intent":intent,"capture":"full","action":"tool_activity","count":val,"threshold":k})
                    if val>0:
                        obs_leaked_from_pool+=val
            for col,capture,action in (
                ("response_only","full","response_only"),
                ("no_response","full","no_response"),
                ("history_only","history_only","not_observable"),
                ("message_only","message_only","not_observable"),
            ):
                val=row[col]
                fval=flow_strata[(intent,capture,action)]
                if val is None:
                    if fval>0:
                        findings.append({"kind":"flow_discloses_suppressed_semantic_stratum","intent":intent,"capture":capture,"action":action,"count":fval,"threshold":k})
                else:
                    if 0<val<k:
                        findings.append({"kind":"semantic_by_intent_small_cell","intent":intent,"capture":capture,"action":action,"count":val,"threshold":k})
                    res=val-fval
                    if 0<res<k:
                        findings.append({"kind":"flow_semantic_stratum_residual","intent":intent,"capture":capture,"action":action,"residual":res,"threshold":k})
                    if val>0 and fval==0:
                        if capture=="full":obs_leaked_from_pool+=val
                        else:unobs_leaked_from_pool+=val
    if is_v3:
        obs_pool=flow["intervention"]["observable"]-known_obs
        unobs_pool=(flow["intervention"]["total"]-flow["intervention"]["observable"])-known_unobs
        obs_rem=obs_pool-obs_leaked_from_pool
        unobs_rem=unobs_pool-unobs_leaked_from_pool
        if (known_obs>0 or obs_leaked_from_pool>0) and 0<obs_rem<k:
            findings.append({"kind":"flow_semantic_observable_pool_residual","residual":obs_rem,"threshold":k})
        if (known_unobs>0 or unobs_leaked_from_pool>0) and 0<unobs_rem<k:
            findings.append({"kind":"flow_semantic_unobservable_pool_residual","residual":unobs_rem,"threshold":k})
    k_sess=max(flow["privacy"]["min_count"],semantic["privacy"]["min_sessions"]) if is_v3 else k
    findings.extend(_trajectory_source_violations(semantic["sources"],flow["trajectories"]["paths"],k_sess))
    findings.extend(_trajectory_path_violations(semantic,flow,k_sess))
    q=flow["intent_resolution"]
    if q["explicit_other"] is not None and q["abstained"] is not None:
        for field in ("explicit_other","abstained"):
            if 0<q[field]<k:
                findings.append({"kind":"flow_intent_resolution_small_cell","field":field,"count":q[field],"threshold":k})
    if public is not None:
        validate_snapshot(public)
        if (public["inputs"],public["sessions"])!=(semantic["inputs"],semantic["sessions"]):
            raise ValueError("public and semantic snapshots do not match")
        pub_map={r["harness"]:(r["inputs"],r["sessions"]) for r in public["sources"]}
        sem_map={r["harness"]:(r["inputs"],r["sessions"]) for r in semantic["sources"]}
        for r in public["sources"]:
            whole_other=(len(public["sources"])==1 and r["harness"]=="Other" and r["inputs"]==public["inputs"] and r["sessions"]==public["sessions"])
            if not whole_other and (r["inputs"]<k or r["sessions"]<k_sess):
                findings.append({"kind":"public_source_small_cell","harness":r["harness"],"inputs":r["inputs"],"sessions":r["sessions"],"threshold":k_sess})
        if is_v3:
            for h,vals in pub_map.items():
                if h!="Other" and h not in sem_map:
                    findings.append({"kind":"public_discloses_suppressed_semantic_source","harness":h,"inputs":vals[0],"sessions":vals[1]})
                elif h in sem_map and sem_map[h]!=vals:
                    findings.append({"kind":"public_semantic_source_mismatch","harness":h,"public":vals,"semantic":sem_map[h]})
            for h,vals in sem_map.items():
                if h!="Other" and h not in pub_map:
                    findings.append({"kind":"semantic_discloses_suppressed_public_source","harness":h,"inputs":vals[0],"sessions":vals[1]})
        findings.extend(_trajectory_source_violations(public["sources"],flow["trajectories"]["paths"],k_sess,prefix="flow_public"))
    if projects is not None:
        from .project import validate_project_snapshot
        validate_project_snapshot(projects)
        if not (all(projects[key]==semantic[key] for key in ("classifier","generated_at","inputs","sessions","coverage"))
                and projects["semantic_digest"]==semantic_digest(semantic)):
            raise ValueError("projects and semantic snapshots do not match")
        kp=projects["privacy"]["min_sessions"]
        if projects["projects"] and 0<projects["unattributed_inputs"]<kp:
            findings.append({"kind":"project_unattributed_small_residual","count":projects["unattributed_inputs"],"threshold":kp})
        disclosed=[r for r in projects["projects"] if r["interventions"] is not None]
        if disclosed:
            sem_i=sum(semantic["intents"][m] for m in INTERVENTION_INTENTS)
            sem_o=sum(semantic["followthrough"][m] for m in ("tool_activity","response_only","no_response"))
            sem_v=semantic["followthrough"]["verification_activity"]
            res_in=semantic["inputs"]-sum(r["inputs"] for r in disclosed)
            res_i=sem_i-sum(r["interventions"] for r in disclosed)
            res_o=sem_o-sum(r["observable"] for r in disclosed)
            res_v=sem_v-sum(r["verification_like"] for r in disclosed)
            for metric,val in (
                ("interventions",res_i),
                ("observable",res_o),
                ("verification_like",res_v),
                ("unobserved_interventions",res_i-res_o),
                ("other_observable",res_o-res_v),
                ("nonintervention_residual",res_in-res_i),
            ):
                if 0<val<kp:
                    findings.append({"kind":"project_semantic_small_residual","metric":metric,"residual":val,"threshold":kp})
    return {"ok":not findings,"min_count":k,"findings":findings}
