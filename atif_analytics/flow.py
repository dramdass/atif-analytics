"""Deterministic conversation paths and privacy-safe, versioned aggregates.

A path describes recorded events, never a causal outcome or passing check.
No raw messages, session identifiers, tool arguments, or paths leave this module.
"""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
import json
import re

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


def _coarsen_interventions(counts,k):
    """Whole-stratum suppression prevents rare next-label subtraction.

    The previously published semantic-v2 action margins are exact. If any
    next-move bin is small, release only that stratum's total, so subtracting
    its released paths from its known total cannot identify a rare next bin.
    Tiny strata are pooled without their labels. Complementary suppression is
    enforced independently for observable (capture=="full") and unobservable
    (capture!="full") pools so subtracting known paths from intervention.observable
    or total-observable cannot isolate a rare residual. Only a whole-population
    side total or whole-population pool may remain <k.
    """
    strata={}
    for (intent,capture,action,nxt),n in sorted(counts.items()):
        strata.setdefault((intent,capture,action),{})[nxt]=n
    released={}
    obs_pooled=0
    unobs_pooled=0
    for key,ns in strata.items():
        total=sum(ns.values())
        if total<k:
            if key[1]=="full":obs_pooled+=total
            else:unobs_pooled+=total
        elif any(n<k for n in ns.values()):
            released[key]={SUPPRESSED:total}
        else:
            released[key]=ns
    def _pop_smallest(pred):
        nonlocal obs_pooled,unobs_pooled
        candidates=[q for q in released if pred(q)]
        if not candidates:return False
        key=min(candidates,key=lambda q:(sum(released[q].values()),q))
        n=sum(released.pop(key).values())
        if key[1]=="full":obs_pooled+=n
        else:unobs_pooled+=n
        return True
    changed=True
    while changed:
        changed=False
        if 0<obs_pooled<k and _pop_smallest(lambda q:q[1]=="full"):
            changed=True
        if 0<unobs_pooled<k and _pop_smallest(lambda q:q[1]!="full"):
            changed=True
        if 0<obs_pooled+unobs_pooled<k and _pop_smallest(lambda q:True):
            changed=True
    pooled=obs_pooled+unobs_pooled
    paths=[{"intent":key[0],"capture":key[1],"action":key[2],
            "next_move":move,"count":n}
           for key,ns in sorted(released.items()) for move,n in sorted(ns.items())]
    if pooled:paths.append({"intent":SUPPRESSED,"capture":SUPPRESSED,"action":SUPPRESSED,"next_move":SUPPRESSED,"count":pooled})
    return paths


def _coarsen_trajectories(counts,k):
    strata={}
    for (capture,*moves),n in sorted(counts.items()):
        strata.setdefault(capture,{})[tuple(moves)]=n
    released={};pool=0
    for capture,paths in sorted(strata.items()):
        total=sum(paths.values())
        if total<k:
            pool+=total;continue
        large={m:n for m,n in paths.items() if n>=k}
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


def snapshot_digest(s):
    """Hash only the public aggregate; timestamp and digest itself are excluded."""
    return sha256(json.dumps({k:v for k,v in s.items() if k not in ("generated_at","snapshot_digest")},
       sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def semantic_digest(semantic):
    """Bind the companion snapshot to every fixed semantic-v2 field."""
    return sha256(json.dumps({k:v for k,v in semantic.items() if k!="generated_at"},sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def aggregate_flow(records,semantic,k=MIN_COUNT):
    """Aggregate deduplicated records *only*, after validating every local path.

    Missing/legacy flow records are a hard blocker; no reconstructing paths
    from aggregate marginals. Check against the matching semantic-v2 data.
    """
    if type(k) is not int or k<2:raise ValueError("minimum count >=2 required")
    ic=Counter();tc=Counter();quality=Counter();inputs=0;sessions=0;observable=0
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
    out={"schema":SCHEMA,"classifier":semantic["classifier"],"generated_at":semantic["generated_at"],
        "inputs":inputs,"sessions":sessions,"coverage":dict(semantic["coverage"]),"privacy":{"min_count":k},
        "intent_resolution":{key:quality[key] for key in QUALITY},"semantic_digest":semantic_digest(semantic),
        "intervention":{"total":total,"observable":observable,"paths":_coarsen_interventions(ic,k)},
        "trajectories":{"total":sessions,"max_inputs":MAX_INPUTS,"paths":_coarsen_trajectories(tc,k)}}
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
    q=s["intent_resolution"];req(table(q,QUALITY) and all(count(n) for n in q.values()) and sum(q.values())==s["inputs"])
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
        req(q["explicit_other"]+q["abstained"]==semantic["intents"]["other"])
    req(s["snapshot_digest"]==snapshot_digest(s))
    return s
