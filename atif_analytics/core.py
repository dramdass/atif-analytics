"""Canonical ATIF reader and deterministic, deliberately conservative analytics."""
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

TOPICS = ("inference", "agents", "world", "cloud", "writing", "mixed", "unknown")
STEERING = ("correction", "direction", "evidence", "hypothesis")
HARNESSES = ("Claude","Claude History", "Codex", "Pi", "Gemini", "Antigravity", "OTel", "ATIF", "Harbor", "OpenAI", "Inspect")
SOURCE_HARNESSES = (*HARNESSES, "Other")
MIN_COUNT = 5
MIN_SESSIONS = 5
PATTERNS = {
    "inference": r"\b(?:inference|serving|vllm|sglang|tgi|gpu|cuda|kv.cache|prefill|decode|throughput|latency|modelplane|tensor.parallel|quantiz\w+|batching|accelerator|checkpoint.serving)\b",
    "agents": r"\b(?:agent\w*|harness\w*|eval\w*|verifier|benchmark\w*|atif|harbor|trajectory|rollout|reward|post.training|fine.tun\w+|sft|grpo|rlhf|tool.call|orchestrat\w+)\b",
    "world": r"\b(?:world.model\w*|memory|episodic|spatial|planning.agent|game\w*|arc.agi|spelke|object.permanence|environment.rollout|state.transition|belief.state|sensorimotor|latent.dynamics)\b",
    "cloud": r"\b(?:kubernetes|crossplane|cloud|iam|networking|terraform|control.plane|identity|rbac|security|k8s|infrastructure|reconcile)\b",
    "writing": r"\b(?:blog|article|resume|résumé|interview|career|recruiter|portfolio|consulting|website|poem|restaurant|travel|vacation|family|product.design|copywriting)\b",
}
RE = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}
CORRECT = re.compile(r"\b(?:not that|actually|instead|wrong|incorrect|don't|do not|must not|avoid|constraint|must|ensure|fix|change this|rather than|only when|never|too much|missing)\b", re.I)
EVIDENCE = re.compile(r"\b(?:verify|validate|measure|evaluate|benchmark|ablation|baseline|evidence|held.out|reproducib\w+|confidence interval|falsif\w+|test result|experiment|compare against)\b", re.I)
HYPOTHESIS = re.compile(r"\b(?:hypothesis|hunch|I think|what if|could it be|I suspect|maybe we|my idea|conjecture|suppose)\b", re.I)
DIRECTION = re.compile(r"\b(?:let's|let us|try|explore|implement|build|add|create|investigate|design|develop|switch to|now focus|next step|run this|start with)\b", re.I)
CONTROL = re.compile(r"\b(?:held.out|ablation|falsif\w+|confound\w+|negative control|positive control|confidence interval|matched (?:budget|tokens|tasks)|same (?:planner|budget|seed|harness|tasks)|freeze (?:the |all )?(?:baseline|model|checkpoint|split)|reproducib\w+)\b",re.I)
WRAPPER_TAGS = (
    "system-reminder",
    "environment_context",
    "developer_instructions",
    "user_instructions",
    "tool_result",
    "tool-response",
    "command-output",
    "local-command-stdout",
)
_WRAPPER_ALT = "|".join(WRAPPER_TAGS)
_WRAPPER_TOKEN = re.compile(
    rf"<(?:(?P<open>{_WRAPPER_ALT})(?:\s[^<>]*)?|/(?P<close>{_WRAPPER_ALT})\s*)>",
    re.I,
)
SYSTEM_START = re.compile(r"^\s*(?:<system-reminder>|<environment_context>|<tool_result>|<local-command-stdout>|<command-name>|\[automated notification\]|\[agent notification\])", re.I)

def strip_wrappers(text):
    """Strip matched wrapper tag pairs in linear O(N) time without cross-tag matching."""
    if "<" not in text:
        return text
    opens = []
    closes = defaultdict(list)
    for m in _WRAPPER_TOKEN.finditer(text):
        tag = m.group("open")
        if tag is not None:
            opens.append((tag.lower(), m.start(), m.end()))
        else:
            closes[m.group("close").lower()].append((m.start(), m.end()))
    if not opens or not closes:
        return text
    out = []
    pos = 0
    ptr = defaultdict(int)
    for tag, o_start, o_end in opens:
        if o_start < pos:
            continue
        tag_closes = closes.get(tag)
        if not tag_closes:
            continue
        idx = ptr[tag]
        n = len(tag_closes)
        while idx < n and tag_closes[idx][0] < o_end:
            idx += 1
        ptr[tag] = idx
        if idx < n:
            out.append(text[pos:o_start])
            pos = tag_closes[idx][1]
            ptr[tag] = idx + 1
    if not out:
        return text
    out.append(text[pos:])
    return "".join(out)

def text_part(value):
    if isinstance(value,str): return value
    if isinstance(value,list):
        return "\n".join(text_part(x) for x in value)
    if isinstance(value,dict):
        return text_part(value.get("text", "")) if value.get("type") in ("text", "input_text") else ""
    return ""
def human_text(step):
    if step.get("source")!="user": return ""
    if step.get("tool_calls") or step.get("observation"): return ""
    value=strip_wrappers(text_part(step.get("message"))).strip()
    if not value or SYSTEM_START.search(value) or value.startswith(("[tool result]", "Command:")): return ""
    return value

def topic(text):
    scores=Counter({k: len(v.findall(text)) for k,v in RE.items()})
    best=scores.most_common()
    if not best or best[0][1]==0:return "unknown"
    if best[1][1]==best[0][1]:return "mixed"
    return best[0][0]
def contextualize(labels):
    result=list(labels)
    for i,label in enumerate(labels):
        if label!="unknown":continue
        near=[x for x in labels[max(0,i-8):min(len(labels),i+9)] if x not in ("unknown","mixed")]
        ranked=Counter(near).most_common()
        if ranked and ranked[0][1]>=2 and ranked[0][1]/len(near)>=0.75:
            result[i]=ranked[0][0]
    return result
def steering(text):
    # Exclusive priority prevents one input being counted multiple times.
    for label,regex in (("evidence",EVIDENCE),("correction",CORRECT),("hypothesis",HYPOTHESIS),("direction",DIRECTION)):
        if regex.search(text):return label
    return None
def timestamp(value):
    if isinstance(value,str):
        try:return datetime.fromisoformat(value.replace("Z","+00:00")).astimezone(timezone.utc).date().isoformat()
        except (ValueError,OverflowError):return None
    return None

def validate_trajectory_shape(obj):
    if isinstance(obj,dict) and str(obj.get("schema_version","")).startswith("ATIF-v2"):
        raise ValueError("ATIF v2 is not supported; provide an ATIF v1 snapshot")
    if not isinstance(obj,dict) or obj.get("schema_version") not in {f"ATIF-v1.{i}" for i in range(9)} or not isinstance(obj.get("steps"),list):
        raise ValueError("expected a supported ATIF v1 trajectory")

def summarize_trajectory(obj, harness):
    if harness not in HARNESSES: raise ValueError("unrecognized harness label")
    validate_trajectory_shape(obj)
    steps=obj["steps"]
    messages=[(human_text(s),timestamp(s.get("timestamp"))) for s in steps if isinstance(s,dict)]
    messages=[(m,d) for m,d in messages if m]
    labels=contextualize([topic(m) for m,_ in messages])
    dates=[d for _,d in messages if d]
    if not messages:return None
    # Internal pseudonymous ID: never exported. Prefer the stable trajectory/session ID.
    sid=obj.get("trajectory_id") or obj.get("session_id")
    if not sid: raise ValueError("ATIF missing stable identity")
    identity_harness="Claude" if harness=="Claude History" else harness
    digest=hashlib.sha256((identity_harness+"\0"+str(sid)).encode()).hexdigest()
    sc=Counter(k for m,_ in messages if (k:=steering(m)))
    return {"id":digest,"harness":harness,"capture":capture_kind(obj,harness),"inputs":len(messages),"topics":dict(Counter(labels)),
            "steering":dict(sc),"controls":sum(bool(CONTROL.search(m)) for m,_ in messages),
            "first":min(dates) if dates else None,"last":max(dates) if dates else None}

def harness_capture_kind(harness):
    if harness=="Claude History":return "history_only"
    if harness=="Antigravity":return "message_only"
    return "full"

PARTIAL_CAPTURES=("message-projection","decision-candidate-only","v2-review-projection","classification-review-window")
CAPTURE_RANK={"history_only":0,"message_only":1,"full":2}

def capture_kind(obj,harness):
    """Classify how much of one trajectory was retained; malformed flags count as partial."""
    extra=obj.get("extra") or {}
    kind=extra.get("capture_kind")
    if harness=="Claude History" or kind=="human-input-history":return "history_only"
    if harness=="Antigravity" or kind in PARTIAL_CAPTURES or extra.get("partial_capture",False) is not False:return "message_only"
    return "full"

def pool_sources(counts,sess,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    """Pool rare harnesses into Other with capture-kind-aligned complementary suppression."""
    kept=[]
    sup_inputs=Counter()
    sup_sessions=Counter()
    for h in HARNESSES:
        if h not in counts:continue
        ci,cs=counts[h],sess[h]
        cap=harness_capture_kind(h)
        if ci<min_count or cs<min_sessions:
            sup_inputs[cap]+=ci;sup_sessions[cap]+=cs
        else:
            kept.append({"harness":h,"inputs":ci,"sessions":cs})
    # Phase 1: complementary suppression within each capture kind so subtracting
    # kept harnesses from flow.trajectories per capture kind cannot recover a sub-k harness.
    for cap in ("full","history_only","message_only"):
        while sup_inputs[cap]>0 and (sup_inputs[cap]<min_count or sup_sessions[cap]<min_sessions):
            same_cap=[r for r in kept if harness_capture_kind(r["harness"])==cap]
            if not same_cap:break
            victim=min(same_cap,key=lambda r:(r["sessions"],r["inputs"],r["harness"]))
            kept.remove(victim)
            sup_inputs[cap]+=victim["inputs"]
            sup_sessions[cap]+=victim["sessions"]
    # Phase 2: global Other floor if a capture kind had no kept partner to absorb it.
    other_inputs=sum(sup_inputs.values())
    other_sessions=sum(sup_sessions.values())
    while other_inputs>0 and (other_inputs<min_count or other_sessions<min_sessions) and kept:
        cap_counts=Counter(harness_capture_kind(r["harness"]) for r in kept)
        victim=min(
            kept,
            key=lambda r:(
                cap_counts[harness_capture_kind(r["harness"])]>1,
                r["sessions"],
                r["inputs"],
                r["harness"],
            ),
        )
        kept.remove(victim)
        cap=harness_capture_kind(victim["harness"])
        sup_inputs[cap]+=victim["inputs"]
        sup_sessions[cap]+=victim["sessions"]
        other_inputs+=victim["inputs"]
        other_sessions+=victim["sessions"]
    sources=list(kept)
    if other_inputs>0:
        sources.append({"harness":"Other","inputs":other_inputs,"sessions":other_sessions})
    return sources

def aggregate(records,coverage,*,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    if type(min_count) is not int or min_count<MIN_COUNT or type(min_sessions) is not int or min_sessions<MIN_SESSIONS:
        raise ValueError("min_count and min_sessions must be integers >= 5")
    dedup={}
    def rank(rec):
        # Fuller captures take precedence over projections, even when a
        # projection retained more entries. semantic.dedup_semantic uses the
        # same order, so both censuses select the same records.
        return (CAPTURE_RANK[rec.get("capture") or harness_capture_kind(rec["harness"])],rec["inputs"])
    for rec in records:
        if rec and (rec["id"] not in dedup or rank(rec)>rank(dedup[rec["id"]])):dedup[rec["id"]]=rec
    rows=list(dedup.values())
    topics,steers,inputs_by,sessions_by=Counter(),Counter(),Counter(),Counter()
    ds=[]; controls=control_sessions=0
    for r in rows:
        topics.update(r["topics"]);steers.update(r["steering"])
        inputs_by[r["harness"]]+=r["inputs"];sessions_by[r["harness"]]+=1
        controls+=r["controls"];control_sessions+=bool(r["controls"])
        ds.extend(d for d in (r["first"],r["last"]) if d)
    result={"schema":"atif-analytics/v1","classifier":"local-rules-v1",
            "generated_at":datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00","Z"),
            "inputs":sum(topics.values()),"sessions":len(rows),"first_date":min(ds) if ds else None,"last_date":max(ds) if ds else None,
            "topics":{k:topics[k] for k in TOPICS},"steering":{k:steers[k] for k in STEERING},
            "strict_controls":{"inputs":controls,"sessions":control_sessions},
            "sources":pool_sources(inputs_by,sessions_by,min_count=min_count,min_sessions=min_sessions),
            "coverage":{k:int(coverage.get(k,0)) for k in ("discovered","processed","failed","skipped","pending")}}
    validate_snapshot(result,min_count=min_count,min_sessions=min_sessions)
    return result
def validate_snapshot(s,*,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    """Reject arbitrary keys, paths, identifiers, prose or inconsistent counts before publishing."""
    def count(x):return type(x) is int and x>=0
    def require(condition):
        if not condition:raise ValueError("invalid public snapshot")
    require(type(min_count) is int and min_count>=MIN_COUNT and type(min_sessions) is int and min_sessions>=MIN_SESSIONS)
    require(type(s) is dict and set(s)=={"schema","classifier","generated_at","inputs","sessions","first_date","last_date","topics","steering","strict_controls","sources","coverage"})
    require(s["schema"]=="atif-analytics/v1" and s["classifier"]=="local-rules-v1")
    require(isinstance(s["generated_at"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",s["generated_at"]))
    require(all(d is None or (isinstance(d,str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}",d)) for d in (s["first_date"],s["last_date"])))
    require(count(s["inputs"]) and count(s["sessions"]) and s["sessions"]<=s["inputs"])
    require(set(s["topics"])==set(TOPICS) and all(count(x) for x in s["topics"].values()) and sum(s["topics"].values())==s["inputs"])
    require(set(s["steering"])==set(STEERING) and all(count(x) for x in s["steering"].values()) and sum(s["steering"].values())<=s["inputs"])
    require(set(s["strict_controls"])=={"inputs","sessions"} and all(count(x) for x in s["strict_controls"].values()) and s["strict_controls"]["inputs"]<=s["inputs"] and s["strict_controls"]["sessions"]<=s["sessions"])
    require(isinstance(s["sources"],list))
    for r in s["sources"]:
        require(type(r) is dict and set(r)=={"harness","inputs","sessions"} and r["harness"] in SOURCE_HARNESSES)
        require(count(r["inputs"]) and count(r["sessions"]) and r["inputs"]>0 and r["sessions"]>0 and r["sessions"]<=r["inputs"])
        whole_other=(len(s["sources"])==1 and r["harness"]=="Other" and r["inputs"]==s["inputs"] and r["sessions"]==s["sessions"])
        require((r["inputs"]>=min_count and r["sessions"]>=min_sessions) or whole_other)
    require(len({r["harness"] for r in s["sources"]})==len(s["sources"]) and sum(r["inputs"] for r in s["sources"])==s["inputs"] and sum(r["sessions"] for r in s["sources"])==s["sessions"])
    require(set(s["coverage"])=={"discovered","processed","failed","skipped","pending"} and all(count(x) for x in s["coverage"].values()))
    require(sum(s["coverage"][k] for k in ("processed","failed","skipped","pending"))==s["coverage"]["discovered"])
    return s
