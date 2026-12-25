"""Local review triage using the same normalized response windows as ATIF-evals."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from .core import CORRECT, EVIDENCE, human_text

ACTIONS=("not_observable","verification_like","tool_activity","response_only","no_response")
SLICES={
    "evidence_without_verification_marker":"Review whether a requested check was actually performed; inspection is needed before labeling failure.",
    "no_recorded_response":"Inspect the capture boundary or agent response handling; absence of a record is not proof of abandonment.",
    "correction_after_recorded_response":"Read the preceding response and the next corrective input; do not infer causation.",
    "evidence_unobservable":"Obtain full tool traces before claiming evidence follow-through.",
}


def diagnose(paths,queue_limit=10,fmt="atif"):
    """Return closed aggregate counts and a private, bounded review queue.

    Caller must keep the second return value local. Explicit inputs only: no
    implicit directory recursion, network, embeddings or collector state.
    """
    if type(queue_limit) is not int or not 0<=queue_limit<=100:
        raise ValueError("queue limit must be between 0 and 100")
    from atif_evals import atif
    from atif_evals.interaction import iter_windows
    from atif_evals.convert import FORMATS,iter_trajectories
    if fmt not in FORMATS or fmt=="harbor-job":raise ValueError("normalize Harbor jobs to ATIF first")
    if fmt!="atif" and any(not p.is_file() for p in paths):raise ValueError("vendor inputs must be explicit files")
    files=sorted({q.resolve() for p in paths for q in (p.glob("*.json") if p.is_dir() else [p])})
    if not files:raise ValueError("no explicit ATIF files")
    ids=set();counts=Counter();captures=Counter();evidence=Counter()
    slice_counts=Counter();slice_sessions=defaultdict(set);queue=defaultdict(list)
    sessions=0;inputs=0

    def flag(kind,tid,step):
        slice_counts[kind]+=1;slice_sessions[kind].add(tid)
        if len(queue[kind])<queue_limit:
            queue[kind].append({"trajectory_id":tid,"step_id":step["step_id"]})

    def normalized():
        for file in files:
            try:
                if fmt=="atif":yield atif.load(file)
                else:yield from iter_trajectories(file,fmt)
            except Exception:
                raise ValueError("invalid input; no diagnostic report produced") from None

    for t in normalized():
        tid=t.trajectory_id or t.session_id
        if not isinstance(tid,str) or not tid or tid in ids:
            raise ValueError("missing or duplicate trajectory identity; no report produced")
        ids.add(tid);data=t.model_dump(mode="json",exclude_none=True)
        steps=data["steps"]
        human={i:txt for i,step in enumerate(steps) if (txt:=human_text(step))}
        windows=list(iter_windows(data,user_step_indices=sorted(human)))
        if not windows:continue
        sessions+=1
        previous=None
        for w in windows:
            inputs+=1;counts[w.action]+=1;captures[w.capture]+=1
            text=human[w.step_index];step=steps[w.step_index]
            if w.action=="no_response":flag("no_recorded_response",tid,step)
            if EVIDENCE.search(text):
                evidence[w.action]+=1
                if w.action=="not_observable":flag("evidence_unobservable",tid,step)
                elif w.action!="verification_like":flag("evidence_without_verification_marker",tid,step)
            if previous and previous.action in ("verification_like","tool_activity","response_only") and CORRECT.search(text):
                flag("correction_after_recorded_response",tid,step)
            previous=w
    if not inputs:raise ValueError("no eligible recorded human inputs")
    total_evidence=sum(evidence.values())
    report={"schema":"atif-analytics/diagnostic-v1","classifier":"lexical-review-markers-v1","files":len(files),"sessions":sessions,"inputs":inputs,
            "observed_inputs":inputs-counts["not_observable"],"capture":{k:captures[k] for k in ("full","history_only","message_only")},
            "actions":{k:counts[k] for k in ACTIONS},
            "evidence_markers":{"inputs":total_evidence,"observed_inputs":total_evidence-evidence["not_observable"],"actions":{k:evidence[k] for k in ACTIONS}},
            "review_slices":[{"id":kind,"inputs":slice_counts[kind],"sessions":len(slice_sessions[kind]),"next_step":SLICES[kind]}
                             for kind in SLICES]}
    private={"schema":"atif-analytics/private-review-queue-v1","slices":[{"id":k,"samples":queue[k]} for k in SLICES]}
    return report,private


def write_private_queue(path,data):
    """Create a new mode-0600 file, never replace existing files or symlinks."""
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:json.dump(data,f,indent=2);f.write("\n")
