"""Local semantic topic and contribution analysis over normalized ATIF.

No embeddings or messages are persisted. Only closed-enum aggregate counts leave
the collector. Follow-through is an observed event, not proof of causal value.
"""
import json,os,subprocess,hashlib,re
from collections import Counter
from datetime import datetime,timezone
from .core import HARNESSES,TOPICS,human_text,topic,CONTROL,HYPOTHESIS,CORRECT,EVIDENCE,DIRECTION

CLASSIFIER="bge-small-en-v1.5-context-v3"
TOPIC_ANCHORS={
 "inference":["large language model inference serving GPU accelerator throughput and time to first token","model serving engine batching memory KV cache checkpoint cold start","benchmark capacity performance latency tokens per second model deployment"],
 "agents":["AI agent evaluation harness trajectory grading verifier tool calls and task success","LLM agents reinforcement learning finetuning post-training reasoning benchmark","coding agents agent orchestration workflows model judges and evaluation methodology"],
 "world":["world model memory state transitions planning and interactive prediction","game agent spatial reasoning hidden state ARC environment object permanence","episodic memory latent dynamics observation action world simulation"],
 "cloud":["cloud infrastructure Kubernetes Crossplane security networking identity control plane","distributed system reconciler API cloud service deployment and infrastructure","cybersecurity policy IAM role access control storage networking Kubernetes"],
 "writing":["writing blog editing technical prose resume job hiring portfolio website","product planning consultancy customer communication personal travel and family","draft email improve wording presentation explain design document"],
 "other":["short acknowledgement yes okay continue do it thanks","general conversation greeting miscellaneous unclear reference","unrelated question or unknown topic with insufficient information"],
}
INTENT_ANCHORS={
 "hypothesis":["I think a new approach might work because of this mechanism","what if we try this alternative explanation or propose a novel idea","my hypothesis predicts a different outcome consider this counterexample"],
 "experimental_design":["control the experiment hold baseline budget seed fixed ablation matched comparison","measure results validate with independent evidence test against held out cases","design an evaluation benchmark and define acceptance criteria"],
 "correction":["that is incorrect change it do not do this fix the constraint","revise your previous answer you missed this requirement","this result is wrong use this instead avoid the previous approach"],
 "architecture":["choose architecture components interfaces and tradeoffs design the system","we should use a different model or protocol make this engineering decision","define system boundaries implementation approach design option and rationale"],
 "implementation":["implement build add run the code deploy and make the changes","please complete the task generate an artifact execute a command","make that feature work update files and test it"],
 "question":["explain how this works why did this happen what are the options","can you tell me more summarize compare and look up facts","information seeking question about a technical concept"],
 "approval":["yes please proceed do it continue with the plan","approved sounds good go ahead make it happen","okay that works keep going agreed"],
 "other":["general conversation and context not a request","unrelated comment or insufficient context to determine intent","thanks or acknowledgement without directing work"],
}
INTENTS=tuple(INTENT_ANCHORS)
INTERVENTIONS=("hypothesis","experimental_design","correction","architecture","implementation")
RESOLUTION=("direct","context","mixed","unresolved")
FOLLOW=("tool_activity","response_only","no_response","history_only","verification_activity")
FORMAL_KEYS=("inputs","sessions","history_only","model_check_activity")
FORMAL=re.compile(r"\b(?:TLA\+(?=\W|$)|TLC(?: model checker)?|PlusCal|Apalache|formal (?:verification|methods|specification|proof|model)|model.check(?:ing|er)|temporal logic|safety propert(?:y|ies)|liveness propert(?:y|ies)|SMT solver|Z3 solver|Dafny|Coq|Lean theorem|bounded model checking|proof obligation|counterexample trace|state.space exploration)(?=\W|$)",re.I)
FORMAL_TOOL=re.compile(r"\b(?:tlc2\.TLC|tla2tools|apalache|model.check(?:ing|er)|z3|dafny|coqc|lean --run)\b",re.I)
VERIFY_TOOL=re.compile(r"\b(?:pytest|unittest|go test|cargo test|npm test|pnpm test|make test|ctest|benchmark|ablation|verify|eval(?:uate|s)?|validation)\b",re.I)
ARCH=re.compile(r"\b(?:architecture|trade.off|protocol|interface|schema|design decision|we should (?:use|prefer|separate)|instead use)\b",re.I)
APPROVAL=re.compile(r"^(?:yes|yep|yeah|ok(?:ay)?|sure|agreed|approved|go ahead|do it|continue|proceed|sounds good|please do|keep going|done)[\s.!?]*$",re.I)
QUESTION=re.compile(r"^(?:what|why|how|who|where|when|which|can you explain|does|is|are)\b",re.I)

class EmbedClient:
    def __init__(self,python):
        env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false"}
        self.child=subprocess.Popen([os.path.expanduser(python),"-m","atif_analytics.semantic_worker"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=env)
        if json.loads(self.child.stdout.readline()).get("ready") is not True:raise RuntimeError("local model unavailable")
    def scores(self,texts):
        if not texts:return []
        out=[]
        for i in range(0,len(texts),192):
            chunk=[t[:1200]+(" "+t[-500:] if len(t)>1700 else "") for t in texts[i:i+192]]
            self.child.stdin.write(json.dumps(chunk)+"\n");self.child.stdin.flush()
            res=json.loads(self.child.stdout.readline())
            if not isinstance(res,list) or len(res)!=len(chunk):raise RuntimeError("local embedding failed")
            out.extend(res)
        return out
    def close(self):
        self.child.stdin.close()
        self.child.wait(timeout=20)

def confident(score,minimum=.49,margin=.025):
    return score[1]>=minimum and score[2]>=margin

def resolve_topics(texts,scores):
    labels=[];kinds=[]
    for text,score in zip(texts,scores):
        base=topic(text); sem=score["topic"]
        if base not in ("unknown","mixed"):label=base;kind="direct"
        elif len(text.split())>=4 and confident(sem,.49,.022) and sem[0]!="other":
            label=sem[0];kind="direct"
        elif base=="mixed":label="mixed";kind="mixed"
        else:label="unknown";kind="unresolved"
        labels.append(label);kinds.append(kind)
    original=labels.copy()
    all_known=Counter(x for x in original if x not in ("unknown","mixed"))
    for i,label in enumerate(original):
        if label!="unknown":continue
        nwords=len(texts[i].split())
        prev=next(((original[j],i-j) for j in range(i-1,max(-1,i-9),-1) if original[j] not in ("unknown","mixed")),None)
        nxt=next(((original[j],j-i) for j in range(i+1,min(len(original),i+9)) if original[j] not in ("unknown","mixed")),None)
        near=Counter(x for x in original[max(0,i-12):i+13] if x not in ("unknown","mixed"))
        ranked=near.most_common()
        # A brief follow-up usually refers to the prior turn. Favor same-topic
        # surrounding evidence; otherwise accept an immediate prior topic for
        # terse references only. A distant mixed session remains unresolved.
        chosen=None
        if nwords<=25 and prev and nxt and prev[0]==nxt[0]:chosen=prev[0]
        elif nwords<=9 and prev and prev[1]<=3:chosen=prev[0]
        elif nwords<=20 and ranked and ranked[0][1]>=2 and ranked[0][1]/sum(near.values())>=.60:chosen=ranked[0][0]
        elif nwords<=6 and not prev and nxt and nxt[1]<=2:chosen=nxt[0]
        elif nwords<=15 and all_known:
            top,n=all_known.most_common(1)[0]
            if n>=4 and n/sum(all_known.values())>=.65:chosen=top
        if chosen:labels[i]=chosen;kinds[i]="context"
    return labels,kinds

def intent(text,score):
    if APPROVAL.fullmatch(text.strip()):return "approval"
    if CONTROL.search(text):return "experimental_design"
    if HYPOTHESIS.search(text):return "hypothesis"
    if CORRECT.search(text):return "correction"
    if EVIDENCE.search(text):return "experimental_design"
    if ARCH.search(text):return "architecture"
    if DIRECTION.search(text):return "implementation"
    if QUESTION.search(text):return "question"
    if len(text.split())>=4 and confident(score,.51,.032):return score[0]
    return "other"

def outcome(steps):
    agent=[s for s in steps if isinstance(s,dict) and s.get("source")=="agent"]
    calls=[c for s in agent for c in (s.get("tool_calls") or [])] 
    observed=any(bool(s.get("observation")) for s in agent)
    if calls or observed:
        # A tool invocation with verification-related vocabulary is a signal
        # of attempted validation, not a verdict or passing test.
        verify=any(VERIFY_TOOL.search(json.dumps(c,default=str)[:8000]) for c in calls)
        return "tool_activity",bool(verify)
    return ("response_only" if agent else "no_response"),False

def analyze_run(obj,harness,embed):
    sid=obj.get("trajectory_id") or obj.get("session_id")
    if not sid or harness not in HARNESSES:raise ValueError("invalid trajectory")
    steps=obj["steps"]; indexed=[(i,t) for i,s in enumerate(steps) if isinstance(s,dict) and (t:=human_text(s))]
    if not indexed:return None
    texts=[t for _,t in indexed]; scores=embed.scores(texts)
    labels,kinds=resolve_topics(texts,scores)
    intents=[intent(t,s["intent"]) for t,s in zip(texts,scores)]
    formal=Counter({k:0 for k in FORMAL_KEYS})
    follow=Counter({k:0 for k in FOLLOW})
    by_intent={k:Counter({q:0 for q in FOLLOW}) for k in INTERVENTIONS}
    for j,((i,text),kind) in enumerate(zip(indexed,intents)):
        end=indexed[j+1][0] if j+1<len(indexed) else len(steps)
        if FORMAL.search(text):
            formal["inputs"]+=1
            formal["sessions"]=1
            if harness=="Claude History":formal["history_only"]+=1
            else:
                calls=[c for st in steps[i+1:end] if isinstance(st,dict) and st.get("source")=="agent" for c in (st.get("tool_calls") or [])]
                if any(FORMAL_TOOL.search(json.dumps(c,default=str)[:8000]) for c in calls):formal["model_check_activity"]+=1
        if kind not in INTERVENTIONS:continue
        o,ver=("history_only",False) if harness=="Claude History" else outcome(steps[i+1:end])
        follow[o]+=1;by_intent[kind][o]+=1
        if ver:follow["verification_activity"]+=1;by_intent[kind]["verification_activity"]+=1
    key=hashlib.sha256((("Claude" if harness=="Claude History" else harness)+"\0"+str(sid)).encode()).hexdigest()
    return {"id":key,"harness":harness,"inputs":len(texts),"topics":dict(Counter(labels)),"resolution":dict(Counter(kinds)),"intents":dict(Counter(intents)),"followthrough":dict(follow),"formal":dict(formal),"by_intent":{k:dict(v) for k,v in by_intent.items()}}

def aggregate_semantic(records,coverage):
    dedup={}
    for r in records:
        if not r:continue
        old=dedup.get(r["id"])
        rank=lambda x:(x["harness"]!="Claude History",x["inputs"])
        if old is None or rank(r)>rank(old):dedup[r["id"]]=r
    rows=list(dedup.values()); counts=Counter(); sess=Counter()
    for r in rows:counts[r["harness"]]+=r["inputs"];sess[r["harness"]]+=1
    def sumfield(field,keys):return {k:sum(r[field].get(k,0) for r in rows) for k in keys}
    s={"schema":"atif-analytics/semantic-v1","classifier":CLASSIFIER,"generated_at":datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00","Z"),"inputs":sum(counts.values()),"sessions":len(rows),"topics":sumfield("topics",TOPICS),"resolution":sumfield("resolution",RESOLUTION),"intents":sumfield("intents",INTENTS),"followthrough":sumfield("followthrough",FOLLOW),"formal":sumfield("formal",FORMAL_KEYS),"by_intent":{k:{q:sum(r["by_intent"][k].get(q,0) for r in rows) for q in FOLLOW} for k in INTERVENTIONS},"sources":[{"harness":h,"inputs":counts[h],"sessions":sess[h]} for h in HARNESSES if h in counts],"coverage":{k:int(coverage.get(k,0)) for k in ("discovered","processed","failed","skipped","pending")}}
    return validate_semantic(s)

def validate_semantic(s):
    def req(x):
        if not x:raise ValueError("invalid semantic aggregate")
    def count(x):return type(x) is int and x>=0
    def table(t,keys):req(type(t) is dict and set(t)==set(keys) and all(count(v) for v in t.values()))
    req(type(s) is dict and set(s)=={"schema","classifier","generated_at","inputs","sessions","topics","resolution","intents","followthrough","formal","by_intent","sources","coverage"})
    req(s["schema"]=="atif-analytics/semantic-v1" and s["classifier"]==CLASSIFIER)
    req(isinstance(s["generated_at"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",s["generated_at"]))
    req(count(s["inputs"]) and count(s["sessions"]) and s["sessions"]<=s["inputs"])
    for k,ks in (("topics",TOPICS),("resolution",RESOLUTION),("intents",INTENTS)):
        table(s[k],ks);req(sum(s[k].values())==s["inputs"])
    table(s["formal"],FORMAL_KEYS)
    req(s["formal"]["inputs"]<=s["inputs"] and s["formal"]["sessions"]<=min(s["formal"]["inputs"],s["sessions"]) and s["formal"]["history_only"]+s["formal"]["model_check_activity"]<=s["formal"]["inputs"])
    table(s["followthrough"],FOLLOW)
    req(set(s["by_intent"])==set(INTERVENTIONS))
    for k in INTERVENTIONS:
        t=s["by_intent"][k];table(t,FOLLOW)
        req(sum(t[q] for q in FOLLOW[:-1])==s["intents"][k] and t["verification_activity"]<=t["tool_activity"])
    req(all(sum(s["by_intent"][k][q] for k in INTERVENTIONS)==s["followthrough"][q] for q in FOLLOW))
    req(isinstance(s["sources"],list) and all(set(r)=={"harness","inputs","sessions"} and r["harness"] in HARNESSES and count(r["inputs"]) and count(r["sessions"]) for r in s["sources"]))
    req(len({r["harness"] for r in s["sources"]})==len(s["sources"]) and sum(r["inputs"] for r in s["sources"])==s["inputs"] and sum(r["sessions"] for r in s["sources"])==s["sessions"])
    table(s["coverage"],("discovered","processed","failed","skipped","pending"))
    req(sum(s["coverage"][k] for k in ("processed","failed","skipped","pending"))==s["coverage"]["discovered"])
    return s
