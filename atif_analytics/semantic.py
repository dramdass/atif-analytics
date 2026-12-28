"""Local semantic topic and contribution analysis over normalized ATIF.

No embeddings or messages are persisted. Only closed-enum aggregate counts leave
the collector. Follow-through is an observed event, not proof of causal value.
"""
import json,os,select,subprocess,hashlib,re,time
from collections import Counter
from datetime import datetime,timezone
from .core import CAPTURE_RANK,HARNESSES,SOURCE_HARNESSES,TOPICS,human_text,text_part,topic,CONTROL,HYPOTHESIS,CORRECT,EVIDENCE,DIRECTION,validate_trajectory_shape,pool_sources,capture_kind,harness_capture_kind

SCHEMA="atif-analytics/semantic-v3"
LEGACY_SCHEMA="atif-analytics/semantic-v2"
CROSS_ARTIFACT_POLICY="joint-v1"
MIN_COUNT=5
MIN_SESSIONS=5
CLASSIFIER="bge-small-en-v1.5-qwen4b-context-v7"
SEMANTIC_TOPICS=("inference","agents","world","cloud","writing","product","career","personal","mixed","coordination","unknown")
TOPIC_ANCHORS={
 "inference":["large language model inference serving GPU accelerator throughput and time to first token","model serving engine batching memory KV cache checkpoint cold start","benchmark capacity performance latency tokens per second model deployment"],
 "agents":["AI agent evaluation harness trajectory grading verifier tool calls and task success","LLM agents reinforcement learning finetuning post-training reasoning benchmark","coding agents agent orchestration workflows model judges and evaluation methodology"],
 "world":["world model memory state transitions planning and interactive prediction","game agent spatial reasoning hidden state ARC environment object permanence","episodic memory latent dynamics observation action world simulation"],
 "cloud":["cloud infrastructure Kubernetes Crossplane security networking identity control plane","distributed system reconciler API cloud service deployment and infrastructure","cybersecurity policy IAM role access control storage networking Kubernetes"],
 "writing":["writing and editing prose technical documents blog posts articles and papers","rewrite text improve grammar wording tone structure clarity and remove filler","draft email report design document presentation narrative and copy"],
 "product":["product strategy user problems features requirements roadmap and design","startup idea commercial product market positioning go to market customer adoption","product pricing consultancy business model prioritization product launch"],
 "career":["job applications resume CV cover letter recruiter hiring interview and career direction","professional portfolio personal website professional accomplishments engineering role","professional network employment compensation job search career development"],
 "personal":["personal life family gifts travel reservations restaurants hobbies and events","appointments personal calendar home errands personal expenses finance and holiday plans","poetry and leisure relationships shopping personal logistics and celebrations"],
 "coordination":["yes okay continue do it thanks","status update when will it finish is this done","general coordination acknowledgement scheduling a task proceeding with a choice"],
 "other":["unrelated standalone text with no clear subject","unclear or malformed reference without meaningful context","noninterpretable text or insufficient information"],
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
RESOLUTION=("direct","context","adjudicated","mixed","unresolved")
FOLLOW=("tool_activity","response_only","no_response","history_only","message_only","verification_activity")
ADDITIVE_FOLLOW=FOLLOW[:-1]
FORMAL_KEYS=("inputs","sessions","history_only","model_check_activity")
FORMAL=re.compile(r"\b(?:TLA\+(?=\W|$)|TLC(?: model checker)?|PlusCal|Apalache|formal (?:verification|methods|specification|proof|model)|model.check(?:ing|er)|temporal logic|safety propert(?:y|ies)|liveness propert(?:y|ies)|SMT solver|Z3 solver|Dafny|Coq|Lean theorem|bounded model checking|proof obligation|counterexample trace|state.space exploration)(?=\W|$)",re.I)
FORMAL_TOOL=re.compile(r"\b(?:tlc2\.TLC|tla2tools|apalache|model.check(?:ing|er)|z3|dafny|coqc|lean --run)\b",re.I)
VERIFY_TOOL=re.compile(r"\b(?:pytest|unittest|go test|cargo test|npm test|pnpm test|make test|ctest|benchmark|ablation|verify|eval(?:uate|s)?|validation)\b",re.I)
ARCH=re.compile(r"\b(?:architecture|trade.off|protocol|interface|schema|design decision|we should (?:use|prefer|separate)|instead use)\b",re.I)
APPROVAL=re.compile(r"^(?:yes|yep|yeah|ok(?:ay)?|sure|agreed|approved|go ahead|do it|continue|proceed|sounds good|please do|keep going|done)[\s.!?]*$",re.I)
COORDINATION=re.compile(r"^(?:thanks?(?: you)?|great|nice|cool|awesome|good|perfect|done\??|status\??|how(?: is| are) (?:it|things|you) going\??|how much longer\??|is (?:it|this|that) done\??|did you finish\??|are you done\??|wait|stop|go|continue|proceed|keep going|please continue|try again|ok(?:ay)? thanks)[\s.!?]*$",re.I)
PUBLIC_ALIASES={
 "inference":re.compile(r"\b(?:Modelplane|sglang|vllm|TensorRT.LLM|KV cache|B300|cold start|inference day)\b",re.I),
 "agents":re.compile(r"\b(?:OutcomeRouter|ATIF.evals|Open Harness Bench|AgentFleet|Harbor benchmark|Inspect eval|EGM|RLHF|LoRA|SFT|GRPO|post.training)\b",re.I),
 "world":re.compile(r"\b(?:BioBrain|ARC.AGI|world model|Spelke|active inference|hidden state|object permanence|sensorimotor)\b",re.I),
 "cloud":re.compile(r"\b(?:Crossplane|Tanzu|vSphere|AppDefense|Project Pacific|Kubernetes|eBPF|hypervisor|Cloudflare)\b",re.I),
 "writing":re.compile(r"\b(?:blog post|writing style|copyediting|prose|deslop|copy edit|draft email|rewrite the text|article draft)\b",re.I),
 "product":re.compile(r"\b(?:product strategy|product design|product requirements|PRD|MVP|launch strategy|roadmap|go.to.market|business model|product pricing|customer discovery|user research|startup|consultancy)\b",re.I),
 "career":re.compile(r"\b(?:resume|résumé|cover letter|LinkedIn|portfolio|recruiter|job application|hiring|career|interview preparation|job search)\b",re.I),
 "personal":re.compile(r"\b(?:birthday|reservation|travel itinerary|restaurant|dance lesson|flight ticket|passport appointment|vacation|gift|family|personal calendar|hotel stay)\b",re.I),
}
QUESTION=re.compile(r"^(?:what|why|how|who|where|when|which|can (?:you|u) explain|does|is|are|do (?:you|u) know)\b",re.I)
STATUS_REQUEST=re.compile(r"^(?:(?:ok(?:ay)?|hey)[, ]+)?(?:eta\b|status\b|update (?:me|us)\b|how.s (?:it|this|the|our|your|everything)\b|how (?:is|are) (?:it|this|things|we|you|the|our)\b|how much longer\b|(?:did|have) (?:you|u) finish\b|are (?:you|u|we) done\b)",re.I)
BRIEF_APPROVAL=re.compile(r"^(?:yes(?: please)?|y|yep|yeah|ok(?:ay)?(?: go| continue| sounds good)?|sure|agreed|approved|go(?: go)*|go ahead|go for it|do it|do that|continue(?: please)?|proceed|sounds good|please do|keep going|carry on|done|all good)[\s.!?]*$",re.I)
EXPLICIT_OTHER=re.compile(r"^(?:thanks?(?: you)?|thx|great|nice|cool|awesome|good|perfect|amazing|wow|lol|no|nah|hello|hey|hi|good (?:morning|evening)|ok(?:ay)? thanks)[\s.!?]*$",re.I)
PASTE_ONLY=re.compile(r"^\s*(?:\[Pasted text[^\]]+\]|<pasted_content[^>]*>\s*</pasted_content>)\s*$",re.I)
EXPLICIT_CONSTRAINT=re.compile(r"\b(?:dont|don.t|do not|shouldn.t|must not|not just|no longer|rather than|instead of|make sure|needs to be|need to (?:only|avoid|keep)|keep (?:it|the)|remove|replace|avoid|correct|missing|wrong|fix(?:up)?|fix up|less (?:prescriptive|verbose)|too (?:long|wordy|much|many))\b",re.I)
ARTIFACT_REQUEST=re.compile(r"^(?:(?:ok(?:ay)?|and|please|also|now)[, ]+)*(?:(?:can|could|would|will) (?:you|u|we)\s+)?(?:make|add|build|create|implement|run|deploy|file|open|copy|export|save|link|send|write|update|rewrite|install|push|commit|merge|refactor|patch|clean up|setup|set up|generate)\b",re.I)
SCOPE_REFINEMENT=re.compile(r"^(?:and|also|now)\s+(?:for|on|in|through|under|without|only|include)\b.{3,}",re.I)

def compile_private_aliases(mapping=None):
    """Literal local taxonomy hints; never serialize private aliases to public data."""
    if mapping is None:return {}
    if not isinstance(mapping,dict):raise ValueError("topic_aliases must be a mapping")
    out={}
    for label,names in mapping.items():
        if label not in SEMANTIC_TOPICS or label in ("unknown","mixed","coordination") or not isinstance(names,list) or any(not isinstance(n,str) or not 2<=len(n)<=100 or "\n" in n for n in names):
            raise ValueError("invalid private topic alias")
        if names:
            out[label]=re.compile(r"(?<!\w)(?:"+ "|".join(re.escape(n) for n in sorted(set(names))) + r")(?!\w)",re.I)
    return out

def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")

def _write_all(stream,data,timeout=120.0,*,deadline=None):
    if deadline is None:
        deadline=time.monotonic()+timeout
    fd=stream.fileno()
    os.set_blocking(fd,False)
    view=memoryview(data)
    while view:
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError("local worker request write timed out")
        _,writable,_=select.select([],[fd],[],remaining)
        if not writable:
            raise TimeoutError("local worker request write timed out")
        try:
            n=os.write(fd,view)
        except BlockingIOError:
            continue
        if not n:raise BrokenPipeError("local worker stdin closed")
        view=view[n:]

def _read_json_line(stream,buf,timeout,*,deadline=None,max_bytes:int=32*1024*1024):
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError("max_bytes must be positive")
    if deadline is None:
        deadline=time.monotonic()+timeout
    fd=stream.fileno()
    while True:
        nl=buf.find(b"\n")
        if nl!=-1:
            if nl>max_bytes:
                buf.clear()
                raise ValueError("local worker response exceeded byte limit")
            line=bytes(buf[:nl])
            del buf[:nl+1]
            return json.loads(line.decode("utf-8"),parse_constant=_reject_json_constant)
        if len(buf)>max_bytes:
            buf.clear()
            raise ValueError("local worker response exceeded byte limit")
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError("local worker response timed out")
        ready,_,_=select.select([fd],[],[],remaining)
        if not ready:
            raise TimeoutError("local worker response timed out")
        try:
            chunk=os.read(fd,min(65536,max_bytes-len(buf)+1))
        except BlockingIOError:
            continue
        if not chunk:
            if buf:
                if len(buf)>max_bytes:
                    buf.clear()
                    raise ValueError("local worker response exceeded byte limit")
                line=bytes(buf)
                buf.clear()
                return json.loads(line.decode("utf-8"),parse_constant=_reject_json_constant)
            raise EOFError("local worker exited unexpectedly")
        buf.extend(chunk)

def _close_child(child,timeout=20,term_timeout=5):
    if child is None:return
    try:
        if child.stdin and not child.stdin.closed:
            child.stdin.close()
    except OSError:
        pass
    try:
        if child.poll() is None:
            child.wait(timeout=timeout)
    except (OSError,subprocess.TimeoutExpired):
        try:
            child.terminate()
            child.wait(timeout=term_timeout)
        except (OSError,subprocess.TimeoutExpired):
            try:
                child.kill()
                child.wait(timeout=term_timeout)
            except (OSError,subprocess.TimeoutExpired):
                pass
    finally:
        for stream in (child.stdin,child.stdout,child.stderr):
            if stream is not None and not stream.closed:
                try:stream.close()
                except OSError:pass

class EmbedClient:
    def __init__(self,python,*,timeout=120.0,startup_timeout=120.0):
        self.timeout=timeout
        self._buf=bytearray()
        self._req_id=0
        self._closed=False
        env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false"}
        self.child=subprocess.Popen([os.path.expanduser(python),"-m","atif_analytics.semantic_worker"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0,env=env)
        try:
            ready=_read_json_line(self.child.stdout,self._buf,startup_timeout)
            if not isinstance(ready,dict) or ready.get("ready") is not True:
                raise RuntimeError("local model unavailable")
        except BaseException:
            self.close(wait_timeout=0.1,term_timeout=min(2.0,max(0.2,startup_timeout)))
            raise
    @property
    def alive(self):
        return not self._closed and self.child is not None and self.child.poll() is None
    def _abort(self):
        self.close(wait_timeout=0.1,term_timeout=min(2.0,max(0.2,self.timeout)))
    def scores(self,texts):
        if not texts:return []
        if not self.alive:
            self._abort()
            raise BrokenPipeError("local embedding worker is closed")
        out=[]
        for i in range(0,len(texts),192):
            chunk=[t[:1200]+(" "+t[-500:] if len(t)>1700 else "") for t in texts[i:i+192]]
            self._req_id+=1
            req_id=self._req_id
            deadline=time.monotonic()+self.timeout
            payload=(json.dumps({"req_id":req_id,"texts":chunk},allow_nan=False)+"\n").encode("utf-8")
            try:
                _write_all(self.child.stdin,payload,self.timeout,deadline=deadline)
                res=_read_json_line(self.child.stdout,self._buf,self.timeout,deadline=deadline)
            except (TimeoutError,EOFError,BrokenPipeError,OSError,ValueError):
                self._abort()
                raise
            if not isinstance(res,dict) or type(res.get("req_id")) is not int or res.get("req_id")!=req_id:
                self._abort()
                raise RuntimeError("local embedding IPC desynchronized")
            if "error" in res:
                raise RuntimeError("local embedding failed")
            batch=res.get("result")
            if not isinstance(batch,list) or len(batch)!=len(chunk):
                self._abort()
                raise RuntimeError("local embedding failed")
            out.extend(batch)
        return out
    def close(self,*,wait_timeout=20,term_timeout=5):
        self._closed=True
        self._buf.clear()
        _close_child(self.child,timeout=wait_timeout,term_timeout=term_timeout)

class ResidualClient:
    def __init__(self,python,model_path,*,timeout=300.0,startup_timeout=120.0):
        self.timeout=timeout
        self._buf=bytearray()
        self._req_id=0
        self._closed=False
        env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false"}
        self.child=subprocess.Popen([os.path.expanduser(python),"-m","atif_analytics.residual_worker",os.path.expanduser(model_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0,env=env)
        try:
            ready=_read_json_line(self.child.stdout,self._buf,startup_timeout)
            if not isinstance(ready,dict) or ready.get("ready") is not True:
                raise RuntimeError("local residual model unavailable")
        except BaseException:
            self.close(wait_timeout=0.1,term_timeout=min(2.0,max(0.2,startup_timeout)))
            raise
    @property
    def alive(self):
        return not self._closed and self.child is not None and self.child.poll() is None
    def _abort(self):
        self.close(wait_timeout=0.1,term_timeout=min(2.0,max(0.2,self.timeout)))
    def classify(self,texts):
        if not texts:return []
        if not self.alive:
            self._abort()
            raise BrokenPipeError("local residual worker is closed")
        out=[]
        for i in range(0,len(texts),64):
            chunk=texts[i:i+64]
            self._req_id+=1
            req_id=self._req_id
            deadline=time.monotonic()+self.timeout
            payload=(json.dumps({"req_id":req_id,"texts":chunk},allow_nan=False)+"\n").encode("utf-8")
            try:
                _write_all(self.child.stdin,payload,self.timeout,deadline=deadline)
                res=_read_json_line(self.child.stdout,self._buf,self.timeout,deadline=deadline)
            except (TimeoutError,EOFError,BrokenPipeError,OSError,ValueError):
                self._abort()
                raise
            if not isinstance(res,dict) or type(res.get("req_id")) is not int or res.get("req_id")!=req_id:
                self._abort()
                raise RuntimeError("local residual IPC desynchronized")
            if "error" in res:
                raise RuntimeError("local adjudication failed")
            result=res.get("result")
            if not isinstance(result,list) or len(result)!=len(chunk) or not all(x in SEMANTIC_TOPICS for x in result):
                self._abort()
                raise RuntimeError("local adjudication failed")
            out.extend(result)
        return out
    def close(self,*,wait_timeout=20,term_timeout=5):
        self._closed=True
        self._buf.clear()
        _close_child(self.child,timeout=wait_timeout,term_timeout=term_timeout)

def confident(score,minimum=.49,margin=.025):
    return score[1]>=minimum and score[2]>=margin

def resolve_topics(texts,scores,embed=None,agent_context=None,residual=None,private_aliases=None):
    labels=[];kinds=[]
    meaningful=set(SEMANTIC_TOPICS)-{"unknown","mixed","coordination"}
    agent_context=agent_context or [""]*len(texts)
    for text,score in zip(texts,scores):
        base=topic(text); sem=score["topic"]
        aliases=sorted({k for source in (PUBLIC_ALIASES,private_aliases or {}) for k,p in source.items() if p.search(text)})
        if base=="writing":
            personal_axes=[x for x in aliases if x in ("writing","product","career","personal")]
            if len(personal_axes)==1:label=personal_axes[0];kind="direct"
            elif len(personal_axes)>1 and (sem[0] not in personal_axes or not confident(sem,.49,.022)):label="mixed";kind="mixed"
            elif sem[0] in ("writing","product","career","personal") and confident(sem,.49,.018):label=sem[0];kind="direct"
            else:label="unknown";kind="unresolved"
        elif base not in ("unknown","mixed"):label=base;kind="direct"
        elif len(aliases)==1:label=aliases[0];kind="direct"
        elif len(text.split())>=4 and confident(sem,.49,.022) and sem[0] in meaningful:
            label=sem[0];kind="direct"
        elif base=="mixed" or len(aliases)>1:label="mixed";kind="mixed"
        else:label="unknown";kind="unresolved"
        labels.append(label);kinds.append(kind)
    original=labels.copy()
    all_known=Counter(x for x in original if x in meaningful)
    unresolved=[i for i,x in enumerate(original) if x=="unknown"]
    contextual={}
    # Context text is transient. Include only nearby human text and prior agent
    # prose, never tool arguments, observations, or raw source metadata.
    if embed and unresolved:
        queries=[]
        for i in unresolved:
            near=[j for j in range(max(0,i-12),min(len(texts),i+7)) if j!=i and original[j] in meaningful]
            near.sort(key=lambda j:(abs(j-i),j>i))
            chosen=near[:3]
            if not chosen:
                chosen=[j for j in range(max(0,i-2),min(len(texts),i+2)) if j!=i]
            context=" ".join(texts[j][:240] for j in chosen)
            queries.append(texts[i][:650]+" "+agent_context[i][:500]+" "+context)
        contextual=dict(zip(unresolved,embed.scores(queries)))
    for i in unresolved:
        nwords=len(texts[i].split())
        explicit_coord=bool(BRIEF_APPROVAL.fullmatch(texts[i].strip()) or COORDINATION.fullmatch(texts[i].strip()) or EXPLICIT_OTHER.fullmatch(texts[i].strip()) or STATUS_REQUEST.search(texts[i].strip()))
        prev=next(((original[j],i-j) for j in range(i-1,max(-1,i-21),-1) if original[j] in meaningful),None)
        nxt=next(((original[j],j-i) for j in range(i+1,min(len(original),i+21)) if original[j] in meaningful),None)
        near=Counter(x for x in original[max(0,i-20):i+21] if x in meaningful)
        ranked=near.most_common(); local_count=sum(near.values())
        local_top=ranked[0] if ranked else (None,0)
        session_rank=all_known.most_common(); session_total=sum(all_known.values())
        top,ns=session_rank[0] if session_rank else (None,0)
        ctx=contextual.get(i,{}).get("topic",["other",0,0])
        sem=scores[i]["topic"]
        chosen=None
        # The contextual model is supported by surrounding direct evidence or
        # actual earlier agent prose before resolving longer, ambiguous inputs.
        if ctx[0] in meaningful and confident(ctx,.50,.022):
            if ctx[0] in near or (agent_context[i] and len(agent_context[i].split())>=8) or (len(texts)==1 and not agent_context[i] and ctx[0]==sem[0] and confident(sem,.50,.025)):
                chosen=ctx[0]
        if not chosen and nwords<=65 and prev and nxt and prev[0]==nxt[0]:chosen=prev[0]
        if not chosen and nwords<=18 and prev and prev[1]<=7:chosen=prev[0]
        if not chosen and nwords<=55 and local_count>=2 and local_top[1]/local_count>=.55:chosen=local_top[0]
        if not chosen and nwords<=14 and nxt and nxt[1]<=5:chosen=nxt[0]
        if not chosen and nwords<=45 and session_total>=3 and ns/session_total>=.54:chosen=top
        if not chosen and nwords<=35 and len(session_rank)>=2:
            second,n2=session_rank[1]
            if ns>=2 and n2>=2 and (ns+n2)/session_total>=.75:
                # This is an interdisciplinary session attribution, not a
                # claim about the content of the isolated follow-up.
                chosen="mixed"
        if not chosen and ctx[0] in meaningful and confident(ctx,.48,.015) and (ctx[0]==sem[0] or ctx[0] in all_known):
            chosen=ctx[0]
        if chosen:labels[i]=chosen;kinds[i]="context"
        elif explicit_coord or (nwords<=10 and sem[0]=="coordination" and confident(sem,.58,.06)):
            labels[i]="coordination";kinds[i]="direct"
    remaining=[i for i,x in enumerate(labels) if x=="unknown"]
    if residual and remaining:
        records=[]
        for i in remaining:
            prior=" ".join(texts[j][:350] for j in range(max(0,i-3),i))
            after=" ".join(texts[j][:240] for j in range(i+1,min(len(texts),i+3)))
            text=texts[i]
            focus=text[:1700]+(" "+text[-700:] if len(text)>2400 else "")
            records.append("Current human input: "+focus+"\nEarlier human inputs: "+prior+"\nPrevious agent prose: "+agent_context[i][:700]+"\nLater human inputs: "+after)
        for i,label in zip(remaining,residual.classify(records)):
            if label!="unknown":labels[i]=label;kinds[i]="adjudicated"
    return labels,kinds

def intent_move(text,score):
    """Separate explicit procedural/other input from an honest abstention.

    The legacy semantic-v2 aggregate still maps unknown to "other"; the flow
    snapshot exposes why. Do not infer intent from adjacent topic labels.
    """
    text=text.strip()
    if PASTE_ONLY.fullmatch(text) or text.startswith(("/","!","<send_user_message_question_reply>")):return "unknown"
    if BRIEF_APPROVAL.fullmatch(text):return "approval"
    if EXPLICIT_OTHER.fullmatch(text):return "other"
    if STATUS_REQUEST.search(text):return "question"
    if CONTROL.search(text):return "experimental_design"
    if HYPOTHESIS.search(text):return "hypothesis"
    if CORRECT.search(text) or EXPLICIT_CONSTRAINT.search(text) or SCOPE_REFINEMENT.search(text):return "correction"
    if EVIDENCE.search(text):return "experimental_design"
    if ARCH.search(text):return "architecture"
    if DIRECTION.search(text) or ARTIFACT_REQUEST.search(text):return "implementation"
    if QUESTION.search(text):return "question"
    if len(text.split())>=4 and confident(score,.51,.032) and score[0] in INTENTS and score[0]!="other":return score[0]
    return "unknown"

def intent(text,score):
    move=intent_move(text,score)
    return "other" if move=="unknown" else move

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

def interaction_windows(obj,capture,indices):
    """Use shared ATIF-evals windows; preserve standalone direct ATIF support."""
    try:
        from atif_evals.interaction import iter_windows
    except ImportError:
        # The v0.1.1 converter may remain installed. Keep the same exclusive
        # states and bounds; use shared implementation when available.
        from types import SimpleNamespace
        steps=obj["steps"]
        for ordinal,i in enumerate(indices):
            end=indices[ordinal+1] if ordinal+1<len(indices) else len(steps)
            if capture!="full":action="not_observable"
            else:
                o,ver=outcome(steps[i+1:end]);action="verification_like" if ver else o
            yield SimpleNamespace(ordinal=ordinal,step_index=i,end_index=end,next_step_index=indices[ordinal+1] if ordinal+1<len(indices) else None,capture=capture,action=action)
    else:
        yield from iter_windows(obj,capture=capture,user_step_indices=indices)

def analyze_run(obj,harness,embed,residual=None,detail_sink=None,private_aliases=None):
    validate_trajectory_shape(obj)
    sid=obj.get("trajectory_id") or obj.get("session_id")
    if not sid or harness not in HARNESSES:raise ValueError("invalid trajectory")
    steps=obj["steps"]; indexed=[(i,t) for i,s in enumerate(steps) if isinstance(s,dict) and (t:=human_text(s))]
    if not indexed:return None
    texts=[t for _,t in indexed]; scores=embed.scores(texts)
    agent_context=[]
    for j,(i,_) in enumerate(indexed):
        previous=indexed[j-1][0] if j else -1
        messages=[text_part(st.get("message")) for st in steps[previous+1:i] if isinstance(st,dict) and st.get("source")=="agent"]
        agent_context.append(" ".join(x for x in messages if x)[-1400:])
    labels,kinds=resolve_topics(texts,scores,embed,agent_context,residual,private_aliases)
    moves=[intent_move(t,s["intent"]) for t,s in zip(texts,scores)]
    intents=["other" if m=="unknown" else m for m in moves]
    kind_of_capture=capture_kind(obj,harness)
    windows=list(interaction_windows(obj,kind_of_capture,[i for i,_ in indexed]))
    from .flow import record_paths
    flow=record_paths(kind_of_capture,moves,[w.action for w in windows])
    if detail_sink is not None:
        detail_sink.extend({"ordinal":j,"step_index":i,"topic":label,"resolution":kind,"intent":moves[j]}
                           for j,((i,_),label,kind) in enumerate(zip(indexed,labels,kinds)))
    formal=Counter({k:0 for k in FORMAL_KEYS})
    follow=Counter({k:0 for k in FOLLOW})
    by_intent={k:Counter({q:0 for q in FOLLOW}) for k in INTERVENTIONS}
    for j,((i,text),kind,w) in enumerate(zip(indexed,intents,windows)):
        end=w.end_index
        if FORMAL.search(text):
            formal["inputs"]+=1
            formal["sessions"]=1
            if kind_of_capture=="history_only":formal["history_only"]+=1
            elif kind_of_capture=="full":
                calls=[c for st in steps[i+1:end] if isinstance(st,dict) and st.get("source")=="agent" for c in (st.get("tool_calls") or [])]
                if any(FORMAL_TOOL.search(json.dumps(c,default=str)[:8000]) for c in calls):formal["model_check_activity"]+=1
        if kind not in INTERVENTIONS:continue
        ver=w.action=="verification_like"
        o=kind_of_capture if w.action=="not_observable" else "tool_activity" if ver else w.action
        follow[o]+=1;by_intent[kind][o]+=1
        if ver:follow["verification_activity"]+=1;by_intent[kind]["verification_activity"]+=1
    key=hashlib.sha256((("Claude" if harness=="Claude History" else harness)+"\0"+str(sid)).encode()).hexdigest()
    return {"id":key,"harness":harness,"inputs":len(texts),"turn_index":[{"topic":label,"resolution":kind,"intent":m} for label,kind,m in zip(labels,kinds,moves)],"topics":dict(Counter(labels)),"resolution":dict(Counter(kinds)),"intents":dict(Counter(intents)),"followthrough":dict(follow),"formal":dict(formal),"by_intent":{k:dict(v) for k,v in by_intent.items()},"capture":kind_of_capture,"flow":flow}

def migrate_capture_contract(record):
    """Upgrade v1 aggregate-cache records without changing any topic predictions."""
    if "message_only" not in record["followthrough"]:
        for counts in [record["followthrough"],*record["by_intent"].values()]:
            counts["message_only"]=0
            if record["harness"]=="Antigravity":
                counts["message_only"]=sum(counts[k] for k in ("tool_activity","response_only","no_response"))
                for key in ("tool_activity","response_only","no_response","verification_activity"):
                    counts[key]=0
    return record

def dedup_semantic(records):
    """Choose one record per shared identity, independent of source list order."""
    dedup={}
    def rank(x):
        capture=x.get("capture") or harness_capture_kind(x["harness"])
        return (CAPTURE_RANK[capture],x["inputs"],bool(x.get("flow")),hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest())
    for r in records:
        if not r:continue
        r=migrate_capture_contract(r)
        old=dedup.get(r["id"])
        if old is None or rank(r)>rank(old):dedup[r["id"]]=r
    return [dedup[k] for k in sorted(dedup)]

STRATA=(("full","verification_like"),("full","tool_activity"),("full","response_only"),("full","no_response"),("history_only","not_observable"),("message_only","not_observable"))
STRATUM_COLUMN=("tool_activity","tool_activity","response_only","no_response","history_only","message_only")

def _bounded_small_cells(st_count,withheld,k):
    """Return withheld strata whose published totals still bound them to 1..k-1.

    Disclosed cells are subtracted from the published row and column totals.
    Each difference between a set of rows and a set of columns then relates
    the remaining cells; bounds are tightened over all of them.
    """
    rows=range(len(INTERVENTIONS));cols=range(len(STRATA))
    count={(r,c):st_count[(INTERVENTIONS[r],*STRATA[c])] for r in rows for c in cols}
    hidden={(r,c) for r,c in count if (INTERVENTIONS[r],"verification_activity" if c<2 else STRATUM_COLUMN[c]) in withheld}
    if not hidden:return []
    low={x:0 for x in hidden};high={x:sum(count[y] for y in hidden) for x in hidden}
    # A disclosed tool total fixes the sum of its two hidden parts.
    pairs=[{(r,0),(r,1)} for r,intent in enumerate(INTERVENTIONS) if (r,0) in hidden and (intent,"tool_activity") not in withheld]
    groups={(frozenset(p),frozenset()) for p in pairs}
    for chosen_rows in range(1<<len(rows)):
        for chosen_cols in range(1<<len(cols)):
            plus={x for x in hidden if chosen_rows>>x[0]&1 and not chosen_cols>>x[1]&1}
            minus={x for x in hidden if not chosen_rows>>x[0]&1 and chosen_cols>>x[1]&1}
            for pair in pairs:
                if pair<=plus:plus-=pair
                if pair<=minus:minus-=pair
            if plus or minus:groups.add((frozenset(plus),frozenset(minus)))
    # Each equation is (added cells, subtracted cells, known difference).
    equations=[(p,m,sum(count[x] for x in p)-sum(count[x] for x in m)) for p,m in groups]
    moved=True
    while moved:
        moved=False
        for plus,minus,diff in equations:
            pl=sum(low[x] for x in plus);ph=sum(high[x] for x in plus)
            ml=sum(low[x] for x in minus);mh=sum(high[x] for x in minus)
            for cells,own_low,own_high,least,most in ((plus,pl,ph,diff+ml,diff+mh),(minus,ml,mh,pl-diff,ph-diff)):
                for x in cells:
                    lo=least-(own_high-high[x]);hi=most-(own_low-low[x])
                    if lo>low[x] or hi<high[x]:
                        new_low=max(lo,low[x]);new_high=min(hi,high[x])
                        own_low+=new_low-low[x];own_high+=new_high-high[x]
                        low[x],high[x]=new_low,new_high;moved=True
    return [(INTERVENTIONS[r],STRATUM_COLUMN[c]) for r,c in sorted(hidden) if low[(r,c)]>0 and high[(r,c)]<k]


def _joint_suppress_by_intent(rows,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    """Joint 2D + flow-aligned k-anonymity suppression for semantic-v3 by_intent.

    Computes the fixed point of:
    - primary count (<min_count) and distinct-session (<min_sessions) thresholds,
    - tool_activity / verification_activity / other_tool coupling,
    - 2D row and column complementary suppression (residuals >= min_count and
      >= min_sessions, and >= 2 suppressed cells whenever a disclosed row/column
      has positive residual so linear subtraction cannot recover a single hidden cell),
    - interval bounds, so no withheld cell is provably between 1 and min_count-1
      whenever another neighbouring cell can still be withheld,
    - flow-v1 observable/unobservable/total pool complementary suppression so
      semantic-v3 and flow-v1 suppress the exact same set of strata.
    """
    raw={}
    sess={}
    st_count={}
    st_sess={}
    for intent in INTERVENTIONS:
        for col in FOLLOW:
            raw[(intent,col)]=0
            sess[(intent,col)]=set()
        for cap,act in (
            ("full","verification_like"),
            ("full","tool_activity"),
            ("full","response_only"),
            ("full","no_response"),
            ("history_only","not_observable"),
            ("message_only","not_observable"),
        ):
            st_count[(intent,cap,act)]=0
            st_sess[(intent,cap,act)]=set()
    for r in rows:
        sid=r["id"]
        for intent in INTERVENTIONS:
            b=r["by_intent"][intent]
            for col in FOLLOW:
                v=b.get(col,0)
                if v:
                    raw[(intent,col)]+=v
                    sess[(intent,col)].add(sid)
            ver=b.get("verification_activity",0)
            ot=b.get("tool_activity",0)-ver
            resp=b.get("response_only",0)
            nr=b.get("no_response",0)
            hist=b.get("history_only",0)
            msg=b.get("message_only",0)
            for cap,act,v in (
                ("full","verification_like",ver),
                ("full","tool_activity",ot),
                ("full","response_only",resp),
                ("full","no_response",nr),
                ("history_only","not_observable",hist),
                ("message_only","not_observable",msg),
            ):
                if v:
                    st_count[(intent,cap,act)]+=v
                    st_sess[(intent,cap,act)].add(sid)

    def _is_small(cnt,sset):
        return cnt>0 and (cnt<min_count or len(sset)<min_sessions)

    col_to_stratum=(
        ("response_only","full","response_only"),
        ("no_response","full","no_response"),
        ("history_only","history_only","not_observable"),
        ("message_only","message_only","not_observable"),
    )
    sem_sup=set()
    flow_pool=set()

    # 1. Primary suppressions
    for intent in INTERVENTIONS:
        for col,_,_ in col_to_stratum:
            if _is_small(raw[(intent,col)],sess[(intent,col)]):
                sem_sup.add((intent,col))
        if _is_small(raw[(intent,"tool_activity")],sess[(intent,"tool_activity")]):
            sem_sup.add((intent,"tool_activity"))
            sem_sup.add((intent,"verification_activity"))
        elif (_is_small(raw[(intent,"verification_activity")],sess[(intent,"verification_activity")])
              or _is_small(st_count[(intent,"full","tool_activity")],st_sess[(intent,"full","tool_activity")])):
            sem_sup.add((intent,"verification_activity"))

    def _sync_coupling():
        added=False
        for intent in INTERVENTIONS:
            if (intent,"tool_activity") in sem_sup and (intent,"verification_activity") not in sem_sup:
                sem_sup.add((intent,"verification_activity"));added=True
            for col,cap,act in col_to_stratum:
                st=(intent,cap,act)
                if (intent,col) in sem_sup and st_count[st]>0 and st not in flow_pool:
                    flow_pool.add(st);added=True
                if st in flow_pool and (intent,col) not in sem_sup:
                    sem_sup.add((intent,col));added=True
            st_v=(intent,"full","verification_like")
            st_o=(intent,"full","tool_activity")
            if (intent,"verification_activity") in sem_sup or st_v in flow_pool or st_o in flow_pool:
                if (intent,"verification_activity") not in sem_sup:
                    sem_sup.add((intent,"verification_activity"));added=True
                if st_count[st_v]>0 and st_v not in flow_pool:
                    flow_pool.add(st_v);added=True
                if st_count[st_o]>0 and st_o not in flow_pool:
                    flow_pool.add(st_o);added=True
        return added

    # 2. Iterative 2D + cross-artifact flow fixed point
    obs_cols={"tool_activity","response_only","no_response"}
    row_total={intent:sum(raw[(intent,c)] for c in ADDITIVE_FOLLOW) for intent in INTERVENTIONS}
    col_total={col:sum(raw[(i,col)] for i in INTERVENTIONS) for col in FOLLOW}
    changed=True
    while changed:
        changed=_sync_coupling()
        # 2a. Row complementary suppression across the 5 additive columns
        for intent in INTERVENTIONS:
            sup_cols=[c for c in ADDITIVE_FOLLOW if (intent,c) in sem_sup]
            if not sup_cols:continue
            res_cnt=sum(raw[(intent,c)] for c in sup_cols)
            res_ss=set().union(*(sess[(intent,c)] for c in sup_cols))
            avail=[c for c in ADDITIVE_FOLLOW if (intent,c) not in sem_sup and raw[(intent,c)]>0]
            if avail and (res_cnt==0 or _is_small(res_cnt,res_ss) or len(sup_cols)<2):
                victim=min(avail,key=lambda c:(raw[(intent,c)],len(sess[(intent,c)]),c))
                sem_sup.add((intent,victim))
                changed=True
            elif res_cnt>0 and len(sup_cols)<2:
                zero_avail=[c for c in ADDITIVE_FOLLOW if (intent,c) not in sem_sup and col_total[c]>0]
                if zero_avail:
                    sup_is_obs=any(c in obs_cols for c in sup_cols)
                    victim=min(
                        zero_avail,
                        key=lambda c:(
                            not any((i,c) in sem_sup for i in INTERVENTIONS),
                            (c in obs_cols)!=sup_is_obs,
                            col_total[c],
                            c,
                        ),
                    )
                    sem_sup.add((intent,victim))
                    changed=True
        if _sync_coupling():changed=True

        # 2b. Column complementary suppression across all 6 columns
        for col in FOLLOW:
            sup_rows=[i for i in INTERVENTIONS if (i,col) in sem_sup]
            if not sup_rows:continue
            res_cnt=sum(raw[(i,col)] for i in sup_rows)
            res_ss=set().union(*(sess[(i,col)] for i in sup_rows))
            avail=[i for i in INTERVENTIONS if (i,col) not in sem_sup and raw[(i,col)]>0]
            if avail and (res_cnt==0 or _is_small(res_cnt,res_ss) or len(sup_rows)<2):
                victim=min(avail,key=lambda i:(raw[(i,col)],len(sess[(i,col)]),i))
                sem_sup.add((victim,col))
                changed=True
            elif res_cnt>0 and len(sup_rows)<2:
                zero_avail=[i for i in INTERVENTIONS if (i,col) not in sem_sup and row_total[i]>0]
                if zero_avail:
                    col_is_obs=(col in obs_cols or col=="verification_activity")
                    victim=min(
                        zero_avail,
                        key=lambda i:(
                            not any((i,c) in sem_sup for c in ADDITIVE_FOLLOW),
                            (sum(raw[(i,c)] for c in obs_cols)>0)!=col_is_obs,
                            raw[(i,"tool_activity")]==0 if col=="verification_activity" else False,
                            row_total[i],
                            i,
                        ),
                    )
                    sem_sup.add((victim,col))
                    if col=="verification_activity" and raw[(victim,"tool_activity")]==0:
                        sem_sup.add((victim,"tool_activity"))
                    changed=True
        # Virtual column other_tool = tool_activity - verification_activity
        sup_rows_ot=[i for i in INTERVENTIONS if (i,"verification_activity") in sem_sup]
        if sup_rows_ot:
            res_cnt=sum(st_count[(i,"full","tool_activity")] for i in sup_rows_ot)
            res_ss=set().union(*(st_sess[(i,"full","tool_activity")] for i in sup_rows_ot))
            avail=[i for i in INTERVENTIONS if (i,"verification_activity") not in sem_sup and st_count[(i,"full","tool_activity")]>0]
            if avail and (res_cnt==0 or _is_small(res_cnt,res_ss) or len(sup_rows_ot)<2):
                victim=min(avail,key=lambda i:(st_count[(i,"full","tool_activity")],len(st_sess[(i,"full","tool_activity")]),i))
                sem_sup.add((victim,"verification_activity"))
                changed=True
            elif res_cnt>0 and len(sup_rows_ot)<2:
                zero_avail=[i for i in INTERVENTIONS if (i,"verification_activity") not in sem_sup and row_total[i]>0]
                if zero_avail:
                    victim=min(
                        zero_avail,
                        key=lambda i:(
                            not any((i,c) in sem_sup for c in ADDITIVE_FOLLOW),
                            sum(raw[(i,c)] for c in obs_cols)==0,
                            raw[(i,"tool_activity")]==0,
                            row_total[i],
                            i,
                        ),
                    )
                    sem_sup.add((victim,"verification_activity"))
                    if raw[(victim,"tool_activity")]==0:
                        sem_sup.add((victim,"tool_activity"))
                    changed=True
        if _sync_coupling():changed=True

        # 2c. Flow-v1 observable / unobservable / total pool complementary suppression
        obs_sts=[st for st in flow_pool if st[1]=="full"]
        obs_cnt=sum(st_count[st] for st in obs_sts)
        obs_ss=set().union(*(st_sess[st] for st in obs_sts)) if obs_sts else set()
        unknown_obs_sts=[
            st for st in obs_sts
            if st[2] not in ("verification_like","tool_activity") or (st[0],"tool_activity") in sem_sup
        ]
        uobs_cnt=sum(st_count[st] for st in unknown_obs_sts)
        uobs_ss=set().union(*(st_sess[st] for st in unknown_obs_sts)) if unknown_obs_sts else set()
        if _is_small(obs_cnt,obs_ss) or _is_small(uobs_cnt,uobs_ss):
            cands=[st for st,cnt in st_count.items() if cnt>0 and st[1]=="full" and st not in flow_pool]
            if cands:
                victim=min(cands,key=lambda st:(st_count[st],st))
                flow_pool.add(victim)
                if _is_small(uobs_cnt,uobs_ss) and victim[2] in ("verification_like","tool_activity"):
                    sem_sup.add((victim[0],"tool_activity"))
                changed=True
                continue
            elif _is_small(uobs_cnt,uobs_ss):
                tool_cands=[i for i in INTERVENTIONS if (i,"tool_activity") not in sem_sup and raw[(i,"tool_activity")]>0]
                if tool_cands:
                    victim_i=min(tool_cands,key=lambda i:(raw[(i,"tool_activity")],len(sess[(i,"tool_activity")]),i))
                    sem_sup.add((victim_i,"tool_activity"))
                    changed=True
                    continue

        unobs_sts=[st for st in flow_pool if st[1]!="full"]
        unobs_cnt=sum(st_count[st] for st in unobs_sts)
        unobs_ss=set().union(*(st_sess[st] for st in unobs_sts)) if unobs_sts else set()
        if _is_small(unobs_cnt,unobs_ss):
            cands=[st for st,cnt in st_count.items() if cnt>0 and st[1]!="full" and st not in flow_pool]
            if cands:
                victim=min(cands,key=lambda st:(st_count[st],st))
                flow_pool.add(victim)
                changed=True
                continue

        tot_cnt=obs_cnt+unobs_cnt
        tot_ss=obs_ss|unobs_ss
        if _is_small(tot_cnt,tot_ss):
            cands=[st for st,cnt in st_count.items() if cnt>0 and st not in flow_pool]
            if cands:
                victim=min(cands,key=lambda st:(st_count[st],st))
                flow_pool.add(victim)
                changed=True
        if changed:continue

        # 2d. Withhold one more neighbour while published totals still bound a
        # withheld cell below the threshold.
        for intent,col in _bounded_small_cells(st_count,sem_sup,min_count):
            cands=[(i,c) for i in INTERVENTIONS for c in ADDITIVE_FOLLOW
                   if (i==intent)!=(c==col) and (i,c) not in sem_sup and row_total[i]>0 and col_total[c]>0]
            if cands:
                sem_sup.add(min(cands,key=lambda x:(raw[x]==0,raw[x],x)))
                changed=True
                break

    by_intent={
        intent:{
            col:(None if (intent,col) in sem_sup else raw[(intent,col)])
            for col in FOLLOW
        }
        for intent in INTERVENTIONS
    }
    return by_intent,flow_pool


def _suppress_formal(rows,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    f_inputs=sum(r["formal"].get("inputs",0) for r in rows)
    f_sessions=sum(r["formal"].get("sessions",0) for r in rows)
    f_hist=sum(r["formal"].get("history_only",0) for r in rows)
    f_mc=sum(r["formal"].get("model_check_activity",0) for r in rows)
    if f_inputs==0:
        return {"inputs":0,"sessions":0,"history_only":0,"model_check_activity":0}
    if f_inputs<min_count or f_sessions<min_sessions:
        return {"inputs":f_inputs,"sessions":f_sessions,"history_only":None,"model_check_activity":None}
    f_hist_sess={r["id"] for r in rows if r["formal"].get("history_only",0)>0}
    f_mc_sess={r["id"] for r in rows if r["formal"].get("model_check_activity",0)>0}
    hist_val=None if (f_hist>0 and (f_hist<min_count or len(f_hist_sess)<min_sessions)) else f_hist
    mc_val=None if (f_mc>0 and (f_mc<min_count or len(f_mc_sess)<min_sessions)) else f_mc
    while True:
        disclosed=(hist_val or 0)+(mc_val or 0)
        res=f_inputs-disclosed
        res_sess={
            r["id"] for r in rows
            if (r["formal"].get("inputs",0)
                -(r["formal"].get("history_only",0) if hist_val is not None else 0)
                -(r["formal"].get("model_check_activity",0) if mc_val is not None else 0))>0
        }
        if res==0 or (res>=min_count and len(res_sess)>=min_sessions):
            break
        cands=[]
        if hist_val is not None and hist_val>0:cands.append((hist_val,len(f_hist_sess),"history_only"))
        if mc_val is not None and mc_val>0:cands.append((mc_val,len(f_mc_sess),"model_check_activity"))
        if not cands:break
        _,_,victim=min(cands)
        if victim=="history_only":hist_val=None
        else:mc_val=None
    return {"inputs":f_inputs,"sessions":f_sessions,"history_only":hist_val,"model_check_activity":mc_val}


_pool_sources=pool_sources


def aggregate_semantic(records,coverage,*,min_count=MIN_COUNT,min_sessions=MIN_SESSIONS):
    if type(min_count) is not int or min_count<MIN_COUNT or type(min_sessions) is not int or min_sessions<MIN_SESSIONS:
        raise ValueError("min_count and min_sessions must be integers >= 5")
    rows=dedup_semantic(records); counts=Counter(); sess=Counter()
    for r in rows:counts[r["harness"]]+=r["inputs"];sess[r["harness"]]+=1
    def sumfield(field,keys):return {k:sum(r[field].get(k,0) for r in rows) for k in keys}
    by_intent,_=_joint_suppress_by_intent(rows,min_count=min_count,min_sessions=min_sessions)
    formal=_suppress_formal(rows,min_count=min_count,min_sessions=min_sessions)
    sources=_pool_sources(counts,sess,min_count=min_count,min_sessions=min_sessions)
    s={
        "schema":SCHEMA,
        "classifier":CLASSIFIER,
        "generated_at":datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00","Z"),
        "privacy":{"min_count":min_count,"min_sessions":min_sessions,"cross_artifact":CROSS_ARTIFACT_POLICY},
        "inputs":sum(counts.values()),
        "sessions":len(rows),
        "topics":sumfield("topics",SEMANTIC_TOPICS),
        "resolution":sumfield("resolution",RESOLUTION),
        "intents":sumfield("intents",INTENTS),
        "followthrough":sumfield("followthrough",FOLLOW),
        "formal":formal,
        "by_intent":by_intent,
        "sources":sources,
        "coverage":{k:int(coverage.get(k,0)) for k in ("discovered","processed","failed","skipped","pending")},
    }
    return validate_semantic(s)

def validate_semantic(s):
    def req(x):
        if not x:raise ValueError("invalid semantic aggregate")
    def count(x):return type(x) is int and x>=0
    def table(t,keys):req(type(t) is dict and set(t)==set(keys) and all(count(v) for v in t.values()))
    req(type(s) is dict and "schema" in s and s["schema"] in (LEGACY_SCHEMA,SCHEMA))
    is_v3=s["schema"]==SCHEMA
    base_keys={"schema","classifier","generated_at","inputs","sessions","topics","resolution","intents","followthrough","formal","by_intent","sources","coverage"}
    expected_keys=base_keys|{"privacy"} if is_v3 else base_keys
    req(set(s)==expected_keys)
    req(s["classifier"]==CLASSIFIER)
    req(isinstance(s["generated_at"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",s["generated_at"]))
    req(count(s["inputs"]) and count(s["sessions"]) and s["sessions"]<=s["inputs"])
    for k,ks in (("topics",SEMANTIC_TOPICS),("resolution",RESOLUTION),("intents",INTENTS)):
        table(s[k],ks);req(sum(s[k].values())==s["inputs"])
    req(s["topics"]["unknown"]==s["resolution"]["unresolved"])
    table(s["followthrough"],FOLLOW)
    req(set(s["by_intent"])==set(INTERVENTIONS))
    if not is_v3:
        table(s["formal"],FORMAL_KEYS)
        req(s["formal"]["inputs"]<=s["inputs"] and s["formal"]["sessions"]<=min(s["formal"]["inputs"],s["sessions"]) and s["formal"]["history_only"]+s["formal"]["model_check_activity"]<=s["formal"]["inputs"])
        for k in INTERVENTIONS:
            t=s["by_intent"][k];table(t,FOLLOW)
            req(sum(t[q] for q in FOLLOW[:-1])==s["intents"][k] and t["verification_activity"]<=t["tool_activity"])
        req(all(sum(s["by_intent"][k][q] for k in INTERVENTIONS)==s["followthrough"][q] for q in FOLLOW))
        req(isinstance(s["sources"],list) and all(set(r)=={"harness","inputs","sessions"} and r["harness"] in HARNESSES and count(r["inputs"]) and count(r["sessions"]) for r in s["sources"]))
        req(len({r["harness"] for r in s["sources"]})==len(s["sources"]) and sum(r["inputs"] for r in s["sources"])==s["inputs"] and sum(r["sessions"] for r in s["sources"])==s["sessions"])
    else:
        priv=s["privacy"]
        req(type(priv) is dict and set(priv)=={"min_count","min_sessions","cross_artifact"})
        min_c,min_s=priv["min_count"],priv["min_sessions"]
        req(type(min_c) is int and min_c>=MIN_COUNT and type(min_s) is int and min_s>=MIN_SESSIONS and priv["cross_artifact"]==CROSS_ARTIFACT_POLICY)
        req(s["followthrough"]["verification_activity"]<=s["followthrough"]["tool_activity"])
        req(sum(s["followthrough"][q] for q in ADDITIVE_FOLLOW)==sum(s["intents"][k] for k in INTERVENTIONS))
        # Formal table validation
        f=s["formal"]
        req(type(f) is dict and set(f)==set(FORMAL_KEYS))
        req(count(f["inputs"]) and count(f["sessions"]) and f["inputs"]<=s["inputs"] and f["sessions"]<=min(f["inputs"],s["sessions"]))
        f_hist,f_mc=f["history_only"],f["model_check_activity"]
        req(all(v is None or (count(v) and (v==0 or v>=min_c)) for v in (f_hist,f_mc)))
        if f["inputs"]==0:
            req(f_hist==0 and f_mc==0)
        elif (0<f["inputs"]<min_c) or (0<f["sessions"]<min_s):
            req(f_hist is None and f_mc is None)
        f_disclosed=(f_hist or 0)+(f_mc or 0)
        req(f_disclosed<=f["inputs"])
        f_res=f["inputs"]-f_disclosed
        if f_disclosed>0:
            req(f_res==0 or f_res>=min_c)
        # by_intent 2D validation
        active_cols=sum(1 for q in ADDITIVE_FOLLOW if s["followthrough"][q]>0)
        active_rows=sum(1 for k in INTERVENTIONS if s["intents"][k]>0)
        for k in INTERVENTIONS:
            t=s["by_intent"][k]
            req(type(t) is dict and set(t)==set(FOLLOW))
            req(all(v is None or (count(v) and (v==0 or v>=min_c)) for v in t.values()))
            if s["intents"][k]==0:
                req(all(v==0 for v in t.values()))
            if t["tool_activity"] is None:
                req(t["verification_activity"] is None)
            elif t["tool_activity"]==0:
                req(t["verification_activity"]==0)
            elif t["verification_activity"] is not None:
                req(t["verification_activity"]<=t["tool_activity"])
                ot=t["tool_activity"]-t["verification_activity"]
                req(ot==0 or ot>=min_c)
            null_add=sum(1 for q in ADDITIVE_FOLLOW if t[q] is None)
            disclosed=sum(t[q] for q in ADDITIVE_FOLLOW if t[q] is not None)
            row_res=s["intents"][k]-disclosed
            req(row_res>=0)
            if null_add==0:
                req(row_res==0)
            else:
                req(row_res==0 or row_res>=min_c or (disclosed==0 and s["intents"][k]<min_c))
                req(row_res==0 or active_cols<2 or null_add>=2)
        for q in FOLLOW:
            null_col=sum(1 for k in INTERVENTIONS if s["by_intent"][k][q] is None)
            disclosed=sum(s["by_intent"][k][q] for k in INTERVENTIONS if s["by_intent"][k][q] is not None)
            col_res=s["followthrough"][q]-disclosed
            req(col_res>=0)
            if s["followthrough"][q]==0 and q!="verification_activity":
                req(null_col==0)
            if null_col==0:
                req(col_res==0)
            else:
                req(col_res==0 or col_res>=min_c or (disclosed==0 and s["followthrough"][q]<min_c))
                req(col_res==0 or active_rows<2 or null_col>=2)
        # Virtual column other_tool = tool_activity - verification_activity
        total_ot=s["followthrough"]["tool_activity"]-s["followthrough"]["verification_activity"]
        null_ot=sum(1 for k in INTERVENTIONS if s["by_intent"][k]["tool_activity"] is None or s["by_intent"][k]["verification_activity"] is None)
        disclosed_ot=sum(
            s["by_intent"][k]["tool_activity"]-s["by_intent"][k]["verification_activity"]
            for k in INTERVENTIONS
            if s["by_intent"][k]["tool_activity"] is not None and s["by_intent"][k]["verification_activity"] is not None
        )
        ot_res=total_ot-disclosed_ot
        req(ot_res>=0)
        if null_ot==0:
            req(ot_res==0)
        else:
            req(ot_res==0 or ot_res>=min_c or (disclosed_ot==0 and total_ot<min_c))
            req(ot_res==0 or active_rows<2 or null_ot>=2)
        # Sources validation
        req(isinstance(s["sources"],list))
        for r in s["sources"]:
            req(type(r) is dict and set(r)=={"harness","inputs","sessions"} and r["harness"] in SOURCE_HARNESSES)
            req(count(r["inputs"]) and count(r["sessions"]) and r["inputs"]>0 and r["sessions"]>0 and r["sessions"]<=r["inputs"])
            whole_other=(len(s["sources"])==1 and r["harness"]=="Other" and r["inputs"]==s["inputs"] and r["sessions"]==s["sessions"])
            req((r["inputs"]>=min_c and r["sessions"]>=min_s) or whole_other)
        req(len({r["harness"] for r in s["sources"]})==len(s["sources"]) and sum(r["inputs"] for r in s["sources"])==s["inputs"] and sum(r["sessions"] for r in s["sources"])==s["sessions"])
    table(s["coverage"],("discovered","processed","failed","skipped","pending"))
    req(sum(s["coverage"][k] for k in ("processed","failed","skipped","pending"))==s["coverage"]["discovered"])
    return s
