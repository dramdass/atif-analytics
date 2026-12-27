import copy,json,unittest
from atif_analytics.semantic import analyze_run,aggregate_semantic,dedup_semantic,intent_move,compile_private_aliases,resolve_topics
from atif_analytics.flow import aggregate_flow,validate_flow,snapshot_digest,record_paths,INTERVENTION_INTENTS,MOVES
from atif_analytics.semantic import INTERVENTIONS

class Embed:
    def scores(self,texts):
        return [{"topic":["other",.40,.01],"intent":["other",.40,.01]} for _ in texts]

def run(sid,steps,extra=None,harness="Claude"):
    obj={"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":[{"step_id":i+1,**s} for i,s in enumerate(steps)]}
    if extra:obj["extra"]=extra
    return analyze_run(obj,harness,Embed())

def user(message):return {"source":"user","message":message}
def agent(message="",calls=None):
    out={"source":"agent","message":message}
    if calls:out["tool_calls"]=calls
    return out

def call(command):return [{"tool_call_id":"fixture","function_name":"run","arguments":{"command":command}}]

def snapshot(records,min_count=2):
    c={"discovered":len(records),"processed":len(records)}
    sem=aggregate_semantic(records,c)
    return aggregate_flow(dedup_semantic(records),sem,min_count),sem

class TestFlows(unittest.TestCase):
    def test_unsupported_version_rejected(self):
        from atif_analytics.core import summarize_trajectory
        o={"schema_version":"ATIF-v2","trajectory_id":"fictional","steps":[user("build a prototype")]}
        with self.assertRaises(ValueError):summarize_trajectory(o,"ATIF")
        with self.assertRaises(ValueError):analyze_run(o,"ATIF",Embed())
    def test_literal_paths_all_action_states_and_next_none_vs_unknown(self):
        r=run("private",[
            user("Build the first prototype"),agent("checking",call("pytest")),
            user("Fix the result"),agent("changing",call("git diff")),
            user("Try the alternative"),agent("reply"),
            user("Build the next thing"),
            user("opaque phrase"),
            user("Build a final prototype"),
        ])
        p=r["flow"]["intervention"]
        self.assertIn(["implementation","full","verification_like","correction",1],p)
        self.assertIn(["correction","full","tool_activity","implementation",1],p)
        self.assertIn(["implementation","full","response_only","implementation",1],p)
        self.assertIn(["implementation","full","no_response","unknown",1],p)
        self.assertIn(["implementation","full","no_response","none",1],p)
        self.assertEqual(r["flow"]["trajectory"][-1],"continues_beyond_prefix")
        history=run("history",[user("Build the first prototype")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History")
        self.assertEqual(history["flow"]["intervention"],[["implementation","history_only","not_observable","none",1]])
        partial=run("partial",[user("Build the first prototype"),agent("ignored",call("pytest"))],{"capture_kind":"message-projection","partial_capture":True},"Antigravity")
        self.assertEqual(partial["flow"]["intervention"],[["implementation","message_only","not_observable","none",1]])
        s,sem=snapshot([r,history,partial]);validate_flow(s,sem)
        self.assertEqual(s["intervention"]["observable"],5)
        self.assertEqual(s["intervention"]["total"],7)

    def test_repeated_intent_and_suppress_entire_stratum(self):
        # Use a non-intervention rare next_move ("what is the status?" -> question) so the
        # 2D by_intent table has no separate 1-count intervention cell while the next_move
        # split inside implementation/full/response_only has a rare 1-count bin.
        rows=[run(str(i),[user("Build one prototype"),agent("done"),user(next_move)])
              for i,next_move in enumerate(["Fix the task"]*6+["what is the status?"])]
        s,sem=snapshot(rows,5)
        # Same action stratum has a rare next label. Releasing correction=6
        # and suppressing only the rare count would reveal it by subtraction.
        primary=s["intervention"]["paths"]
        self.assertIn({"intent":"implementation","capture":"full","action":"response_only","next_move":"suppressed","count":7},primary)
        self.assertFalse(any(r["intent"]=="implementation" and r["next_move"]!="suppressed" for r in primary))
        self.assertEqual(sum(x["count"] for x in s["trajectories"]["paths"]),len(rows))
        validate_flow(s,sem)

    def test_tiny_stratum_pool_and_complement(self):
        # No tiny released path. Pool all dimensions and additional stratum(s).
        rows=[run(str(i),[user("Build this implementation"),agent("done")]) for i in range(6)]
        rows.append(run("tiny",[user("Fix the version"),agent("ok",call("pytest"))]))
        s,_=snapshot(rows,5)
        self.assertEqual(s["intervention"]["paths"],[{"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":7}])
        self.assertTrue(all(p["count"]>=5 for p in s["trajectories"]["paths"]))

    def test_dedup_prefer_full_and_deterministic(self):
        hist=run("same",[user("Build this"),user("Fix that"),user("yes")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History")
        full=run("same",[user("Build this"),agent("ok",call("pytest"))])
        s,a=snapshot([hist,full],2);t,b=snapshot([full,hist],2)
        self.assertEqual(s["snapshot_digest"],t["snapshot_digest"])
        self.assertEqual(s["sessions"],1)
        self.assertEqual(s["inputs"],1)
        self.assertEqual(s["intervention"]["observable"],1)
        self.assertEqual(s["intervention"]["paths"],[{"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":1}])
        with self.assertRaises(ValueError):aggregate_flow([full,full],a,2)

    def test_empty_partial_and_invalid_public_payload(self):
        s,sem=snapshot([])
        self.assertEqual(s["intervention"],{"total":0,"observable":0,"paths":[]})
        self.assertEqual(s["trajectories"]["paths"],[])
        def mutated(func):
            m=copy.deepcopy(s);func(m);m["snapshot_digest"]=snapshot_digest(m);return m
        for m in [
            mutated(lambda d:d.update({"raw_text":"PRIVATE_SENTINEL"})),
            mutated(lambda d:d["intervention"].update({"total":1})),
            mutated(lambda d:d["coverage"].update({"pending":1})),
            mutated(lambda d:d["intent_resolution"].update({"abstained":1})),
        ]:
            with self.assertRaises(ValueError):validate_flow(m)
        legacy=run("legacy",[user("Build a thing")]);legacy.pop("flow")
        with self.assertRaises(ValueError):snapshot([legacy])

    def test_privacy_and_closed_labels(self):
        r=run("PRIVATE_SESSION",[user("Build the PRIVATE_PATH"),agent("PRIVATE_RESULT",call("pytest PRIVATE_COMMAND")),user("PRIVATE_PROMPT")])
        s,_=snapshot([r],2)
        self.assertNotIn("PRIVATE_",json.dumps(s))
        e=copy.deepcopy(s);e["trajectories"]["paths"][0]["moves"]=["SECRET","end_of_capture"];e["snapshot_digest"]=snapshot_digest(e)
        with self.assertRaises(ValueError):validate_flow(e)
        self.assertEqual(INTERVENTION_INTENTS,INTERVENTIONS)
        with self.assertRaises(ValueError):record_paths("history_only",["hypothesis"],["verification_like"])

    def test_intent_separation_and_private_alias(self):
        low=["other",.8,.3]
        expected={"thanks":"other","[Pasted text #71 +9 lines]":"unknown","opaque fragment":"unknown","ok go":"approval","eta?":"question","can u copy the figure to my desktop":"implementation","and for all the cases too":"correction","dont change the benchmark":"correction","freeze the baseline and compare":"experimental_design"}
        for text,lab in expected.items():self.assertEqual(intent_move(text,low),lab,text)
        inert={"topic":["other",.40,.01],"intent":["other",.40,.01]}
        a=compile_private_aliases({"agents":["Private Fixture Product"]})
        self.assertEqual(resolve_topics(["Private Fixture Product"],[inert],private_aliases=a),(["agents"],["direct"]))
        self.assertEqual(resolve_topics(["Private Fixture Product"],[inert]),(["unknown"],["unresolved"]))

    def test_observable_unobservable_complementary_suppression_blocks_differencing(self):
        from pathlib import Path
        # Attack: observable=11 (10 full + 1 tiny full) and 6 history_only (k=5).
        # Pooling the smaller history_only=6 stratum with the tiny full=1 stratum
        # would leave known_obs=10 and leak obs_res = 11 - 10 = 1 < 5.
        rows=[run(f"f{i}",[user("Build this implementation"),agent("done")]) for i in range(10)]
        rows.append(run("tiny-obs",[user("Fix the version"),agent("ok",call("pytest"))]))
        rows+=[run(f"h{i}",[user("Freeze the baseline and compare")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(6)]
        s,sem=snapshot(rows,5)
        validate_flow(s,sem)
        b=s["intervention"]
        self.assertEqual((b["total"],b["observable"]),(17,11))
        known_obs=sum(p["count"] for p in b["paths"] if p["capture"]=="full")
        known_unobs=sum(p["count"] for p in b["paths"] if p["capture"] in ("history_only","message_only"))
        pool=sum(p["count"] for p in b["paths"] if p["capture"]=="suppressed")
        self.assertEqual(known_obs,0)
        self.assertEqual(known_unobs,6)
        self.assertEqual(pool,11)
        # Symmetric unobservable attack: 10 history_only + 1 tiny message_only + 6 full.
        rows2=[run(f"h{i}",[user("Build this implementation")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(10)]
        rows2.append(run("tiny-unobs",[user("Fix the version")],{"capture_kind":"message-projection","partial_capture":True},"Antigravity"))
        rows2+=[run(f"f{i}",[user("Freeze the baseline and compare"),agent("done")]) for i in range(6)]
        s2,sem2=snapshot(rows2,5)
        validate_flow(s2,sem2)
        b2=s2["intervention"]
        self.assertEqual(sum(p["count"] for p in b2["paths"] if p["capture"]=="full"),6)
        self.assertEqual(sum(p["count"] for p in b2["paths"] if p["capture"]=="suppressed"),11)
        # Both sides tiny (obs=2 + unobs=3 = 5 >= k) alongside large released strata on both sides.
        rows3=[run(f"f{i}",[user("Build this implementation"),agent("done")]) for i in range(10)]
        rows3+=[run(f"tf{i}",[user("Fix the version"),agent("ok",call("pytest"))]) for i in range(2)]
        rows3+=[run(f"h{i}",[user("Build this implementation")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(10)]
        rows3+=[run(f"tu{i}",[user("Fix the version")],{"capture_kind":"message-projection","partial_capture":True},"Antigravity") for i in range(3)]
        s3,sem3=snapshot(rows3,5)
        validate_flow(s3,sem3)
        self.assertEqual(s3["intervention"]["paths"],[{"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":25}])
        # Whole-population observable < k with large unobservable strata remains valid (known_obs == 0).
        rows4=[run(f"tf{i}",[user("Fix the version"),agent("ok",call("pytest"))]) for i in range(2)]
        rows4+=[run(f"h{i}",[user("Build this implementation")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(5)]
        rows4+=[run(f"m{i}",[user("Freeze the baseline and compare")],{"capture_kind":"message-projection","partial_capture":True},"Antigravity") for i in range(5)]
        s4,sem4=snapshot(rows4,5)
        validate_flow(s4,sem4)
        self.assertEqual(sum(p["count"] for p in s4["intervention"]["paths"] if p["capture"]=="full"),0)
        # validate_flow rejects forged snapshots leaking obs_res=1 < 5 or unobs_res=1 < 5.
        forged_obs=copy.deepcopy(s)
        forged_obs["intervention"]["paths"]=[
            {"intent":"implementation","capture":"full","action":"response_only","next_move":"none","count":10},
            {"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":7},
        ]
        forged_obs["snapshot_digest"]=snapshot_digest(forged_obs)
        with self.assertRaises(ValueError):validate_flow(forged_obs)
        forged_unobs=copy.deepcopy(s2)
        forged_unobs["intervention"]["paths"]=[
            {"intent":"implementation","capture":"history_only","action":"not_observable","next_move":"none","count":10},
            {"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":7},
        ]
        forged_unobs["snapshot_digest"]=snapshot_digest(forged_unobs)
        with self.assertRaises(ValueError):validate_flow(forged_unobs)
        # Checked-in real and synthetic flow snapshots validate cleanly.
        root=Path(__file__).resolve().parents[1]
        for flow_rel,sem_rel in (("data/flow-snapshot.json","data/semantic-snapshot.json"),("examples/synthetic-flow.json","examples/synthetic-semantic-flow.json")):
            validate_flow(json.loads((root/flow_rel).read_text()),json.loads((root/sem_rel).read_text()))

    def test_distinct_session_support_enforced_in_intervention_coarsening(self):
        # 1. A single long session with 6 identical interventions (count=6 >= k=5,
        #    but sessions=1 < 5) must be pooled, alongside complementary suppression
        #    on the observable side.
        long_steps=[]
        for _ in range(6):
            long_steps.extend([user("Build this implementation"),agent("done")])
        rows=[run("single-long",long_steps)]
        rows+=[run(f"c{i}",[user("Fix the version"),agent("ok",call("pytest"))]) for i in range(6)]
        rows+=[run(f"h{i}",[user("Freeze the baseline and compare")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(6)]
        s,sem=snapshot(rows,5)
        validate_flow(s,sem)
        paths=s["intervention"]["paths"]
        # single-long's implementation stratum (1 session) must NOT be released,
        # and complementary suppression must also absorb the other full stratum
        # because obs_pooled had only 1 distinct session (<5).
        self.assertEqual(sum(p["count"] for p in paths if p["capture"]=="full"),0)
        self.assertEqual(sum(p["count"] for p in paths if p["capture"]=="history_only"),6)
        self.assertEqual(sum(p["count"] for p in paths if p["capture"]=="suppressed"),12)
        # 2. A stratum with >=5 distinct sessions where one next_move cell has
        #    count=5 from only 1 distinct session must suppress next_move labels.
        #    (6 distinct sessions for implementation/full/response_only: 5 sessions
        #    have next_move="correction" once each, 1 session repeats next_move="approval" 5 times.)
        sess_rows=[run(f"s{i}",[user("Build this implementation"),agent("done"),user("Fix the result")]) for i in range(5)]
        repeat_steps=[]
        for _ in range(5):
            repeat_steps.extend([user("Build this implementation"),agent("done"),user("yes")])
        sess_rows.append(run("repeat-approval",repeat_steps))
        # Ensure the extra 'correction' turns in sess_rows don't create tiny strata:
        # s0..s4 end with "Fix the result" (no_response -> none, 5 distinct sessions!).
        s2,sem2=snapshot(sess_rows,5)
        validate_flow(s2,sem2)
        impl_paths=[p for p in s2["intervention"]["paths"] if p["intent"]=="implementation" and p["capture"]=="full" and p["action"]=="response_only"]
        self.assertEqual(impl_paths,[{"intent":"implementation","capture":"full","action":"response_only","next_move":"suppressed","count":10}])

    def test_paired_privacy_audit_detects_cross_artifact_coupling(self):
        from pathlib import Path
        from atif_analytics.flow import paired_privacy_audit
        from atif_analytics.project import aggregate_projects
        # Clean dataset where all semantic.by_intent implied strata and project residuals are 0 or >=5.
        rows=[run(f"s{i}",[user("Build this implementation"),agent("done",call("pytest"))]) for i in range(10)]
        f_clean,sem_clean=snapshot(rows,5)
        proj_rows=[{"id":r["id"],"items":[("modelplane" if idx<5 else None,"direct" if idx<5 else None,"implementation","verification_like")]} for idx,r in enumerate(rows)]
        proj_clean=aggregate_projects(proj_rows,sem_clean,5)
        audit_clean=paired_privacy_audit(sem_clean,f_clean,proj_clean)
        self.assertTrue(audit_clean["ok"],audit_clean)
        self.assertEqual(audit_clean["findings"],[])
        # Dataset with a small cell (2 < 5): semantic-v3 jointly suppresses the small cell
        # and complementary strata alongside flow-v1, so paired_privacy_audit reports 0 findings!
        rows_coupled=list(rows)+[run(f"tiny{i}",[user("Fix the version"),agent("reply")]) for i in range(2)]
        f_coupled,sem_coupled=snapshot(rows_coupled,5)
        self.assertEqual(sem_coupled["schema"],"atif-analytics/semantic-v3")
        self.assertIsNone(sem_coupled["by_intent"]["correction"]["response_only"])
        audit_coupled=paired_privacy_audit(sem_coupled,f_coupled)
        self.assertTrue(audit_coupled["ok"],audit_coupled)
        self.assertEqual(audit_coupled["findings"],[])
        # Tampering flow to disclose a stratum suppressed in semantic-v3 is rejected by validate_flow.
        tampered_flow=copy.deepcopy(f_coupled)
        tampered_flow["intervention"]["paths"]=[
            {"intent":"implementation","capture":"full","action":"verification_like","next_move":"none","count":10},
            {"intent":"suppressed","capture":"suppressed","action":"suppressed","next_move":"suppressed","count":2},
        ]
        tampered_flow["snapshot_digest"]=snapshot_digest(tampered_flow)
        with self.assertRaises(ValueError):
            validate_flow(tampered_flow,sem_coupled)
        # Live checked-in snapshots validate cleanly with zero project residual issues;
        # semantic-v3 snapshots must have zero audit findings, while legacy semantic-v2
        # snapshots still flag by_intent small cells.
        root=Path(__file__).resolve().parents[1]
        live_sem=json.loads((root/"data/semantic-snapshot.json").read_text())
        live_flow=json.loads((root/"data/flow-snapshot.json").read_text())
        live_proj=json.loads((root/"data/project-snapshot.json").read_text())
        live_audit=paired_privacy_audit(live_sem,live_flow,live_proj)
        self.assertFalse(any(x["kind"].startswith("project_") for x in live_audit["findings"]))
        if live_sem["schema"]=="atif-analytics/semantic-v3":
            self.assertTrue(live_audit["ok"],f"expected zero findings on live semantic-v3: {live_audit}")
            self.assertEqual(live_audit["findings"],[])
        else:
            self.assertTrue(any(x["kind"]=="semantic_by_intent_small_cell" for x in live_audit["findings"]))
            self.assertTrue(any(x["kind"]=="flow_semantic_stratum_residual" for x in live_audit["findings"]))

    def test_semantic_v3_joint_suppression_live_corpus_shape_zero_audit_findings(self):
        from collections import Counter
        from atif_analytics.flow import paired_privacy_audit
        from atif_analytics.project import aggregate_projects,validate_project_snapshot
        from atif_analytics.semantic import FOLLOW,validate_semantic
        # Replicate live corpus shape: 14,887 inputs, 381 sessions, Pi: 1,
        # formal.model_check_activity: 2, by_intent sub-k cells (4, 1, 3, 1), and projects-v2.
        full_sessions=[{"harness":"Claude","capture":"full","turns":[],"fi":0,"fmc":0} for _ in range(45)]
        full_sessions+=[{"harness":"Codex","capture":"full","turns":[],"fi":0,"fmc":0} for _ in range(159)]
        full_sessions.append({"harness":"Pi","capture":"full","turns":[("question","response_only")],"fi":0,"fmc":0})
        hist_sessions=[{"harness":"Claude History","capture":"history_only","turns":[],"fi":0,"fmc":0} for _ in range(167)]
        msg_sessions=[{"harness":"Antigravity","capture":"message_only","turns":[],"fi":0,"fmc":0} for _ in range(9)]
        def spread(pool,n,item,max_sess=None):
            k=len(pool) if max_sess is None else min(len(pool),max_sess)
            for i in range(n):pool[i%k]["turns"].append(item)
        claude_full=full_sessions[:45]
        for n,item in (
            (33,("hypothesis","verification_like")),(36,("hypothesis","tool_activity")),(17,("hypothesis","response_only")),(4,("hypothesis","no_response")),
            (47,("experimental_design","verification_like")),(31,("experimental_design","tool_activity")),(74,("experimental_design","response_only")),(3,("experimental_design","no_response")),
            (243,("correction","verification_like")),(166,("correction","tool_activity")),(216,("correction","response_only")),(40,("correction","no_response")),
            (16,("architecture","verification_like")),(14,("architecture","tool_activity")),(7,("architecture","response_only")),
            (169,("implementation","verification_like")),(267,("implementation","tool_activity")),(95,("implementation","response_only")),(16,("implementation","no_response")),
        ):spread(claude_full,n,item)
        for n,intent in ((575,"hypothesis"),(203,"experimental_design"),(2138,"correction"),(219,"architecture"),(1665,"implementation")):
            spread(hist_sessions,n,(intent,"not_observable"))
        for n,intent,ms in ((1,"hypothesis",1),(6,"experimental_design",3),(36,"correction",9),(1,"architecture",1),(11,"implementation",4)):
            spread(msg_sessions,n,(intent,"not_observable"),max_sess=ms)
        rem_nonint=[("question",None)]*1054+[("approval",None)]*1149+[("other",None)]*5+[("unknown",None)]*6329
        all_sess=full_sessions+hist_sessions+msg_sessions
        for h,target in (("Claude",1790),("Codex",731),("Claude History",12138),("Antigravity",227)):
            group=[s for s in all_sess if s["harness"]==h]
            need=target-sum(len(s["turns"]) for s in group)
            for i in range(need):
                m,_=rem_nonint.pop()
                a="response_only" if group[i%len(group)]["capture"]=="full" else "not_observable"
                group[i%len(group)]["turns"].append((m,a))
        for i in range(5):hist_sessions[i]["fi"]=4
        for i in range(5):
            claude_full[i]["fi"]=2
            if i<2:claude_full[i]["fmc"]=1
        records=[]
        for idx,s in enumerate(all_sess):
            cap=s["capture"];turns=s["turns"]
            moves=[m for m,_ in turns];actions=[a for _,a in turns]
            intents=Counter("other" if m=="unknown" else m for m in moves)
            follow=Counter({k:0 for k in FOLLOW})
            by_intent={k:{q:0 for q in FOLLOW} for k in INTERVENTIONS}
            for m,a in turns:
                if m not in INTERVENTIONS:continue
                ver=a=="verification_like"
                o=cap if a=="not_observable" else ("tool_activity" if ver else a)
                follow[o]+=1;by_intent[m][o]+=1
                if ver:follow["verification_activity"]+=1;by_intent[m]["verification_activity"]+=1
            records.append({
                "id":f"live_{idx:04d}","harness":s["harness"],"inputs":len(turns),
                "turn_index":[{"topic":"agents","resolution":"direct","intent":m} for m in moves],
                "topics":{"agents":len(turns)},"resolution":{"direct":len(turns)},
                "intents":dict(intents),"followthrough":dict(follow),
                "formal":{"inputs":s["fi"],"sessions":1 if s["fi"] else 0,"history_only":s["fi"] if cap=="history_only" else 0,"model_check_activity":s["fmc"]},
                "by_intent":by_intent,"capture":cap,"flow":record_paths(cap,moves,actions),
            })
        cov={"discovered":327,"processed":325,"failed":0,"skipped":2,"pending":0}
        sem=aggregate_semantic(records,cov)
        validate_semantic(sem)
        flow=aggregate_flow(records,sem,k=5)
        validate_flow(flow,sem)
        proj_rows=[{"id":r["id"],"items":[("modelplane" if idx<83 else None,"direct" if idx<83 else None,m,a) for m,a in all_sess[idx]["turns"]]} for idx,r in enumerate(records)]
        proj=aggregate_projects(proj_rows,sem,5)
        validate_project_snapshot(proj,sem)
        self.assertEqual((sem["inputs"],sem["sessions"]),(14887,381))
        self.assertEqual(sem["schema"],"atif-analytics/semantic-v3")
        self.assertEqual(sem["privacy"],{"min_count":5,"min_sessions":5,"cross_artifact":"joint-v1"})
        src_map={r["harness"]:(r["inputs"],r["sessions"]) for r in sem["sources"]}
        self.assertNotIn("Pi",src_map)
        self.assertNotIn("Claude",src_map)
        self.assertEqual(src_map["Antigravity"],(227,9))
        self.assertEqual(src_map["Other"],(1791,46))
        self.assertIsNone(sem["formal"]["model_check_activity"])
        self.assertEqual(sem["formal"]["history_only"],20)
        for row in sem["by_intent"].values():
            for val in row.values():
                self.assertTrue(val is None or val==0 or val>=5)
        audit=paired_privacy_audit(sem,flow,proj)
        self.assertTrue(audit["ok"],audit)
        self.assertEqual(audit["findings"],[])

    def test_capture_aligned_source_flow_coupling_and_intent_resolution_suppression(self):
        from atif_analytics.core import aggregate as agg_public, summarize_trajectory
        from atif_analytics.flow import paired_privacy_audit, semantic_digest
        # 1. Capture-kind tie-break case: Pi (1 full, no other full harness) +
        #    Antigravity (6 message_only, 6 inputs) + Claude History (6 history_only, 12 inputs).
        #    semantic.sources absorbs Antigravity with Pi into Other(7), leaving Claude History(6).
        #    flow.trajectories MUST pool full + message_only into suppressed(7) rather than
        #    alphabetically pooling history_only, preventing Other(7) - message_only(6) = Pi(1)!
        rows=[run("pi0",[user("Build a prototype"),agent("done")],harness="Pi")]
        rows+=[run(f"a{i}",[user("Build a prototype")],{"capture_kind":"message-projection","partial_capture":True},"Antigravity") for i in range(6)]
        rows+=[run(f"h{i}",[user("Build a prototype"),user("Fix the result")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(6)]
        f,sem=snapshot(rows,5)
        validate_flow(f,sem)
        self.assertEqual({r["harness"]:r["sessions"] for r in sem["sources"]},{"Claude History":6,"Other":7})
        traj_caps={p["capture"] for p in f["trajectories"]["paths"]}
        self.assertEqual(traj_caps,{"history_only","suppressed"})
        audit=paired_privacy_audit(sem,f)
        self.assertTrue(audit["ok"],audit)
        # Tampering trajectories to release message_only=6 and pool history_only+full=7 fails validate_flow!
        bad_f=copy.deepcopy(f)
        bad_f["trajectories"]["paths"]=[
            {"capture":"message_only","moves":["implementation","end_of_capture"],"count":6},
            {"capture":"suppressed","moves":["suppressed"],"count":7},
        ]
        bad_f["snapshot_digest"]=snapshot_digest(bad_f)
        with self.assertRaises(ValueError):
            validate_flow(bad_f,sem)
        # Also test cross-capture pooling leak (Pi:1 + Antigravity:9 -> Other:10 while flow releases full=205, kept_full=204):
        forged_sem=copy.deepcopy(sem)
        forged_sem["sources"]=[{"harness":"Claude","inputs":1,"sessions":0}] # invalid anyway
        # Valid standalone semantic-v3 where sources has Claude(6), Claude History(6), Other(7)
        # while flow trajectories has full(7), history_only(6), message_only(6) -> diff['full'] = 1 < 5!
        rows2=[run(f"c{i}",[user("Build a prototype"),agent("done")],harness="Claude") for i in range(6)]
        rows2.append(run("pi1",[user("Build a prototype"),agent("done")],harness="Pi"))
        rows2+=[run(f"a{i}",[user("Build a prototype")],{"capture_kind":"message-projection","partial_capture":True},"Antigravity") for i in range(6)]
        rows2+=[run(f"h{i}",[user("Build a prototype")],{"capture_kind":"human-input-history","partial_capture":True},"Claude History") for i in range(6)]
        f2,sem2=snapshot(rows2,5)
        self.assertTrue(paired_privacy_audit(sem2,f2)["ok"])
        bad_sem2=copy.deepcopy(sem2)
        bad_sem2["sources"]=[
            {"harness":"Claude","inputs":6,"sessions":6},
            {"harness":"Claude History","inputs":6,"sessions":6},
            {"harness":"Other","inputs":7,"sessions":7},
        ]
        bad_f2=copy.deepcopy(f2)
        bad_f2["semantic_digest"]=semantic_digest(bad_sem2)
        bad_f2["snapshot_digest"]=snapshot_digest(bad_f2)
        with self.assertRaises(ValueError):
            validate_flow(bad_f2,bad_sem2)

        # 2. flow.intent_resolution complementary suppression when 0 < explicit_other < k or 0 < abstained < k.
        rows3=[run(f"s{i}",[user("Build a prototype"),agent("done"),user("opaque phrase")]) for i in range(6)]
        rows3.append(run("e0",[user("Build a prototype"),agent("done"),user("thanks")]))  # explicit_other = 1 < 5
        f3,sem3=snapshot(rows3,5)
        validate_flow(f3,sem3)
        self.assertEqual(f3["intent_resolution"]["classified"],7)
        self.assertIsNone(f3["intent_resolution"]["explicit_other"])
        self.assertIsNone(f3["intent_resolution"]["abstained"])
        self.assertTrue(paired_privacy_audit(sem3,f3)["ok"])
        # Single-null or sub-k non-null intent_resolution rejected by validate_flow.
        for bad_ir in (
            {"classified":7,"explicit_other":None,"abstained":6},
            {"classified":7,"explicit_other":1,"abstained":6},
            {"classified":14,"explicit_other":None,"abstained":None},
        ):
            bf=copy.deepcopy(f3)
            bf["intent_resolution"]=bad_ir
            bf["snapshot_digest"]=snapshot_digest(bf)
            with self.assertRaises(ValueError):
                validate_flow(bf,sem3)

        # 3. paired_privacy_audit validates optional public snapshot consistency.
        pub_recs=[]
        for i in range(6):
            pub_recs.append(summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":f"c{i}","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"Claude"))
            pub_recs.append(summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":f"a{i}","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"Antigravity"))
            pub_recs.append(summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":f"h{i}","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"Claude History"))
        pub_recs.append(summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":"pi1","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"Pi"))
        pub2=agg_public(pub_recs,{"discovered":len(pub_recs),"processed":len(pub_recs)})
        self.assertTrue(paired_privacy_audit(sem2,f2,public=pub2)["ok"])
        bad_pub=copy.deepcopy(pub2)
        bad_pub["sources"]=[
            {"harness":"Claude","inputs":6,"sessions":6},
            {"harness":"Claude History","inputs":6,"sessions":6},
            {"harness":"Other","inputs":7,"sessions":7},
        ]
        pub_audit=paired_privacy_audit(sem2,f2,public=bad_pub)
        self.assertFalse(pub_audit["ok"])
        self.assertTrue(any(x["kind"]=="public_discloses_suppressed_semantic_source" for x in pub_audit["findings"]))

if __name__=="__main__":unittest.main()
