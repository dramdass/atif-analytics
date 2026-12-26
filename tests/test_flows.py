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
        rows=[run(str(i),[user("Build one prototype"),agent("done"),user(next_move)])
              for i,next_move in enumerate(["Fix the task"]*6+["what if we test this"])]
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

if __name__=="__main__":unittest.main()
