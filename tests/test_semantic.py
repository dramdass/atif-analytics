import json,unittest
from atif_analytics.semantic import analyze_run,aggregate_semantic,validate_semantic,resolve_topics
from atif_analytics.residual_worker import LABELS,ORDERS,decode_answer,consensus

class FakeEmbed:
    def scores(self,texts):
        # Supply deterministic scores to exercise context without a model download.
        return [{"topic":["inference",.83,.18] if "GPU" in t else ["agents",.40,.01],
                 "intent":["experimental_design",.81,.15] if "hypothesis" in t else ["other",.40,.01]} for t in texts]

def run(sid,source="Claude"):
    return {"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":[
      {"source":"user","message":"Test this hypothesis on GPU throughput: hold the seed fixed"},
      {"source":"agent","message":"Running a test","tool_calls":[{"function_name":"run","arguments":{"command":"pytest"}}]},
      {"source":"user","message":"Fix the result"},
      {"source":"agent","message":"Updated it"},
      {"source":"user","message":"SECRET_SENTINEL"}]}

class TestSemantic(unittest.TestCase):
    def test_residual_adjudicator_requires_agreement(self):
        self.assertEqual(decode_answer("A",LABELS),"inference")
        self.assertEqual(decode_answer("H",ORDERS[1]),"inference")
        self.assertEqual(consensus("agents","world"),"unknown")
        self.assertEqual(consensus("inference","inference"),"inference")
        self.assertEqual(decode_answer("the answer is A",LABELS),"unknown")

    def test_residual_layer_does_not_hide_abstention(self):
        class FakeResidual:
            def classify(self,records):return ["cloud","unknown"]
        inert={"topic":["other",.61,.1],"intent":["other",.65,.1]}
        labels,kinds=resolve_topics(["ambiguous first","ambiguous second"],[inert,inert],residual=FakeResidual())
        self.assertEqual(labels,["cloud","unknown"])
        self.assertEqual(kinds,["adjudicated","unresolved"])

    def test_writing_product_career_personal_split(self):
        # These formerly occupied the same coarse writing bucket.
        scores=[{"topic":["other",.50,.01],"intent":["other",.50,.01]}]*4
        labels,kinds=resolve_topics(["Revise the blog post prose","Define the product design roadmap","Update my resume and cover letter","Reserve a restaurant for her birthday"],scores)
        self.assertEqual(labels,["writing","product","career","personal"])
        self.assertEqual(kinds,["direct"]*4)

    def test_context_does_not_invent_a_topic(self):
        inert={"topic":["other",.61,.1],"intent":["other",.65,.1]}
        labels,kinds=resolve_topics(["Modelplane GPU inference", "yes", "continue"],[{"topic":["inference",.8,.2],"intent":["other",.5,.01]},inert,inert])
        self.assertEqual(labels,["inference","inference","inference"])
        self.assertEqual(kinds,["direct","context","context"])
        labels,kinds=resolve_topics(["yes"],[inert])
        self.assertEqual(labels,["coordination"])
        self.assertEqual(kinds,["direct"])
        labels,kinds=resolve_topics(["qzxv aprxj wlkt"],[inert])
        self.assertEqual(labels,["unknown"])
        self.assertEqual(kinds,["unresolved"])

    def test_observable_followthrough_and_privacy(self):
        r=analyze_run(run("private-session"),"Claude",FakeEmbed())
        self.assertEqual(r["inputs"],3)
        self.assertEqual(r["followthrough"]["tool_activity"],1)
        self.assertEqual(r["followthrough"]["response_only"],1)
        self.assertEqual(r["followthrough"]["verification_activity"],1)
        s=aggregate_semantic([r],{"discovered":1,"processed":1})
        self.assertNotIn("SECRET_SENTINEL",json.dumps(s))
        self.assertNotIn("private-session",json.dumps(s))
        validate_semantic(s)

    def test_message_only_capture_not_a_tool_followthrough_claim(self):
        obj=run("partial")
        obj["extra"]={"capture_kind":"message-projection","partial_capture":True}
        r=analyze_run(obj,"Antigravity",FakeEmbed())
        self.assertEqual(r["followthrough"]["tool_activity"],0)
        self.assertEqual(r["followthrough"]["message_only"],2)
        self.assertEqual(r["followthrough"]["verification_activity"],0)
        # Old private cache records are conservatively migrated.
        old=analyze_run(run("new"),"Claude",FakeEmbed())
        old["harness"]="Antigravity"
        for f in [old["followthrough"],*old["by_intent"].values()]:f.pop("message_only")
        s=aggregate_semantic([old],{"discovered":1,"processed":1})
        self.assertEqual(s["followthrough"]["message_only"],2)
        self.assertEqual(s["followthrough"]["tool_activity"],0)

    def test_malformed_falsey_partial_capture_not_observed(self):
        for flag in (None,0,"",[],{}):
            with self.subTest(flag=flag):
                obj=run("malformed-partial")
                obj["extra"]={"partial_capture":flag}
                r=analyze_run(obj,"Claude",FakeEmbed())
                self.assertEqual(r["followthrough"]["tool_activity"],0)
                self.assertEqual(r["followthrough"]["verification_activity"],0)
                self.assertEqual(r["followthrough"]["message_only"],2)

    def test_formal_method_not_generic_testing(self):
        obj=run("formal")
        obj["steps"][0]["message"]="Check the TLA+ model with TLC"
        obj["steps"][1]["tool_calls"]=[{"function_name":"run","arguments":{"command":"java -cp tla2tools.jar tlc2.TLC"}}]
        r=analyze_run(obj,"Claude",FakeEmbed())
        self.assertEqual(r["formal"]["inputs"],1)
        self.assertEqual(r["formal"]["sessions"],1)
        self.assertEqual(r["formal"]["model_check_activity"],1)
        self.assertEqual(analyze_run(run("normal"),"Claude",FakeEmbed())["formal"]["inputs"],0)

    def test_history_dedup_and_no_response_measure(self):
        history=analyze_run(run("same"),"Claude History",FakeEmbed())
        full=analyze_run(run("same"),"Claude",FakeEmbed())
        s=aggregate_semantic([history,full],{"discovered":2,"processed":2})
        self.assertEqual(s["sessions"],1)
        self.assertEqual(s["followthrough"]["history_only"],0)
        self.assertGreater(history["followthrough"]["history_only"],0)
        s["raw_text"]="never allowed"
        with self.assertRaises(ValueError):validate_semantic(s)

    def test_worker_ipc_timeout_cleanup_and_stdout_isolation(self):
        import os,subprocess,sys,warnings
        from unittest.mock import patch
        from atif_analytics.semantic import EmbedClient,ResidualClient,_close_child,_read_json_line
        # 1. Startup timeout cleans up hung child process & closes pipe fds cleanly.
        orig_popen=subprocess.Popen
        spawned=[]
        def spawn_script(code):
            def _popen(cmd,**kwargs):
                proc=orig_popen([sys.executable,"-c",code],**kwargs)
                spawned.append(proc)
                return proc
            return _popen
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ResourceWarning)
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script("import time; time.sleep(30)")):
                with self.assertRaises(TimeoutError):
                    EmbedClient(sys.executable,startup_timeout=0.15)
            self.assertIsNotNone(spawned[-1].poll())
            self.assertTrue(spawned[-1].stdin.closed and spawned[-1].stdout.closed)
            # 2. Bad ready handshake reaps child & closes streams cleanly for ResidualClient too.
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script('import json,sys; sys.stdout.write(json.dumps({"ready":False})+"\\n"); sys.stdout.flush()')):
                with self.assertRaises(RuntimeError):
                    ResidualClient(sys.executable,"/unused",startup_timeout=2.0)
            self.assertIsNotNone(spawned[-1].poll())
            self.assertTrue(spawned[-1].stdin.closed and spawned[-1].stdout.closed)
            # 3. Request timeout + close() on SIGTERM-ignoring hung worker escalates to kill and reaps cleanly.
            hang_after_ready=(
                'import json,signal,sys,time\n'
                'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                'sys.stdin.readline()\n'
                'time.sleep(30)\n'
            )
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(hang_after_ready)):
                client=EmbedClient(sys.executable,timeout=0.15,startup_timeout=2.0)
                try:
                    with self.assertRaises(TimeoutError):
                        client.scores(["hello"])
                finally:
                    client.close(wait_timeout=0.1,term_timeout=0.2)
            self.assertIsNotNone(client.child.poll())
            self.assertTrue(client.child.stdin.closed and client.child.stdout.closed)
            # Calling close() a second time is safe and idempotent.
            client.close(wait_timeout=0.1,term_timeout=0.2)
            # 4. NaN rejected by _read_json_line.
            r_fd,w_fd=os.pipe()
            try:
                os.write(w_fd,b'{"x": NaN}\n')
                with os.fdopen(r_fd,"rb",buffering=0) as r_stream:
                    with self.assertRaises(ValueError):
                        _read_json_line(r_stream,bytearray(),1.0)
            finally:
                os.close(w_fd)
            # 4b. Oversize worker response rejected by _read_json_line byte cap.
            r_fd,w_fd=os.pipe()
            try:
                exact=b'{"ok":true}'
                os.write(w_fd,exact+b'\n'+b'{"pad":"'+b'a'*64+b'"}\n')
                with os.fdopen(r_fd,"rb",buffering=0) as r_stream:
                    buf=bytearray()
                    self.assertEqual(_read_json_line(r_stream,buf,1.0,max_bytes=len(exact)),{"ok":True})
                    with self.assertRaisesRegex(ValueError,"local worker response exceeded byte limit"):
                        _read_json_line(r_stream,buf,1.0,max_bytes=32)
            finally:
                os.close(w_fd)
            r_fd,w_fd=os.pipe()
            try:
                os.write(w_fd,b'a'*100)
                with os.fdopen(r_fd,"rb",buffering=0) as r_stream:
                    with self.assertRaisesRegex(ValueError,"local worker response exceeded byte limit"):
                        _read_json_line(r_stream,bytearray(),1.0,max_bytes=32)
            finally:
                os.close(w_fd)
        self.assertFalse([w for w in caught if issubclass(w.category,ResourceWarning)])
        # 5. Worker _claim_protocol_stdout isolates fd 1 from print() and raw os.write(1, ...).
        for mod in ("atif_analytics.semantic_worker","atif_analytics.residual_worker"):
            code=(
                f"import json,os,{mod} as w\n"
                "proto=w._claim_protocol_stdout()\n"
                "print('NOISY PYTHON STDOUT')\n"
                "os.write(1,b'NOISY C STDOUT\\n')\n"
                "proto.write(json.dumps({'ready':True},allow_nan=False)+'\\n'); proto.flush(); proto.close()\n"
            )
            res=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(res.stdout),{"ready":True},mod)
            self.assertNotIn("NOISY",res.stdout)

    def test_worker_ipc_req_id_desync_immediate_close_and_write_timeout(self):
        import subprocess,sys,time,warnings
        from unittest.mock import patch
        from atif_analytics.semantic import EmbedClient,ResidualClient
        orig_popen=subprocess.Popen
        spawned=[]
        def spawn_script(code):
            def _popen(cmd,**kwargs):
                proc=orig_popen([sys.executable,"-c",code],**kwargs)
                spawned.append(proc)
                return proc
            return _popen
        # 1. Monotonic req_id roundtrip succeeds for both EmbedClient and ResidualClient.
        echo_embed=(
            'import json,sys\n'
            'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
            'for line in sys.stdin:\n'
            '    req=json.loads(line)\n'
            '    rid=req["req_id"]\n'
            '    res=[{"topic":["inference",0.9,0.2],"intent":["implementation",0.9,0.2]} for _ in req["texts"]]\n'
            '    sys.stdout.write(json.dumps({"req_id":rid,"result":res})+"\\n"); sys.stdout.flush()\n'
        )
        echo_residual=(
            'import json,sys\n'
            'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
            'for line in sys.stdin:\n'
            '    req=json.loads(line)\n'
            '    rid=req["req_id"]\n'
            '    res=["cloud" for _ in req["texts"]]\n'
            '    sys.stdout.write(json.dumps({"req_id":rid,"result":res})+"\\n"); sys.stdout.flush()\n'
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ResourceWarning)
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(echo_embed)):
                ec=EmbedClient(sys.executable,timeout=2.0,startup_timeout=2.0)
                try:
                    r1=ec.scores(["a"])
                    r2=ec.scores(["b","c"])
                    self.assertEqual(len(r1),1)
                    self.assertEqual(len(r2),2)
                    self.assertEqual(ec._req_id,2)
                    self.assertTrue(ec.alive)
                finally:
                    ec.close()
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(echo_residual)):
                rc=ResidualClient(sys.executable,"/unused",timeout=2.0,startup_timeout=2.0)
                try:
                    self.assertEqual(rc.classify(["a"]),["cloud"])
                    self.assertEqual(rc.classify(["b"]),["cloud"])
                    self.assertEqual(rc._req_id,2)
                finally:
                    rc.close()
            # 2. req_id mismatch (wrong int and bool True) immediately terminates & closes worker.
            for bad_id in (999,True):
                mismatch_worker=(
                    'import json,sys\n'
                    'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                    'for line in sys.stdin:\n'
                    '    req=json.loads(line)\n'
                    f'    sys.stdout.write(json.dumps({{"req_id":{bad_id!r},"result":[{{"topic":["agents",0.9,0.2],"intent":["other",0.5,0.1]}}]}})+"\\n"); sys.stdout.flush()\n'
                )
                with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(mismatch_worker)):
                    c=EmbedClient(sys.executable,timeout=2.0,startup_timeout=2.0)
                    with self.assertRaisesRegex(RuntimeError,"desynchronized"):
                        c.scores(["a"])
                    self.assertFalse(c.alive)
                    self.assertIsNotNone(c.child.poll())
                    self.assertTrue(c.child.stdin.closed and c.child.stdout.closed)
                    with self.assertRaises(BrokenPipeError):
                        c.scores(["b"])
            # ResidualClient mismatch immediately terminates & closes worker too.
            mismatch_res=(
                'import json,sys\n'
                'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                'for line in sys.stdin:\n'
                '    sys.stdout.write(json.dumps({"req_id":99,"result":["cloud"]})+"\\n"); sys.stdout.flush()\n'
            )
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(mismatch_res)):
                rc=ResidualClient(sys.executable,"/unused",timeout=2.0,startup_timeout=2.0)
                with self.assertRaisesRegex(RuntimeError,"desynchronized"):
                    rc.classify(["a"])
                self.assertFalse(rc.alive)
                self.assertIsNotNone(rc.child.poll())
                with self.assertRaises(BrokenPipeError):
                    rc.classify(["b"])
            # 3. TimeoutError immediately kills worker BEFORE caller calls close(), preventing stale response reuse.
            slow_worker=(
                'import json,sys,time\n'
                'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                'line=sys.stdin.readline()\n'
                'time.sleep(0.5)\n'
                'req=json.loads(line)\n'
                'sys.stdout.write(json.dumps({"req_id":req["req_id"],"result":[{"topic":["cloud",0.9,0.2],"intent":["other",0.5,0.1]}]})+"\\n"); sys.stdout.flush()\n'
            )
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(slow_worker)):
                c=EmbedClient(sys.executable,timeout=0.15,startup_timeout=2.0)
                with self.assertRaises(TimeoutError):
                    c.scores(["a"])
                # Worker is ALREADY terminated and closed without waiting for caller close().
                self.assertFalse(c.alive)
                self.assertIsNotNone(c.child.poll())
                self.assertTrue(c.child.stdin.closed and c.child.stdout.closed)
                with self.assertRaises(BrokenPipeError):
                    c.scores(["b"])
            # 4. Blocking _write_all deadlock prevented: worker never reads stdin while large payload > pipe buffer is sent.
            no_read_worker=(
                'import json,sys,time\n'
                'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                'time.sleep(30)\n'
            )
            with patch("atif_analytics.semantic.subprocess.Popen",side_effect=spawn_script(no_read_worker)):
                c=EmbedClient(sys.executable,timeout=0.25,startup_timeout=2.0)
                big_texts=["x"*1600]*192  # ~310KB JSON line > POSIX pipe buffer
                t0=time.monotonic()
                with self.assertRaises(TimeoutError):
                    c.scores(big_texts)
                elapsed=time.monotonic()-t0
                self.assertLess(elapsed,2.5,f"write deadlocked for {elapsed:.2f}s")
                self.assertFalse(c.alive)
                self.assertIsNotNone(c.child.poll())
                self.assertTrue(c.child.stdin.closed and c.child.stdout.closed)
        self.assertFalse([w for w in caught if issubclass(w.category,ResourceWarning)])

    def test_semantic_v3_joint_k_anonymity_sources_formal_and_legacy_v2_compat(self):
        import copy
        from pathlib import Path
        from atif_analytics.cli import snapshots_substantively_equal
        from atif_analytics.flow import record_paths
        from atif_analytics.semantic import CLASSIFIER,SCHEMA,LEGACY_SCHEMA,SEMANTIC_TOPICS,RESOLUTION,INTENTS,INTERVENTIONS,FOLLOW
        # 1. Checked-in snapshot validates cleanly under either legacy semantic-v2 or semantic-v3.
        root=Path(__file__).resolve().parents[1]
        checked=json.loads((root/"data/semantic-snapshot.json").read_text())
        self.assertIn(checked["schema"],(LEGACY_SCHEMA,SCHEMA))
        validate_semantic(checked)
        # Explicitly verify legacy semantic-v2 schema validation independently of branch data.
        legacy_v2={
            "schema":LEGACY_SCHEMA,"classifier":CLASSIFIER,"generated_at":"2026-12-26T00:00:00Z",
            "inputs":10,"sessions":5,
            "topics":{k:(10 if k=="agents" else 0) for k in SEMANTIC_TOPICS},
            "resolution":{k:(10 if k=="direct" else 0) for k in RESOLUTION},
            "intents":{k:(10 if k=="implementation" else 0) for k in INTENTS},
            "followthrough":{k:(10 if k=="tool_activity" else 0) for k in FOLLOW},
            "formal":{"inputs":0,"sessions":0,"history_only":0,"model_check_activity":0},
            "by_intent":{i:{k:(10 if i=="implementation" and k=="tool_activity" else 0) for k in FOLLOW} for i in INTERVENTIONS},
            "sources":[{"harness":"Claude","inputs":10,"sessions":5}],
            "coverage":{"discovered":5,"processed":5,"failed":0,"skipped":0,"pending":0},
        }
        validate_semantic(legacy_v2)

        # Helper to build deduplicated semantic records directly.
        def mk(sid,harness,capture,turns,fi=0,fmc=0):
            from collections import Counter
            moves=[m for m,_ in turns]; actions=[a for _,a in turns]
            intents=Counter("other" if m=="unknown" else m for m in moves)
            follow=Counter({k:0 for k in FOLLOW})
            by_intent={k:{q:0 for q in FOLLOW} for k in INTERVENTIONS}
            for m,a in turns:
                if m not in INTERVENTIONS:continue
                ver=a=="verification_like"
                o=capture if a=="not_observable" else ("tool_activity" if ver else a)
                follow[o]+=1;by_intent[m][o]+=1
                if ver:follow["verification_activity"]+=1;by_intent[m]["verification_activity"]+=1
            return {
                "id":sid,"harness":harness,"inputs":len(turns),
                "turn_index":[{"topic":"agents","resolution":"direct","intent":m} for m in moves],
                "topics":{"agents":len(turns)},"resolution":{"direct":len(turns)},
                "intents":dict(intents),"followthrough":dict(follow),
                "formal":{"inputs":fi,"sessions":1 if fi else 0,"history_only":fi if capture=="history_only" else 0,"model_check_activity":fmc if capture=="full" else 0},
                "by_intent":by_intent,"capture":capture,"flow":record_paths(capture,moves,actions),
            }

        # 2. Capture-kind-aligned sources pooling: Pi (full, 1, 1) + Claude (full, 65, 10)
        #    + Antigravity (message_only, 12, 6) + Claude History (history_only, 50, 10)
        #    -> Pi pools within capture kind 'full' with Claude into Other (66, 11); Antigravity stays kept.
        recs=[]
        for i in range(10):
            recs.append(mk(f"c{i}","Claude","full",[
                ("hypothesis","verification_like"),
                ("hypothesis","tool_activity"),
                ("correction","verification_like"),
                ("correction","tool_activity"),
                ("correction","response_only"),
                ("implementation","response_only"),
            ],fi=2 if i<5 else 0,fmc=1 if i<2 else 0))
        for i in range(10):
            recs.append(mk(f"h{i}","Claude History","history_only",[
                ("hypothesis","not_observable"),
                ("experimental_design","not_observable"),
                ("correction","not_observable"),
                ("architecture","not_observable"),
                ("implementation","not_observable"),
            ],fi=4 if i<5 else 0))
        for i in range(6):
            recs.append(mk(f"a{i}","Antigravity","message_only",[
                ("correction","not_observable"),
                ("implementation","not_observable"),
            ]))
        # Small Pi session + sub-k cells (hypothesis.no_response=2, experimental_design.no_response=3, architecture.response_only=7)
        recs.append(mk("pi0","Pi","full",[("question","response_only")]))
        for i in range(2):
            recs[i]["by_intent"]["hypothesis"]["no_response"]+=1
            recs[i]["followthrough"]["no_response"]+=1
            recs[i]["intents"]["hypothesis"]+=1
            recs[i]["inputs"]+=1
            recs[i]["topics"]["agents"]+=1
            recs[i]["resolution"]["direct"]+=1
        for i in range(3):
            recs[i]["by_intent"]["experimental_design"]["no_response"]+=1
            recs[i]["followthrough"]["no_response"]+=1
            recs[i]["intents"]["experimental_design"]=recs[i]["intents"].get("experimental_design",0)+1
            recs[i]["inputs"]+=1
            recs[i]["topics"]["agents"]+=1
            recs[i]["resolution"]["direct"]+=1
        s=aggregate_semantic(recs,{"discovered":len(recs),"processed":len(recs)})
        self.assertEqual(s["schema"],SCHEMA)
        self.assertEqual(s["privacy"],{"min_count":5,"min_sessions":5,"cross_artifact":"joint-v1"})
        # Pi pooled within 'full' capture kind with Claude into Other (66 inputs, 11 sessions)
        src_map={r["harness"]:(r["inputs"],r["sessions"]) for r in s["sources"]}
        self.assertNotIn("Pi",src_map)
        self.assertNotIn("Claude",src_map)
        self.assertEqual(src_map["Antigravity"],(12,6))
        self.assertEqual(src_map["Other"],(66,11))
        # Formal: inputs=30, sessions=10, history_only=20 disclosed, model_check_activity=2 -> None
        self.assertEqual(s["formal"],{"inputs":30,"sessions":10,"history_only":20,"model_check_activity":None})
        # Sub-k cells suppressed; row and col complementary suppression applied
        self.assertIsNone(s["by_intent"]["hypothesis"]["no_response"])
        self.assertIsNone(s["by_intent"]["experimental_design"]["no_response"])
        # JSON round-trip with allow_nan=False and substantive comparison with None cells
        raw_json=json.dumps(s,allow_nan=False)
        s_copy=json.loads(raw_json)
        s_copy["generated_at"]="2026-12-27T00:00:00Z"
        s_copy["coverage"]["discovered"]+=1
        s_copy["coverage"]["processed"]+=1
        self.assertTrue(snapshots_substantively_equal(s,s_copy))
        validate_semantic(s_copy)

        # 3. Tool_activity / verification_activity / other_tool coupling:
        #    other_tool = 2 < 5 suppresses verification_activity (and triggers col complementary suppression).
        ot_recs=[]
        for i in range(8):
            turns=[("hypothesis","verification_like"),("correction","verification_like"),("correction","tool_activity")]
            if i<2:turns.append(("hypothesis","tool_activity")) # other_tool = 2 < 5
            ot_recs.append(mk(f"ot{i}","Claude","full",turns))
        s_ot=aggregate_semantic(ot_recs,{"discovered":8,"processed":8})
        validate_semantic(s_ot)
        self.assertIsNone(s_ot["by_intent"]["hypothesis"]["verification_activity"])
        self.assertIsNone(s_ot["by_intent"]["correction"]["verification_activity"])

        # 4. Formal complementary residual suppression when inputs - history_only < 5
        fm_recs=[mk(f"fh{i}","Claude History","history_only",[("question","not_observable")]*4,fi=4) for i in range(5)]
        fm_recs+=[mk(f"ff{i}","Claude","full",[("question","response_only")]*2,fi=1,fmc=0) for i in range(2)]
        s_fm=aggregate_semantic(fm_recs,{"discovered":7,"processed":7})
        validate_semantic(s_fm)
        self.assertEqual(s_fm["formal"]["inputs"],22)
        self.assertEqual(s_fm["formal"]["sessions"],7)
        self.assertIsNone(s_fm["formal"]["history_only"])

        # 5. Formal small total (< min_count or < min_sessions) suppresses both sub-counts to None.
        small_fm=[mk(f"sf{i}","Claude","full",[("question","response_only")],fi=1 if i==0 else 0,fmc=1 if i==0 else 0) for i in range(5)]
        s_sfm=aggregate_semantic(small_fm,{"discovered":5,"processed":5})
        validate_semantic(s_sfm)
        self.assertEqual(s_sfm["formal"],{"inputs":1,"sessions":1,"history_only":None,"model_check_activity":None})

        # 6. Negative validation tests for semantic-v3
        def mutated(fn):
            m=copy.deepcopy(s);fn(m);return m
        bad_cases=[
            mutated(lambda d:d["privacy"].update({"min_count":4})),
            mutated(lambda d:d["privacy"].update({"min_sessions":4})),
            mutated(lambda d:d["privacy"].update({"cross_artifact":"other"})),
            mutated(lambda d:d["privacy"].update({"extra":1})),
            mutated(lambda d:d.pop("privacy")),
            mutated(lambda d:d["by_intent"]["hypothesis"].update({"no_response":2})), # sub-k cell
            mutated(lambda d:d["by_intent"]["correction"].update({"tool_activity":None})), # tool None, ver int
            mutated(lambda d:d["by_intent"]["correction"].update({"verification_activity":18})), # other_tool = 20-18 = 2 < 5
            mutated(lambda d:d["by_intent"]["correction"].update({"tool_activity":None,"verification_activity":None})), # single None in tool_activity/verification_activity cols with disclosed>0
            mutated(lambda d:d["formal"].update({"model_check_activity":2})), # sub-k formal cell
            mutated(lambda d:d["formal"].update({"history_only":28})), # formal residual 2 < 5
            mutated(lambda d:d["sources"].append({"harness":"Pi","inputs":1,"sessions":1})), # sub-k source
            mutated(lambda d:d["sources"][-1].update({"inputs":1,"sessions":1})), # sub-k Other alongside other sources
            mutated(lambda d:d["sources"][0].update({"harness":"UnknownHarness"})), # invalid harness
        ]
        # Also test sub-k row residual (disclosed=30 > 0, 2 nulls, row_res=3 < 5)
        bad_row_res=copy.deepcopy(s)
        bad_row_res["intents"]["correction"]-=13
        bad_row_res["intents"]["question"]+=13
        bad_row_res["followthrough"]["response_only"]-=13
        bad_cases.append(bad_row_res)
        # Also test sub-k column residual (col history_only: disclosed=30 > 0, 2 nulls, col_res=3 < 5)
        bad_col_res=copy.deepcopy(s)
        bad_col_res["followthrough"]["history_only"]-=17
        bad_col_res["intents"]["hypothesis"]-=17
        bad_col_res["intents"]["question"]+=17
        bad_cases.append(bad_col_res)
        # Also test non-null formal sub-count when formal.inputs < min_count
        bad_small_fm=copy.deepcopy(s_sfm)
        bad_small_fm["formal"]["history_only"]=0
        bad_cases.append(bad_small_fm)

        for idx,bad in enumerate(bad_cases):
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                validate_semantic(bad)
        # Reject invalid min_count / min_sessions passed to aggregate_semantic
        with self.assertRaises(ValueError):
            aggregate_semantic([],{"discovered":0},min_count=4)
        with self.assertRaises(ValueError):
            aggregate_semantic([],{"discovered":0},min_sessions=4)

        # 7. Single-null zero-cell subtraction leak regression:
        #    A row with only one positive cell (hypothesis.no_response=2) and all other cells 0
        #    must ALSO suppress a zero-valued cell in an active column so null_add >= 2, null_col >= 2!
        zero_recs=[mk(f"zc{i}","Claude","full",[
            ("correction","tool_activity"),("correction","response_only"),
            ("implementation","tool_activity"),("implementation","response_only"),
        ]) for i in range(8)]
        zero_recs+=[mk(f"zh{i}","Claude","full",[("hypothesis","no_response")]) for i in range(2)]
        s_zero=aggregate_semantic(zero_recs,{"discovered":len(zero_recs),"processed":len(zero_recs)})
        validate_semantic(s_zero)
        hyp_nulls=sum(1 for q in FOLLOW[:-1] if s_zero["by_intent"]["hypothesis"][q] is None)
        self.assertGreaterEqual(hyp_nulls,2)
        nr_nulls=sum(1 for k in INTERVENTIONS if s_zero["by_intent"][k]["no_response"] is None)
        self.assertGreaterEqual(nr_nulls,2)
        # Forged snapshot with disclosed==0 and single null cell in an active multi-col/row table is rejected!
        forged_single_null=copy.deepcopy(s_zero)
        for k in INTERVENTIONS:
            for q in FOLLOW:
                forged_single_null["by_intent"][k][q]=0
        forged_single_null["by_intent"]["correction"]["tool_activity"]=8
        forged_single_null["by_intent"]["correction"]["response_only"]=8
        forged_single_null["by_intent"]["implementation"]["tool_activity"]=8
        forged_single_null["by_intent"]["implementation"]["response_only"]=8
        forged_single_null["by_intent"]["hypothesis"]["no_response"]=None  # single null in row & col with disclosed=0!
        with self.assertRaises(ValueError):
            validate_semantic(forged_single_null)
