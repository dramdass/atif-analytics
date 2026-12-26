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
