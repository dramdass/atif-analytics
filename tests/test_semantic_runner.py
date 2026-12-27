import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from atif_analytics.semantic_runner import refresh_semantic,read_ready_flow,publish_semantic
from atif_analytics.flow import validate_flow

class Fake:
    def __init__(self,python):pass
    def scores(self,texts):return [{"topic":["other",.40,.01],"intent":["other",.40,.01]} for _ in texts]
    def close(self):pass

def write(p,data):p.write_text(json.dumps(data))
def run_file(path,sid,text="Build a prototype"):
    write(path,{"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":[{"source":"user","step_id":1,"message":text}]})

class RunnerTests(unittest.TestCase):
    def test_resume_keeps_last_complete_until_all_sources_processed(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"private";state.mkdir();a=d/"a.json";b=d/"b.json";run_file(a,"a");run_file(b,"b")
            cfg=d/"config.json";write(cfg,{"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(a),str(b)]}],"semantic":{"python":"fixture"}})
            previous={"inputs":0,"marker":"existing"}
            for name in ("semantic-snapshot.json","flow-snapshot.json"):write(state/name,previous)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                s=refresh_semantic(cfg,1)
                self.assertEqual(s["coverage"]["pending"],1)
                self.assertIsNone(read_ready_flow(state,s))
                self.assertEqual(json.loads((state/"semantic-snapshot.json").read_text()),previous)
                self.assertEqual(json.loads((state/"flow-snapshot.json").read_text()),previous)
                self.assertTrue((state/"semantic-work-cache.json").exists())
                t=refresh_semantic(cfg,1)
                self.assertEqual(t["coverage"]["pending"],0)
                self.assertEqual(t["inputs"],2)
                flow=read_ready_flow(state,t);self.assertIsNotNone(flow);validate_flow(flow,t)
                self.assertEqual(json.loads((state/"semantic-snapshot.json").read_text()),t)
                # Changing a configured source creates a new pending/failed
                # scan; the prior paired complete snapshot remains untouched.
                b.write_text("{invalid")
                failed=refresh_semantic(cfg,2)
                self.assertEqual(failed["coverage"]["failed"],1)
                self.assertEqual(json.loads((state/"semantic-snapshot.json").read_text()),t)
                self.assertEqual(json.loads((state/"flow-snapshot.json").read_text()),flow)
    def test_smaller_complete_census_is_review_candidate_only(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";a=d/"a.json";b=d/"b.json";run_file(a,"a");run_file(b,"b")
            cfg=d/"config.json";write(cfg,{"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(d/"[ab].json")]}],"semantic":{"python":"fixture"}})
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                before=refresh_semantic(cfg);b.unlink();after=refresh_semantic(cfg)
            self.assertEqual(after["inputs"],1)
            self.assertEqual(json.loads((state/"semantic-snapshot.json").read_text()),before)
            self.assertEqual(json.loads((state/"candidate-semantic-snapshot.json").read_text()),after)
            self.assertIsNone(read_ready_flow(state,after))
            validate_flow(json.loads((state/"candidate-flow-snapshot.json").read_text()),after)
    def test_missing_or_partial_flow_cannot_publish(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);a=d/"a.json";run_file(a,"a");cfg=d/"config.json"
            write(cfg,{"state_dir":str(d/"state"),"sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],"semantic":{"python":"fixture"}})
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                s=refresh_semantic(cfg,1)
            with patch("atif_analytics.semantic_runner.subprocess.check_output",side_effect=AssertionError("network must not run")):
                self.assertEqual(publish_semantic(s,"user/repo","user",None),"matching flow snapshot unavailable; public snapshot retained")

    def test_settle_seconds_skips_active_files_across_scans_and_keeps_mutation_guard(self):
        import os,time
        from atif_analytics.cli import refresh
        from atif_analytics.project import refresh_projects
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";cfg=d/"config.json"
            old_ts=time.time()-300
            settled=[]
            for i in range(5):
                f=d/f"s{i}.json"
                run_file(f,f"s{i}","Build Example Project prototype")
                os.utime(f,(old_ts,old_ts))
                settled.append(f)
            active_file=d/"live.json"
            run_file(active_file,"live","Active transcript mutating now")
            config={
                "state_dir":str(state),
                "settle_seconds":60,
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(d/"*.json")]}],
                "semantic":{"python":"fixture"},
                "projects":{"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]},
            }
            write(cfg,config)
            # Active file mutating mid-scan must not evict settled files or livelock.
            orig_traj=__import__("atif_analytics.adapters",fromlist=["trajectories"]).trajectories
            def mutate_active(path,fmt,**kwargs):
                run_file(active_file,"live","Active transcript still mutating")
                yield from orig_traj(path,fmt,**kwargs)
            with patch("atif_analytics.cli.trajectories",mutate_active):
                lex=refresh(cfg,10)
            self.assertEqual(lex["coverage"]["pending"],0)
            self.assertEqual(lex["inputs"],5)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake),patch("atif_analytics.semantic_runner.trajectories",mutate_active):
                sem=refresh_semantic(cfg,10)
            self.assertEqual(sem["coverage"]["pending"],0)
            self.assertEqual(sem["inputs"],5)
            self.assertIsNotNone(read_ready_flow(state,sem))
            proj=refresh_projects(config,sem)
            self.assertEqual(proj["projects"][0]["sessions"],5)
            # Negative control: a settled file that mutates mid-scan MUST still be caught.
            def mutate_settled(path,fmt,**kwargs):
                yield from orig_traj(path,fmt,**kwargs)
                if path==settled[0].resolve():
                    run_file(settled[0],"s0","Mutated mid-scan")
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake),patch("atif_analytics.semantic_runner.trajectories",mutate_settled):
                # Force re-processing of settled[0] by touching it earlier within settled window.
                os.utime(settled[0],(old_ts+10,old_ts+10))
                raced=refresh_semantic(cfg,10)
            self.assertGreater(raced["coverage"]["pending"],0)
            self.assertEqual(json.loads((state/"semantic-snapshot.json").read_text()),sem)

    def test_cached_file_becoming_active_retains_without_shrinking_and_defers_brand_new(self):
        import os,time
        from atif_analytics.cli import refresh
        from atif_analytics.project import refresh_projects
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";cfg=d/"config.json"
            base_now_ns=time.time_ns()
            old_ts=base_now_ns/1e9-300
            settled=[]
            for i in range(5):
                f=d/f"s{i}.json"
                run_file(f,f"s{i}","Build Example Project prototype")
                os.utime(f,(old_ts,old_ts))
                settled.append(f)
            config={
                "state_dir":str(state),
                "settle_seconds":60,
                "max_file_bytes":65536,
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(d/"*.json")]}],
                "semantic":{"python":"fixture"},
                "projects":{"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]},
            }
            write(cfg,config)
            # Initial settled scan populates cache.json, semantic-cache.json, and project-cache.json.
            lex0=refresh(cfg,10,now_ns=base_now_ns)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem0=refresh_semantic(cfg,10,now_ns=base_now_ns)
            proj0=refresh_projects(config,sem0,now_ns=base_now_ns)
            self.assertEqual((lex0["inputs"],lex0["sessions"],lex0["coverage"]["pending"]),(5,5,0))
            self.assertEqual((sem0["inputs"],sem0["sessions"],sem0["coverage"]["pending"]),(5,5,0))
            self.assertEqual(proj0["projects"][0]["sessions"],5)
            # Already-cached s0.json becomes active (mtime = now, new turn added) AND a brand-new active file appears.
            write(settled[0],{"schema_version":"ATIF-v1.8","trajectory_id":"s0","steps":[
                {"source":"user","step_id":1,"message":"Build Example Project prototype"},
                {"source":"user","step_id":2,"message":"Fix Example Project second turn"},
            ]})
            brand_new=d/"brand_new.json"
            run_file(brand_new,"brand-new","Build Example Project new active session")
            scan2_ns=time.time_ns()
            # Neither refresh nor refresh_semantic should re-read active s0.json or brand_new.json.
            orig_traj=__import__("atif_analytics.adapters",fromlist=["trajectories"]).trajectories
            read_paths=[]
            def spy_traj(path,fmt,**kwargs):
                read_paths.append(Path(path).resolve())
                self.assertEqual(kwargs.get("max_bytes"),65536)
                yield from orig_traj(path,fmt,**kwargs)
            with patch("atif_analytics.cli.trajectories",spy_traj):
                lex1=refresh(cfg,10,now_ns=scan2_ns)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake),patch("atif_analytics.semantic_runner.trajectories",spy_traj):
                sem1=refresh_semantic(cfg,10,now_ns=scan2_ns)
            proj1=refresh_projects(config,sem1,now_ns=scan2_ns)
            self.assertNotIn(settled[0].resolve(),read_paths)
            self.assertNotIn(brand_new.resolve(),read_paths)
            # Corpus did NOT shrink; cached s0.json retained, brand_new.json deferred.
            self.assertEqual((lex1["inputs"],lex1["sessions"],lex1["coverage"]["pending"]),(5,5,0))
            self.assertEqual((sem1["inputs"],sem1["sessions"],sem1["coverage"]["pending"]),(5,5,0))
            self.assertIsNotNone(read_ready_flow(state,sem1))
            self.assertEqual(proj1["projects"][0]["sessions"],5)
            # Negative control: a settled file (s1.json) mutating mid-scan STILL triggers pending.
            def mutate_cached_settled(path,fmt,**kwargs):
                yield from orig_traj(path,fmt,**kwargs)
            s2_settled=d/"s5.json"
            run_file(s2_settled,"s5","Build Example Project settled")
            os.utime(s2_settled,(old_ts,old_ts))
            def mutate_s1_mid_scan(path,fmt,**kwargs):
                yield from orig_traj(path,fmt,**kwargs)
                if Path(path).resolve()==s2_settled.resolve():
                    run_file(settled[1],"s1","Settled file mutated mid-scan")
            with patch("atif_analytics.cli.trajectories",mutate_s1_mid_scan):
                raced_lex=refresh(cfg,10,now_ns=scan2_ns)
            self.assertGreater(raced_lex["coverage"]["pending"],0)
            # Restore s1.json to settled and advance scan_now past settle_seconds: s0.json's new turn + brand_new.json are now ingested.
            os.utime(settled[1],(old_ts,old_ts))
            scan3_ns=time.time_ns()+120*1_000_000_000
            lex2=refresh(cfg,10,now_ns=scan3_ns)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem2=refresh_semantic(cfg,10,now_ns=scan3_ns)
            self.assertEqual((lex2["inputs"],lex2["sessions"],lex2["coverage"]["pending"]),(8,7,0))
            self.assertEqual((sem2["inputs"],sem2["sessions"],sem2["coverage"]["pending"]),(8,7,0))

    def test_run_semantic_status_order_and_paired_publish_gate(self):
        import io,sys
        from contextlib import redirect_stdout
        from atif_analytics.cli import main,run_semantic
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";a=d/"a.json";b=d/"b.json";run_file(a,"a");run_file(b,"b")
            cfg=d/"config.json"
            write(cfg,{
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(a),str(b)]}],
                "publish":{"repo":"user/repo","user":"user"},
                "semantic":{"enabled":True,"python":"fixture","publish_paired":True},
                "projects":{"publish":True,"public":{"example":{"aliases":["prototype"]}},"publish_ids":["example"]},
            })
            # Incomplete semantic scan with projects.publish=True reports incomplete semantic scan,
            # NOT the misleading "matching project aggregate unavailable" message.
            buf=io.StringIO()
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake),patch("atif_analytics.semantic_runner.publish_semantic",side_effect=AssertionError("must not publish")),redirect_stdout(buf):
                msg,sem=run_semantic(str(cfg),1,True)
            self.assertEqual(msg,"incomplete semantic scan; public snapshot retained")
            self.assertEqual(sem["coverage"]["pending"],1)
            self.assertIn("incomplete semantic scan; public snapshot retained",buf.getvalue())
            self.assertNotIn("matching project aggregate unavailable",buf.getvalue())
            # Paired gate in `refresh --publish`: when semantic is incomplete, lexical publish must not drift ahead.
            buf=io.StringIO()
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","2","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=AssertionError("lexical publish must wait for paired semantic")), \
                 patch("atif_analytics.semantic_runner.EmbedClient",Fake), \
                 patch("atif_analytics.semantic_runner.refresh_semantic",return_value={"inputs":1,"sessions":1,"coverage":{"discovered":2,"processed":1,"failed":0,"skipped":0,"pending":1}}), \
                 redirect_stdout(buf):
                main()
            self.assertIn("incomplete semantic scan; public snapshot retained",buf.getvalue())
            self.assertIn("paired semantic snapshot not ready; public snapshot retained",buf.getvalue())
            # Lexical/semantic corpus count mismatch must block BOTH publish_semantic and lexical publish.
            buf=io.StringIO()
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","2","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=AssertionError("mismatched lexical publish must be blocked")), \
                 patch("atif_analytics.semantic_runner.publish_semantic",side_effect=AssertionError("mismatched semantic publish must be blocked")), \
                 patch("atif_analytics.semantic_runner.refresh_semantic",return_value={"inputs":1,"sessions":1,"coverage":{"discovered":1,"processed":1,"failed":0,"skipped":0,"pending":0}}), \
                 patch("atif_analytics.semantic_runner.read_ready_flow",return_value={"flow":"ok"}), \
                 patch("atif_analytics.project.refresh_projects",return_value={"projects":[]}), \
                 redirect_stdout(buf):
                main()
            self.assertIn("lexical and semantic corpus differ",buf.getvalue())
            self.assertIn("paired semantic snapshot not ready; public snapshot retained",buf.getvalue())
            # Even if run_semantic reports unchanged, mismatched counts block lexical publish in main().
            buf=io.StringIO()
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","2","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=AssertionError("mismatched lexical publish must be blocked")), \
                 patch("atif_analytics.cli.run_semantic",return_value=("paired aggregate unchanged",{"inputs":1,"sessions":2})), \
                 redirect_stdout(buf):
                main()
            self.assertIn("paired semantic snapshot not ready; public snapshot retained",buf.getvalue())
            # When paired semantic is active, cli.publish is NOT called separately;
            # instead public_snapshot is passed to run_semantic for a single atomic commit.
            seen_pub=[]
            def fake_run_sem(*args,**kwargs):
                seen_pub.append(kwargs.get("public_snapshot"))
                return "published paired semantic and flow aggregates",{"inputs":2,"sessions":2}
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","2","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=AssertionError("paired gate must not issue second lexical publish")), \
                 patch("atif_analytics.cli.run_semantic",side_effect=fake_run_sem), \
                 redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(len(seen_pub),1)
            self.assertEqual((seen_pub[0]["inputs"],seen_pub[0]["sessions"]),(2,2))
            # run_semantic holds semantic.lock across refresh_semantic + read_ready_flow + refresh_projects.
            import fcntl
            from atif_analytics.safe_io import open_lock_file
            lock_held=[]
            def check_lock(c,s,**kwargs):
                with open_lock_file(state/"semantic.lock") as probe:
                    try:
                        fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        lock_held.append(False)
                    except BlockingIOError:
                        lock_held.append(True)
                return {"projects":[]}
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake), \
                 patch("atif_analytics.project.refresh_projects",side_effect=check_lock), \
                 redirect_stdout(io.StringIO()):
                run_semantic(str(cfg),10,False)
            self.assertEqual(lock_held,[True])

    def test_atomic_four_file_paired_publish_and_locks(self):
        import base64,fcntl,io,sys
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from atif_analytics.cli import main
        from atif_analytics.safe_io import open_lock_file
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";traces=d/"traces";traces.mkdir();cfg=d/"config.json"
            for i in range(5):
                run_file(traces/f"s{i}.json",f"s{i}","Build Example Project prototype")
            write(cfg,{
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],
                "publish":{"repo":"user/repo","user":"user"},
                "semantic":{"enabled":True,"python":"fixture","publish_paired":True},
                "projects":{"publish":True,"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]},
            })
            api_calls=[];timeouts=[];lock_states=[]
            blob_seq=[0]
            def check_locks():
                held=[]
                for name in ("refresh.lock","semantic.lock"):
                    with open_lock_file(state/name) as probe:
                        try:
                            fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            held.append(False)
                        except BlockingIOError:
                            held.append(True)
                lock_states.append(tuple(held))
            def fake_check_output(cmd,**kwargs):
                timeouts.append(kwargs.get("timeout"))
                check_locks()
                return "tok\n"
            def fake_run(cmd,**kwargs):
                timeouts.append(kwargs.get("timeout"))
                check_locks()
                path=cmd[2]
                method=cmd[cmd.index("--method")+1] if "--method" in cmd else "GET"
                body=json.loads(kwargs["input"]) if kwargs.get("input") else None
                api_calls.append((method,path,body))
                if path=="user":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"login":"user"}),stderr="")
                if path=="repos/user/repo":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"owner":{"login":"user"},"default_branch":"main"}),stderr="")
                if path=="repos/user/repo/git/refs/heads/main" and method=="GET":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"head123"}}),stderr="")
                if path=="repos/user/repo/git/commits/head123":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"tree":{"sha":"tree123"}}),stderr="")
                if path.startswith("repos/user/repo/contents/"):
                    return SimpleNamespace(returncode=1,stdout="",stderr="HTTP 404")
                if path=="repos/user/repo/git/blobs":
                    blob_seq[0]+=1
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":f"blob{blob_seq[0]}"}),stderr="")
                if path=="repos/user/repo/git/trees":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"newtree"}),stderr="")
                if path=="repos/user/repo/git/commits":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"newcommit"}),stderr="")
                if path=="repos/user/repo/git/refs/heads/main" and method=="PATCH":
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"newcommit"}}),stderr="")
                raise AssertionError(f"unexpected gh api call: {method} {path}")
            buf=io.StringIO()
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","10","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=AssertionError("must not call cli.publish separately")), \
                 patch("atif_analytics.semantic_runner.EmbedClient",Fake), \
                 patch("atif_analytics.semantic_runner.subprocess.check_output",side_effect=fake_check_output), \
                 patch("atif_analytics.semantic_runner.subprocess.run",side_effect=fake_run), \
                 redirect_stdout(buf):
                main()
            self.assertIn("published paired semantic and flow aggregates",buf.getvalue())
            # Exactly one atomic tree, one commit, and one PATCH containing all 4 files.
            tree_calls=[b for m,p,b in api_calls if p=="repos/user/repo/git/trees"]
            commit_calls=[b for m,p,b in api_calls if p=="repos/user/repo/git/commits"]
            patch_calls=[b for m,p,b in api_calls if m=="PATCH"]
            self.assertEqual((len(tree_calls),len(commit_calls),len(patch_calls)),(1,1,1))
            tree_paths={entry["path"] for entry in tree_calls[0]["tree"]}
            self.assertEqual(tree_paths,{
                "data/public-snapshot.json",
                "data/semantic-snapshot.json",
                "data/flow-snapshot.json",
                "data/project-snapshot.json",
            })
            # Both refresh.lock and semantic.lock were held exclusively during every gh call.
            self.assertTrue(lock_states and all(s==(True,True) for s in lock_states))
            # Explicit 60s timeout on every gh subprocess call.
            self.assertTrue(timeouts and all(t==60 for t in timeouts))

    def test_noop_coverage_only_publish_suppressed_and_real_changes_published(self):
        import base64,copy
        from types import SimpleNamespace
        from atif_analytics.cli import publish,refresh
        from atif_analytics.project import refresh_projects
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";traces=d/"traces";traces.mkdir();cfg=d/"config.json"
            for i in range(5):
                run_file(traces/f"s{i}.json",f"s{i}","Build Example Project prototype")
            config={
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],
                "semantic":{"python":"fixture"},
                "projects":{"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]},
            }
            write(cfg,config)
            pub1=refresh(cfg,20)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem1=refresh_semantic(cfg,20)
            flow1=read_ready_flow(state,sem1)
            proj1=refresh_projects(config,sem1)
            # Add a zero-human-input session file: coverage.discovered and processed increment
            # from 5 -> 6, digests & generated_at change, but all aggregate metrics are identical!
            write(traces/"empty_subagent.json",{"schema_version":"ATIF-v1.8","trajectory_id":"empty-sub","steps":[{"source":"agent","step_id":1,"message":"subagent only"}]})
            pub2=refresh(cfg,20)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem2=refresh_semantic(cfg,20)
            flow2=read_ready_flow(state,sem2)
            proj2=refresh_projects(config,sem2)
            self.assertEqual(pub1["coverage"]["discovered"],5)
            self.assertEqual(pub2["coverage"]["discovered"],6)
            self.assertNotEqual(flow1["semantic_digest"],flow2["semantic_digest"])
            # 1. cli.publish() skips commit when only coverage.discovered/processed changed.
            def make_remote(files):
                writes=[]
                def fake_run(cmd,**kwargs):
                    path=cmd[2]
                    method=cmd[cmd.index("--method")+1] if "--method" in cmd else "GET"
                    if method in ("PUT","POST","PATCH"):
                        writes.append((method,path))
                    if path=="user":return SimpleNamespace(returncode=0,stdout=json.dumps({"login":"user"}),stderr="")
                    if path=="repos/user/repo":return SimpleNamespace(returncode=0,stdout=json.dumps({"owner":{"login":"user"},"default_branch":"main"}),stderr="")
                    if path=="repos/user/repo/git/refs/heads/main" and method=="GET":return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"h1"}}),stderr="")
                    if path=="repos/user/repo/git/commits/h1":return SimpleNamespace(returncode=0,stdout=json.dumps({"tree":{"sha":"t1"}}),stderr="")
                    if path.startswith("repos/user/repo/contents/"):
                        rel=path.removeprefix("repos/user/repo/contents/").split("?",1)[0]
                        if method=="GET":
                            if rel not in files:return SimpleNamespace(returncode=1,stdout="",stderr="HTTP 404")
                            raw=base64.b64encode(json.dumps(files[rel]).encode()).decode()
                            return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"oldsha","content":raw}),stderr="")
                        return SimpleNamespace(returncode=0,stdout=json.dumps({"commit":{"sha":"c2"}}),stderr="")
                    if path=="repos/user/repo/git/blobs":return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"b1"}),stderr="")
                    if path=="repos/user/repo/git/trees":return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"t2"}),stderr="")
                    if path=="repos/user/repo/git/commits":return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"c2"}),stderr="")
                    if method=="PATCH":return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"c2"}}),stderr="")
                    raise AssertionError(f"unexpected call {method} {path}")
                return fake_run,writes
            run_fn,writes=make_remote({"data/public-snapshot.json":pub1})
            with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"),patch("atif_analytics.cli.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish(pub2,"user/repo","user"),"aggregate unchanged; public snapshot retained")
            self.assertEqual(writes,[])
            # 2. publish_semantic() skips commit when all 4 snapshots differ only in discovered/processed + digests.
            remote4={
                "data/public-snapshot.json":pub1,
                "data/semantic-snapshot.json":sem1,
                "data/flow-snapshot.json":flow1,
                "data/project-snapshot.json":proj1,
            }
            run_fn,writes=make_remote(remote4)
            with patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="tok"),patch("atif_analytics.semantic_runner.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish_semantic(sem2,"user/repo","user",flow2,proj2,public=pub2),"aggregate unchanged; public snapshot retained")
            self.assertEqual(writes,[])
            # 3. Changing `skipped` count DOES publish (both publish and publish_semantic).
            pub_skip=copy.deepcopy(pub2)
            pub_skip["coverage"]={"discovered":7,"processed":6,"failed":0,"skipped":1,"pending":0}
            run_fn,writes=make_remote({"data/public-snapshot.json":pub1})
            with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"),patch("atif_analytics.cli.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish(pub_skip,"user/repo","user"),"published aggregate snapshot")
            self.assertEqual(len(writes),1)
            # 4. Prior remote snapshot with failed > 0 DOES publish when new snapshot has failed == 0.
            prev_failed=copy.deepcopy(pub1)
            prev_failed["coverage"]={"discovered":6,"processed":5,"failed":1,"skipped":0,"pending":0}
            run_fn,writes=make_remote({"data/public-snapshot.json":prev_failed})
            with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"),patch("atif_analytics.cli.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish(pub2,"user/repo","user"),"published aggregate snapshot")
            self.assertEqual(len(writes),1)
            # 5. Missing remote file (404) DOES publish.
            run_fn,writes=make_remote({})
            with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"),patch("atif_analytics.cli.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish(pub2,"user/repo","user"),"published aggregate snapshot")
            self.assertEqual(len(writes),1)
            # Missing one file in paired publish_semantic (e.g. public-snapshot.json missing) DOES publish.
            partial_remote={k:v for k,v in remote4.items() if k!="data/public-snapshot.json"}
            run_fn,writes=make_remote(partial_remote)
            with patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="tok"),patch("atif_analytics.semantic_runner.subprocess.run",side_effect=run_fn):
                self.assertEqual(publish_semantic(sem2,"user/repo","user",flow2,proj2,public=pub2),"published paired semantic and flow aggregates")
            self.assertTrue(any(m=="PATCH" for m,_ in writes))

    def test_ipc_timeout_respawn_no_desync_and_bounded_cap(self):
        import os,subprocess,sys,time
        from atif_analytics.semantic import EmbedClient,ResidualClient
        from atif_analytics import semantic_runner
        orig_popen=subprocess.Popen
        # 1. File 1 hangs worker -> worker killed -> fresh worker respawned for files 2 & 3 with exact labels!
        script=(
            'import json,sys,time\n'
            'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
            'for line in sys.stdin:\n'
            '    req=json.loads(line)\n'
            '    texts=req["texts"]\n'
            '    if any("TRIGGER_HANG" in t for t in texts):\n'
            '        time.sleep(10)\n'
            '    out=[]\n'
            '    for t in texts:\n'
            '        topic="inference" if "MARKER_INF" in t else "cloud" if "MARKER_CLD" in t else "other"\n'
            '        out.append({"topic":[topic,0.92,0.30],"intent":["implementation",0.90,0.25]})\n'
            '    sys.stdout.write(json.dumps({"req_id":req["req_id"],"result":out})+"\\n"); sys.stdout.flush()\n'
        )
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";traces=d/"traces";traces.mkdir();cfg=d/"config.json"
            f1=traces/"f1.json";f2=traces/"f2.json";f3=traces/"f3.json"
            run_file(f1,"s1","TRIGGER_HANG ambiguous one two three four")
            run_file(f2,"s2","MARKER_INF alpha beta gamma delta")
            run_file(f3,"s3","MARKER_CLD epsilon zeta eta theta")
            # Control mtime order so f1 runs FIRST (most recent), then f2, then f3.
            now=time.time()
            os.utime(f1,(now,now))
            os.utime(f2,(now-10,now-10))
            os.utime(f3,(now-20,now-20))
            write(cfg,{"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],"semantic":{"python":sys.executable}})
            spawns=[]
            def make_embed(python):
                spawns.append(python)
                with patch("atif_analytics.semantic.subprocess.Popen",side_effect=lambda cmd,**kw:orig_popen([sys.executable,"-c",script],**kw)):
                    return EmbedClient(python,timeout=0.2,startup_timeout=2.0)
            with patch("atif_analytics.semantic_runner.EmbedClient",side_effect=make_embed):
                s=refresh_semantic(cfg,10)
            self.assertEqual(len(spawns),2)
            self.assertEqual((s["coverage"]["failed"],s["coverage"]["processed"],s["coverage"]["pending"]),(1,2,0))
            # Verify f2 got inference and f3 got cloud with ZERO desync poisoning!
            self.assertEqual(s["topics"]["inference"],1)
            self.assertEqual(s["topics"]["cloud"],1)
            # 2. Bounded respawn cap prevents infinite loops when a model hangs on every file.
            d2=Path(d)/"cap";d2.mkdir();traces2=d2/"traces";traces2.mkdir();state2=d2/"state";cfg2=d2/"config.json"
            for i in range(semantic_runner.MAX_WORKER_RESPAWNS+3):
                run_file(traces2/f"b{i}.json",f"b{i}","TRIGGER_HANG broken model test")
            write(cfg2,{"state_dir":str(state2),"sources":[{"format":"atif","harness":"ATIF","globs":[str(traces2/"*.json")]}],"semantic":{"python":sys.executable}})
            cap_spawns=[]
            def make_broken(python):
                cap_spawns.append(python)
                with patch("atif_analytics.semantic.subprocess.Popen",side_effect=lambda cmd,**kw:orig_popen([sys.executable,"-c",script],**kw)):
                    return EmbedClient(python,timeout=0.15,startup_timeout=2.0)
            with patch("atif_analytics.semantic_runner.EmbedClient",side_effect=make_broken):
                s2=refresh_semantic(cfg2,20)
            self.assertEqual(len(cap_spawns),1+semantic_runner.MAX_WORKER_RESPAWNS)
            self.assertEqual(s2["coverage"]["failed"],1+semantic_runner.MAX_WORKER_RESPAWNS)
            self.assertEqual(s2["coverage"]["pending"],2)
            # 3. Residual worker timeout/death respawns cleanly for subsequent files.
            res_script=(
                'import json,sys,time\n'
                'sys.stdout.write(json.dumps({"ready":True})+"\\n"); sys.stdout.flush()\n'
                'for line in sys.stdin:\n'
                '    req=json.loads(line)\n'
                '    if any("RES_HANG" in t for t in req["texts"]):\n'
                '        time.sleep(10)\n'
                '    sys.stdout.write(json.dumps({"req_id":req["req_id"],"result":["career" for _ in req["texts"]]})+"\\n"); sys.stdout.flush()\n'
            )
            d3=Path(d)/"res";d3.mkdir();traces3=d3/"traces";traces3.mkdir();state3=d3/"state";cfg3=d3/"config.json"
            r1=traces3/"r1.json";r2=traces3/"r2.json"
            run_file(r1,"r1","RES_HANG qzxv plmk")
            run_file(r2,"r2","qzxv plmk second")
            os.utime(r1,(now,now));os.utime(r2,(now-10,now-10))
            write(cfg3,{
                "state_dir":str(state3),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(traces3/"*.json")]}],
                "semantic":{"python":sys.executable,"residual":{"enabled":True,"python":sys.executable,"model_path":"/unused"}},
            })
            res_spawns=[]
            def make_res(python,model_path):
                res_spawns.append((python,model_path))
                with patch("atif_analytics.semantic.subprocess.Popen",side_effect=lambda cmd,**kw:orig_popen([sys.executable,"-c",res_script],**kw)):
                    return ResidualClient(python,model_path,timeout=0.15,startup_timeout=2.0)
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake),patch("atif_analytics.semantic_runner.ResidualClient",side_effect=make_res):
                s3=refresh_semantic(cfg3,10)
            self.assertEqual(len(res_spawns),2)
            self.assertEqual((s3["coverage"]["failed"],s3["coverage"]["processed"]),(1,1))
            self.assertEqual(s3["topics"]["career"],1)

    def test_refresh_and_publish_semantic_gated_on_paired_privacy_audit(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);state=d/"state";traces=d/"traces";traces.mkdir();cfg=d/"config.json"
            for i in range(5):
                run_file(traces/f"s{i}.json",f"s{i}","Build a prototype")
            write(cfg,{"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],"semantic":{"python":"fixture"}})
            # 1. refresh_semantic raises ValueError and does NOT write snapshots if paired_privacy_audit fails.
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake), \
                 patch("atif_analytics.semantic_runner.paired_privacy_audit",return_value={"ok":False,"min_count":5,"findings":[{"kind":"mock"}]}):
                with self.assertRaisesRegex(ValueError,"paired privacy audit failed"):
                    refresh_semantic(cfg,10)
            self.assertFalse((state/"semantic-snapshot.json").exists())
            self.assertFalse((state/"flow-snapshot.json").exists())
            # Normal refresh succeeds.
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                s=refresh_semantic(cfg,10)
            f=read_ready_flow(state,s)
            self.assertIsNotNone(f)
            # 2. publish_semantic raises ValueError before touching gh if paired_privacy_audit fails.
            with patch("atif_analytics.semantic_runner.paired_privacy_audit",return_value={"ok":False,"min_count":5,"findings":[{"kind":"mock"}]}), \
                 patch("atif_analytics.semantic_runner.subprocess.check_output",side_effect=AssertionError("must not invoke gh")):
                with self.assertRaisesRegex(ValueError,"paired privacy audit failed"):
                    publish_semantic(s,"user/repo","user",f)

if __name__=="__main__":unittest.main()
