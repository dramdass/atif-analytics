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
            # When paired semantic publishes (or is unchanged) AND matches lexical counts, lexical publish runs.
            called=[]
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","2","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=lambda s,r,u:(called.append((r,u)),"published aggregate snapshot")[1]), \
                 patch("atif_analytics.cli.run_semantic",return_value=("published paired semantic and flow aggregates",{"inputs":2,"sessions":2})), \
                 redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(called,[("user/repo","user")])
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

if __name__=="__main__":unittest.main()
