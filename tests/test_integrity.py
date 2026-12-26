import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from atif_analytics.cli import refresh,file_fingerprint
from atif_analytics.project import aggregate_projects,public_project_update_safe
from atif_analytics.semantic_runner import publish_semantic,refresh_semantic,read_ready_flow
from test_semantic_runner import Fake
from atif_analytics.adapters import trajectories

def fixture(path,sid):
    path.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]}))

class IntegrityTests(unittest.TestCase):
    def test_harbor_nested_change(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);q=p/"trial"/"agent";q.mkdir(parents=True);f=q/"trajectory.json";fixture(f,"a")
            before=file_fingerprint(p);fixture(f,"b");self.assertNotEqual(before,file_fingerprint(p))
            for gz_name in ("trajectory.atif.jsonl.gz","trajectory.atif-e.jsonl.gz"):
                prev=file_fingerprint(p)
                (q/gz_name).write_bytes(b"gz-payload")
                self.assertNotEqual(prev,file_fingerprint(p))

    def test_new_source_and_changed_current_source_retains_last_good(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";fixture(a,"a");state=p/"state";cfg=p/"config.ini"
            cfg.write_text(json.dumps({"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(p/"*.json")]}]}))
            old=refresh(cfg,10)
            def changed(path,fmt,**kwargs):
                yield from trajectories(path,fmt,**kwargs)
                fixture(path,"changed")
                fixture(p/"b.json","b")
            fixture(a,"a2")
            with patch("atif_analytics.cli.trajectories",changed):r=refresh(cfg,10)
            self.assertEqual(r["coverage"]["pending"],2)
            self.assertEqual(json.loads((state/"public-snapshot.json").read_text()),old)

    def test_project_bins_require_distinct_sessions(self):
        semantic={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":18,"sessions":5,"coverage":{"discovered":5,"processed":5,"failed":0,"skipped":0,"pending":0}}
        rows=[{"id":"0","items":[("example","direct","implementation","verification_like")]*10}]
        rows += [{"id":str(i),"items":[("example","workspace","question","not_observable")]*2} for i in range(1,5)]
        row=aggregate_projects(rows,semantic)["projects"][0]
        self.assertEqual(row["inputs"],18)
        self.assertIsNone(row["direct_inputs"]);self.assertIsNone(row["interventions"])

    def test_versioned_project_policy_no_legacy_publication(self):
        from atif_analytics.project import validate_project_snapshot
        from atif_analytics.flow import snapshot_digest
        semantic={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":5,"sessions":5,"coverage":{"discovered":5,"processed":5,"failed":0,"skipped":0,"pending":0}}
        rows=[{"id":str(i),"items":[("example","direct","implementation","verification_like")]} for i in range(5)]
        p=aggregate_projects(rows,semantic)
        self.assertEqual(p["schema"],"atif-analytics/projects-v2")
        self.assertEqual(p["privacy"]["partition_support"],"distinct-sessions-v1")
        p["schema"]="atif-analytics/projects-v1";p["privacy"].pop("partition_support")
        p["snapshot_digest"]=snapshot_digest(p)
        with self.assertRaises(ValueError):validate_project_snapshot(p,semantic)
        self.assertEqual(validate_project_snapshot(p,semantic,allow_legacy=True),p)

    def test_project_disclosure_and_threshold_downgrade_requires_review(self):
        old={"privacy":{"min_sessions":5},"projects":[{"id":"x","inputs":20,"sessions":5,"direct_inputs":None,"workspace_inputs":None,"interventions":None,"observable":None,"verification_like":None}]}
        import copy
        new=copy.deepcopy(old);new["projects"][0].update(inputs=30,sessions=10,direct_inputs=10,workspace_inputs=20)
        self.assertFalse(public_project_update_safe(old,new))
        new=copy.deepcopy(old);old["privacy"]["min_sessions"]=6
        self.assertFalse(public_project_update_safe(old,new))

    def test_missing_existing_project_blocks_pair_publication(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";fixture(a,"a");cfg=p/"config.ini"
            cfg.write_text(json.dumps({"state_dir":str(p/"state"),"sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],"semantic":{"python":"fixture"}}))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):s=refresh_semantic(cfg,10)
            f=read_ready_flow(p/"state",s)
            responses={"user":{"login":"user"},"repos/user/repo":{"owner":{"login":"user"},"default_branch":"main"},"repos/user/repo/git/refs/heads/main":{"object":{"sha":"head"}},"repos/user/repo/git/commits/head":{"tree":{"sha":"tree"}},"repos/user/repo/contents/data/project-snapshot.json?ref=head":{"sha":"project"}}
            def api(args,**kwargs):
                self.assertNotIn("--method",args)
                return SimpleNamespace(returncode=0,stdout=json.dumps(responses[args[2]]),stderr="")
            with patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="fixture"),patch("atif_analytics.semantic_runner.subprocess.run",api):
                self.assertIn("matching project aggregate required",publish_semantic(s,"user/repo","user",f))

    def test_github_target_and_branch_injection_rejected(self):
        from types import SimpleNamespace
        from atif_analytics.cli import publish
        from atif_analytics.core import aggregate,summarize_trajectory
        rec=summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":"id1","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"ATIF")
        snap=aggregate([rec],{"discovered":1,"processed":1})
        bad_targets=[
            ("user/repo","-user"),
            ("a"*40+"/repo","a"*40),
            ("user/..","user"),
            ("user/a..b","user"),
            ("user/-flag","user"),
            ("user/repo?ref=evil","user"),
            ("user/repo#frag","user"),
            ("user/repo%2fother","user"),
            ("other/repo","user"),
        ]
        with patch("atif_analytics.cli.subprocess.check_output",side_effect=AssertionError("must not invoke gh")):
            for repo,user in bad_targets:
                with self.subTest(repo=repo,user=user), self.assertRaises(ValueError):
                    publish(snap,repo,user)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";fixture(a,"a");cfg=p/"config.json"
            cfg.write_text(json.dumps({"state_dir":str(p/"state"),"sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],"semantic":{"python":"fixture"}}))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):s=refresh_semantic(cfg,10)
            f=read_ready_flow(p/"state",s)
            with patch("atif_analytics.semantic_runner.subprocess.check_output",side_effect=AssertionError("must not invoke gh")):
                for repo,user in bad_targets:
                    with self.subTest(semantic_repo=repo,user=user), self.assertRaises(ValueError):
                        publish_semantic(s,repo,user,f)
            for bad_branch in ("main?force=1","main#frag","main%2f..","../evil","/main","-main","main.lock",""):
                responses={"user":{"login":"user"},"repos/user/repo":{"owner":{"login":"user"},"default_branch":bad_branch}}
                def api_bad(args,**kwargs):
                    self.assertNotIn("git/refs/heads",args[2])
                    return SimpleNamespace(returncode=0,stdout=json.dumps(responses[args[2]]),stderr="")
                with self.subTest(branch=bad_branch),patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="fixture"),patch("atif_analytics.semantic_runner.subprocess.run",api_bad):
                    with self.assertRaises(ValueError):
                        publish_semantic(s,"user/repo","user",f)
            # Valid branch containing slash is URL-encoded before interpolation.
            seen_paths=[]
            responses={"user":{"login":"user"},"repos/user/repo":{"owner":{"login":"user"},"default_branch":"release/v1"},"repos/user/repo/git/refs/heads/release%2Fv1":{"object":{"sha":"head"}},"repos/user/repo/git/commits/head":{"tree":{"sha":"tree"}},"repos/user/repo/contents/data/project-snapshot.json?ref=head":{"sha":"project"}}
            def api_slash(args,**kwargs):
                seen_paths.append(args[2])
                return SimpleNamespace(returncode=0,stdout=json.dumps(responses[args[2]]),stderr="")
            with patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="fixture"),patch("atif_analytics.semantic_runner.subprocess.run",api_slash):
                self.assertIn("matching project aggregate required",publish_semantic(s,"user/repo","user",f))
            self.assertIn("repos/user/repo/git/refs/heads/release%2Fv1",seen_paths)

    def test_symlinks_fifos_size_caps_and_state_dir_permissions(self):
        import os,warnings
        from atif_analytics.cli import expand_sources
        from atif_analytics.safe_io import read_regular_bytes
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);real=p/"real.json";fixture(real,"r1")
            link=p/"link.json";os.symlink(real,link)
            sub=p/"sub";sub.mkdir();fixture(sub/"inner.json","r2")
            dirlink=p/"dirlink";os.symlink(sub,dirlink)
            fifo=p/"pipe.json";os.mkfifo(fifo)
            # file_fingerprint and safe_io reject symlinks and FIFOs immediately.
            with self.assertRaises(OSError):file_fingerprint(link)
            with self.assertRaises(OSError):file_fingerprint(fifo)
            with self.assertRaises(OSError):read_regular_bytes(link)
            with self.assertRaises(OSError):read_regular_bytes(fifo)
            with self.assertRaises(ValueError):read_regular_bytes(real,max_bytes=8)
            # Harbor nested symlink rejected by file_fingerprint.
            hdir=p/"harbor";agent=hdir/"trial"/"agent";agent.mkdir(parents=True)
            os.symlink(real,agent/"trajectory.json")
            with self.assertRaises(OSError):file_fingerprint(hdir)
            # expand_sources skips symlinks, symlinked dirs, and FIFOs.
            cfg={"sources":[{"format":"atif","harness":"ATIF","globs":[str(p/"*.json"),str(p/"**"/"*.json")]}]}
            discovered={path.name for path,_,_ in expand_sources(cfg)}
            self.assertEqual(discovered,{"real.json","inner.json"})
            # claude_history_index closes fd cleanly, enforces size cap, rejects symlinks.
            hist=p/"history.jsonl";hist.write_text(json.dumps({"sessionId":"real"})+"\n")
            cfg_hist={"max_file_bytes":1024,"sources":[{"format":"atif","harness":"ATIF","globs":[str(real)],"claude_history_index":str(hist)}]}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always",ResourceWarning)
                self.assertEqual(len(expand_sources(cfg_hist)),1)
            self.assertFalse([w for w in caught if issubclass(w.category,ResourceWarning)])
            cfg_hist["max_file_bytes"]=4
            with self.assertRaises(ValueError):expand_sources(cfg_hist)
            hist_link=p/"hist-link.jsonl";os.symlink(hist,hist_link)
            cfg_hist["max_file_bytes"]=1024;cfg_hist["sources"][0]["claude_history_index"]=str(hist_link)
            with self.assertRaises(OSError):expand_sources(cfg_hist)
            # Pre-existing state_dir with 0o755 is tightened to 0o700; symlink state_dir rejected.
            state=p/"loose-state";state.mkdir(mode=0o755);os.chmod(state,0o755)
            cfg_path=p/"cfg.json"
            cfg_path.write_text(json.dumps({"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(real)]}]}))
            refresh(cfg_path,10)
            self.assertEqual(state.stat().st_mode & 0o777,0o700)
            state_link=p/"state-link";os.symlink(state,state_link)
            cfg_path.write_text(json.dumps({"state_dir":str(state_link),"sources":[{"format":"atif","harness":"ATIF","globs":[str(real)]}]}))
            with self.assertRaises(OSError):refresh(cfg_path,10)
            # Dangling symlink and regular file rejected by ensure_private_dir.
            from atif_analytics.safe_io import ensure_private_dir
            dangling=p/"dangling-state";os.symlink(p/"does-not-exist",dangling)
            with self.assertRaises(OSError):ensure_private_dir(dangling)
            with self.assertRaises(NotADirectoryError):ensure_private_dir(real)
            # refresh forwards max_file_bytes to trajectories.
            seen_max=[]
            def spy(path,fmt,**kwargs):
                seen_max.append(kwargs.get("max_bytes"))
                yield from trajectories(path,fmt,**kwargs)
            state2=p/"state2"
            cfg_path.write_text(json.dumps({"state_dir":str(state2),"max_file_bytes":2048,"sources":[{"format":"atif","harness":"ATIF","globs":[str(real)]}]}))
            with patch("atif_analytics.cli.trajectories",spy):refresh(cfg_path,10)
            self.assertEqual(seen_max,[2048])

    def test_litellm_local_cost_map_set_on_import(self):
        import os,subprocess,sys
        env={k:v for k,v in os.environ.items() if k!="LITELLM_LOCAL_MODEL_COST_MAP"}
        for mod in ("atif_analytics.adapters","atif_analytics.cli"):
            out=subprocess.check_output(
                [sys.executable,"-c",f"import os,{mod}; print(os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP'))"],
                env=env,text=True,
            ).strip()
            self.assertEqual(out,"True",mod)

if __name__=="__main__":unittest.main()
