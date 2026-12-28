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

    def test_publish_ownership_check_gh_timeout_and_refresh_lock_scope(self):
        import fcntl,io,sys
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from atif_analytics.cli import main,publish
        from atif_analytics.core import aggregate,summarize_trajectory
        from atif_analytics.safe_io import open_lock_file
        rec=summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":"id1","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"ATIF")
        snap=aggregate([rec],{"discovered":1,"processed":1})
        # 1. cli.publish() verifies remote["owner"]["login"] == user before any PUT and sets timeout=60.
        timeouts=[]
        def fake_co(cmd,**kwargs):
            timeouts.append(kwargs.get("timeout"))
            return "tok"
        def fake_mismatch(cmd,**kwargs):
            timeouts.append(kwargs.get("timeout"))
            if cmd[2]=="user":return SimpleNamespace(returncode=0,stdout=json.dumps({"login":"user"}),stderr="")
            if cmd[2]=="repos/user/repo":return SimpleNamespace(returncode=0,stdout=json.dumps({"owner":{"login":"other"}}),stderr="")
            raise AssertionError("must not issue PUT after ownership mismatch")
        with patch("atif_analytics.cli.subprocess.check_output",side_effect=fake_co),patch("atif_analytics.cli.subprocess.run",side_effect=fake_mismatch):
            with self.assertRaisesRegex(ValueError,"ownership"):
                publish(snap,"user/repo","user")
        self.assertTrue(timeouts and all(t==60 for t in timeouts))
        # 2. Non-paired `refresh --publish` holds refresh.lock exclusively across publish().
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";fixture(a,"a");state=p/"state";cfg=p/"config.json"
            cfg.write_text(json.dumps({
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],
                "publish":{"repo":"user/repo","user":"user"},
            }))
            lock_held=[]
            def spy_publish(s,r,u):
                with open_lock_file(state/"refresh.lock") as probe:
                    try:
                        fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        lock_held.append(False)
                    except BlockingIOError:
                        lock_held.append(True)
                return "published aggregate snapshot"
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","10","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=spy_publish), \
                 redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(lock_held,[True])

    def test_safe_io_fifo_lock_nan_json_and_fail_closed_symlink_check(self):
        import os,time
        from atif_analytics.safe_io import has_symlink_under,open_lock_file,read_regular_json
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            # 1. FIFO at lock path fails immediately (non-blocking), both without and with a reader!
            fifo=p/"refresh.lock"
            os.mkfifo(fifo)
            t0=time.monotonic()
            with self.assertRaises(OSError):
                open_lock_file(fifo)
            self.assertLess(time.monotonic()-t0,1.0)
            r_fd=os.open(os.fspath(fifo),os.O_RDONLY|os.O_NONBLOCK)
            try:
                t0=time.monotonic()
                with self.assertRaises(OSError):
                    open_lock_file(fifo)
                self.assertLess(time.monotonic()-t0,1.0)
            finally:
                os.close(r_fd)
            # 2. Pre-existing 0o644 regular lock file is tightened to 0o600 via fchmod.
            reg_lock=p/"reg.lock"
            reg_lock.write_text("")
            os.chmod(reg_lock,0o644)
            with open_lock_file(reg_lock):
                self.assertEqual(reg_lock.stat().st_mode&0o777,0o600)
            # 3. read_regular_json rejects NaN, Infinity, -Infinity.
            for bad in ('{"x": NaN}','{"x": Infinity}','{"x": -Infinity}'):
                jf=p/"bad.json"
                jf.write_text(bad)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read_regular_json(jf)
            # 4. has_symlink_under fails closed (True) when path is outside base.
            base=p/"base";base.mkdir()
            outside=p/"outside.json";outside.write_text("{}")
            inside=base/"inside.json";inside.write_text("{}")
            self.assertFalse(has_symlink_under(inside,base))
            self.assertTrue(has_symlink_under(outside,base))

    def test_configurable_publish_branch_targets_data_and_rejects_invalid(self):
        import io,sys
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from atif_analytics.cli import main,publish
        from atif_analytics.core import aggregate,summarize_trajectory
        rec=summarize_trajectory({"schema_version":"ATIF-v1.8","trajectory_id":"id1","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]},"ATIF")
        snap=aggregate([rec],{"discovered":1,"processed":1})
        bad_branches=("","../evil","data?force=1","data#frag","data%2f..","/data","-data","data.lock","data//sub")
        # 1. Invalid explicit branch fails closed BEFORE invoking gh in both publish() and publish_semantic().
        with patch("atif_analytics.cli.subprocess.check_output",side_effect=AssertionError("must not invoke gh")):
            for bad in bad_branches:
                with self.subTest(cli_branch=bad), self.assertRaises(ValueError):
                    publish(snap,"user/repo","user",branch=bad)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);traces=p/"traces";traces.mkdir();state=p/"state";cfg=p/"config.json"
            for i in range(5):
                fixture(traces/f"s{i}.json",f"s{i}")
            cfg.write_text(json.dumps({
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],
                "publish":{"repo":"user/repo","user":"user","branch":"data"},
                "semantic":{"enabled":True,"python":"fixture","publish_paired":True},
            }))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem=refresh_semantic(cfg,10)
            flow=read_ready_flow(state,sem)
            with patch("atif_analytics.semantic_runner.subprocess.check_output",side_effect=AssertionError("must not invoke gh")):
                for bad in bad_branches:
                    with self.subTest(sem_branch=bad), self.assertRaises(ValueError):
                        publish_semantic(sem,"user/repo","user",flow,branch=bad)

            # 2. Explicit publish.branch="data" publishes to heads/data (paired) and ?ref=data + body.branch="data" (lexical).
            sem_paths=[]
            blob_seq=[0]
            def fake_sem_api(cmd,**kwargs):
                path=cmd[2]
                method=cmd[cmd.index("--method")+1] if "--method" in cmd else "GET"
                sem_paths.append((method,path))
                if path=="user":return SimpleNamespace(returncode=0,stdout=json.dumps({"login":"user"}),stderr="")
                if path=="repos/user/repo":return SimpleNamespace(returncode=0,stdout=json.dumps({"owner":{"login":"user"},"default_branch":"main"}),stderr="")
                if path=="repos/user/repo/git/refs/heads/data" and method=="GET":return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"datahead"}}),stderr="")
                if path=="repos/user/repo/git/commits/datahead":return SimpleNamespace(returncode=0,stdout=json.dumps({"tree":{"sha":"datatree"}}),stderr="")
                if path.startswith("repos/user/repo/contents/"):return SimpleNamespace(returncode=1,stdout="",stderr="HTTP 404")
                if path=="repos/user/repo/git/blobs":
                    blob_seq[0]+=1
                    return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":f"b{blob_seq[0]}"}),stderr="")
                if path=="repos/user/repo/git/trees":return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"newtree"}),stderr="")
                if path=="repos/user/repo/git/commits":return SimpleNamespace(returncode=0,stdout=json.dumps({"sha":"newcommit"}),stderr="")
                if path=="repos/user/repo/git/refs/heads/data" and method=="PATCH":return SimpleNamespace(returncode=0,stdout=json.dumps({"object":{"sha":"newcommit"}}),stderr="")
                raise AssertionError(f"unexpected gh call: {method} {path}")
            buf=io.StringIO()
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg),"--limit","10","--publish"]), \
                 patch("atif_analytics.semantic_runner.EmbedClient",Fake), \
                 patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="tok\n"), \
                 patch("atif_analytics.semantic_runner.subprocess.run",side_effect=fake_sem_api), \
                 redirect_stdout(buf):
                main()
            self.assertIn("published paired semantic and flow aggregates",buf.getvalue())
            self.assertIn(("GET","repos/user/repo/git/refs/heads/data"),sem_paths)
            self.assertIn(("PATCH","repos/user/repo/git/refs/heads/data"),sem_paths)
            self.assertFalse(any("heads/main" in path for _,path in sem_paths))

            # 3. Direct cli.publish() with branch="data" and slash branch="data/public".
            for br,enc in (("data","data"),("data/public","data%2Fpublic")):
                cli_calls=[]
                def fake_cli_api(cmd,**kwargs):
                    path=cmd[2]
                    method=cmd[cmd.index("--method")+1] if "--method" in cmd else "GET"
                    body=json.loads(kwargs["input"]) if kwargs.get("input") else None
                    cli_calls.append((method,path,body))
                    if path=="user":return SimpleNamespace(returncode=0,stdout=json.dumps({"login":"user"}),stderr="")
                    if path=="repos/user/repo":return SimpleNamespace(returncode=0,stdout=json.dumps({"owner":{"login":"user"},"default_branch":"main"}),stderr="")
                    if method=="GET" and path in (f"repos/user/repo/contents/data/{n}-snapshot.json?ref={enc}" for n in ("public","semantic")):
                        return SimpleNamespace(returncode=1,stdout="",stderr="HTTP 404")
                    if method=="PUT" and path=="repos/user/repo/contents/data/public-snapshot.json":
                        return SimpleNamespace(returncode=0,stdout=json.dumps({"commit":{"sha":"c1"}}),stderr="")
                    raise AssertionError(f"unexpected cli gh call: {method} {path}")
                with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"), \
                     patch("atif_analytics.cli.subprocess.run",side_effect=fake_cli_api):
                    self.assertEqual(publish(snap,"user/repo","user",branch=br),"published aggregate snapshot")
                puts=[b for m,_,b in cli_calls if m=="PUT"]
                self.assertEqual(len(puts),1)
                self.assertEqual(puts[0]["branch"],br)

            # 4. Non-paired `refresh --publish` forwards publish.branch="data" to cli.publish().
            cfg_lex=p/"config-lex.json"
            cfg_lex.write_text(json.dumps({
                "state_dir":str(p/"state-lex"),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(traces/"*.json")]}],
                "publish":{"repo":"user/repo","user":"user","branch":"data"},
            }))
            seen_br=[]
            def spy_pub(s,r,u,branch=None):
                seen_br.append(branch)
                return "published aggregate snapshot"
            with patch.object(sys,"argv",["atif-analytics","refresh","--config",str(cfg_lex),"--limit","10","--publish"]), \
                 patch("atif_analytics.cli.publish",side_effect=spy_pub), \
                 redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(seen_br,["data"])

if __name__=="__main__":unittest.main()
