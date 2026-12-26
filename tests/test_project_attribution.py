import unittest
from atif_analytics.project import compile_projects, classify_project, workspace_project, aggregate_projects, validate_project_snapshot

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.rules=compile_projects({"modelplane":{"aliases":["Modelplane"],"roots":["/work/modelplane"]},"atif-evals":{"aliases":["ATIF-evals"],"roots":["/work/atif-evals"]}})
    def test_explicit_and_workspace_precedence(self):
        self.assertEqual(classify_project("Try ATIF-evals", "modelplane",self.rules),("atif-evals","direct"))
        self.assertEqual(classify_project("Try again","modelplane",self.rules),("modelplane","workspace"))
        self.assertEqual(classify_project("Modelplane and ATIF-evals","modelplane",self.rules),(None,None))
        self.assertEqual(classify_project("notmodelplane",None,self.rules),(None,None))
        self.assertEqual(classify_project("ATIF-evalsish",None,self.rules),(None,None))
        self.assertEqual(workspace_project("/work/modelplane/docs",self.rules),"modelplane")
        self.assertIsNone(workspace_project("/work/modelplane-other",self.rules))
        with self.assertRaises(ValueError):compile_projects({"internal/secret":{"aliases":["hidden"],"roots":[]}})
    def test_aggregate_threshold_and_integrity(self):
        # 5 modelplane sessions + 1 atif-evals session leaves unattributed_inputs=2 < 5
        # and only 1 unattributed session -> complementary suppression pools modelplane too.
        sem_small={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":12,"sessions":6,"coverage":{"discovered":6,"processed":6,"failed":0,"skipped":0,"pending":0}}
        rows_small=[]
        for i in range(6):
            project="modelplane" if i<5 else "atif-evals"
            rows_small.append({"id":str(i),"items":[(project,"direct","implementation","verification_like"),(project,"workspace","question","not_observable")]})
        suppressed=aggregate_projects(rows_small,sem_small,5)
        self.assertEqual(suppressed["projects"],[])
        self.assertEqual(suppressed["unattributed_inputs"],12)
        validate_project_snapshot(suppressed,sem_small)
        # With >=5 distinct unattributed/non-disclosed sessions and >=5 inputs in every
        # residual bin, modelplane is disclosed cleanly.
        semantic={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":20,"sessions":10,"coverage":{"discovered":10,"processed":10,"failed":0,"skipped":0,"pending":0}}
        rows=[]
        for i in range(10):
            project="modelplane" if i<5 else "atif-evals"
            rows.append({"id":str(i),"items":[(project,"direct","implementation","verification_like"),(project,"workspace","question","not_observable")]})
        s=aggregate_projects(rows,semantic,5,{"modelplane"})
        self.assertEqual(len(s["projects"]),1);self.assertEqual(s["projects"][0]["inputs"],10)
        self.assertEqual(s["projects"][0]["sessions"],5);self.assertEqual(s["unattributed_inputs"],10)
        self.assertEqual(s["projects"][0]["direct_inputs"],5)
        self.assertEqual(s["projects"][0]["workspace_inputs"],5)
        self.assertEqual(s["projects"][0]["interventions"],5)
        self.assertEqual(s["projects"][0]["observable"],5)
        self.assertEqual(s["projects"][0]["verification_like"],5)
        validate_project_snapshot(s,semantic)
        restricted=aggregate_projects(rows,semantic,5,{"nonexistent"})
        self.assertEqual(restricted["projects"],[])
        self.assertEqual(restricted["unattributed_inputs"],20)
        s["projects"][0]["inputs"]+=1
        with self.assertRaises(ValueError):validate_project_snapshot(s,semantic)

    def test_unattributed_distinct_sessions_and_cross_snapshot_residuals(self):
        import copy,json
        from pathlib import Path
        from atif_analytics.flow import snapshot_digest
        # 1. unattributed_inputs=6 >= 5 but from only 1 distinct session -> must complementarily suppress project.
        sem_one_sess={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":11,"sessions":6,"coverage":{"discovered":6,"processed":6,"failed":0,"skipped":0,"pending":0}}
        rows_one=[{"id":f"m{i}","items":[("modelplane","direct","implementation","verification_like")]} for i in range(5)]
        rows_one.append({"id":"u0","items":[(None,None,"question","not_observable")]*6})
        snap_one=aggregate_projects(rows_one,sem_one_sess,5)
        self.assertEqual(snap_one["projects"],[])
        self.assertEqual(snap_one["unattributed_inputs"],11)
        # 2. validate_project_snapshot rejects forged snapshot with 0 < unattributed_inputs < k.
        sem_forged={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":12,"sessions":6,"coverage":{"discovered":6,"processed":6,"failed":0,"skipped":0,"pending":0}}
        valid_rows=[{"id":f"m{i}","items":[("modelplane","direct","implementation","verification_like")]} for i in range(5)]
        sem_exact={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":5,"sessions":5,"coverage":{"discovered":5,"processed":5,"failed":0,"skipped":0,"pending":0}}
        base=aggregate_projects(valid_rows,sem_exact,5)
        forged=copy.deepcopy(base)
        forged["inputs"]=7;forged["sessions"]=6;forged["unattributed_inputs"]=2
        forged["snapshot_digest"]=snapshot_digest(forged)
        with self.assertRaises(ValueError):
            validate_project_snapshot(forged)
        # 3. Cross-snapshot semantic residual < k withholds nested (i, o, v) in aggregate_projects
        #    and is rejected by validate_project_snapshot(snap, semantic).
        from atif_analytics.semantic import aggregate_semantic
        from test_flows import run,user,agent,call
        # 5 modelplane sessions (1 intervention/verification_like each) + 5 unattributed sessions
        # where only 2 have an intervention/verification_like and 3 are non-intervention questions.
        # Unattributed pool has 5 distinct sessions & 5 inputs, so row itself discloses,
        # but semantic residual interventions=2 < 5, so nested (i, o, v) MUST be withheld to None!
        sem_recs=[run(f"m{i}",[user("Build this implementation"),agent("ok",call("pytest"))]) for i in range(5)]
        sem_recs+=[run(f"ui{i}",[user("Build this implementation"),agent("ok",call("pytest"))]) for i in range(2)]
        sem_recs+=[run(f"uq{i}",[user("What is this?"),agent("reply")]) for i in range(3)]
        full_sem=aggregate_semantic(sem_recs,{"discovered":10,"processed":10})
        proj_recs=[{"id":sem_recs[i]["id"],"items":[("modelplane","direct","implementation","verification_like")]} for i in range(5)]
        proj_recs+=[{"id":sem_recs[5+i]["id"],"items":[(None,None,"implementation","verification_like")]} for i in range(2)]
        proj_recs+=[{"id":sem_recs[7+i]["id"],"items":[(None,None,"question","response_only")]} for i in range(3)]
        proj_snap=aggregate_projects(proj_recs,full_sem,5)
        self.assertEqual(len(proj_snap["projects"]),1)
        self.assertIsNone(proj_snap["projects"][0]["interventions"])
        self.assertIsNone(proj_snap["projects"][0]["observable"])
        self.assertIsNone(proj_snap["projects"][0]["verification_like"])
        validate_project_snapshot(proj_snap,full_sem)
        # Forging disclosed i=o=v=5 against full_sem (where semantic total is 7 -> residual=2 < 5) must fail validation.
        forged_res=copy.deepcopy(proj_snap)
        forged_res["projects"][0].update(interventions=5,observable=5,verification_like=5)
        forged_res["snapshot_digest"]=snapshot_digest(forged_res)
        with self.assertRaises(ValueError):
            validate_project_snapshot(forged_res,full_sem)
        # 4. Live checked-in project-snapshot.json + semantic-snapshot.json pass cross-snapshot validation.
        root=Path(__file__).resolve().parents[1]
        live_sem=json.loads((root/"data/semantic-snapshot.json").read_text())
        live_proj=json.loads((root/"data/project-snapshot.json").read_text())
        validate_project_snapshot(live_proj,live_sem)
if __name__=="__main__":unittest.main()

class ProjectPublicationTests(unittest.TestCase):
    def test_repeated_publication_holds_small_differences(self):
        from atif_analytics.project import public_project_update_safe
        baseline={"privacy":{"min_sessions":5},"projects":[{"id":"example","inputs":60,"sessions":10,"direct_inputs":30,"workspace_inputs":30,"interventions":20,"observable":10,"verification_like":5}]}
        import copy
        small=copy.deepcopy(baseline);small["projects"][0]["inputs"]+=1
        self.assertFalse(public_project_update_safe(baseline,small))
        good=copy.deepcopy(baseline);row=good["projects"][0]
        row["inputs"]+=10;row["sessions"]+=5;row["direct_inputs"]+=5;row["workspace_inputs"]+=5
        self.assertTrue(public_project_update_safe(baseline,good))
        self.assertTrue(public_project_update_safe(baseline,baseline))
        self.assertFalse(public_project_update_safe(baseline,{"privacy":{"min_sessions":5},"projects":[]}))

    def test_complementary_partition_differencing_rejected(self):
        import copy
        from atif_analytics.project import public_project_update_safe
        baseline={"privacy":{"min_sessions":5},"projects":[{"id":"example","inputs":60,"sessions":10,"direct_inputs":30,"workspace_inputs":30,"interventions":20,"observable":10,"verification_like":5}]}
        # Δinputs=+6, Δinterventions=+5 => Δ(n-i)=1 < 5 must be rejected.
        nonint_bypass=copy.deepcopy(baseline);r=nonint_bypass["projects"][0]
        r["inputs"]+=6;r["sessions"]+=5;r["direct_inputs"]+=6;r["interventions"]+=5;r["observable"]+=5;r["verification_like"]+=5
        self.assertFalse(public_project_update_safe(baseline,nonint_bypass))
        # Δinterventions=+6, Δobservable=+5 => Δ(i-o)=1 < 5 must be rejected.
        unobs_bypass=copy.deepcopy(baseline);r=unobs_bypass["projects"][0]
        r["inputs"]+=6;r["sessions"]+=5;r["direct_inputs"]+=6;r["interventions"]+=6;r["observable"]+=5;r["verification_like"]+=5
        self.assertFalse(public_project_update_safe(baseline,unobs_bypass))
        # Δobservable=+6, Δverification_like=+5 => Δ(o-v)=1 < 5 must be rejected.
        other_obs_bypass=copy.deepcopy(baseline);r=other_obs_bypass["projects"][0]
        r["inputs"]+=6;r["sessions"]+=5;r["direct_inputs"]+=6;r["interventions"]+=6;r["observable"]+=6;r["verification_like"]+=5
        self.assertFalse(public_project_update_safe(baseline,other_obs_bypass))
        # All cumulative counts and complementary bins change by 0 or >=k => allowed.
        safe=copy.deepcopy(baseline);r=safe["projects"][0]
        r["inputs"]+=10;r["sessions"]+=5;r["direct_inputs"]+=5;r["workspace_inputs"]+=5;r["interventions"]+=5;r["observable"]+=5;r["verification_like"]+=5
        self.assertTrue(public_project_update_safe(baseline,safe))

    def test_workspace_contexts_enforces_max_file_bytes_and_rejects_symlinks(self):
        import json,os,tempfile
        from pathlib import Path
        from atif_analytics.cli import file_fingerprint
        from atif_analytics.project import compile_projects, _workspace_contexts
        rules=compile_projects({"modelplane":{"aliases":["Modelplane"],"roots":["/work/modelplane"]}})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);hist=p/"history.jsonl"
            hist.write_text(json.dumps({"sessionId":"s1","project":"/work/modelplane","display":"hello"})+"\n"+" "*200+"\n")
            fp=file_fingerprint(hist)
            entries={f"{hist}\0claude-history\0Claude History":{"fingerprint":fp,"records":[{"id":"r1"}]}}
            with self.assertRaises(ValueError):
                _workspace_contexts(entries,rules,max_bytes=64)
            ctx=_workspace_contexts(entries,rules,max_bytes=1024)
            self.assertEqual(len(ctx),1)
            link=p/"link.jsonl";os.symlink(hist,link)
            bad_entries={f"{link}\0claude-history\0Claude History":{"fingerprint":fp,"records":[{"id":"r1"}]}}
            with self.assertRaises(OSError):
                _workspace_contexts(bad_entries,rules,max_bytes=1024)

    def test_new_project_emergence_requires_review(self):
        import copy
        from atif_analytics.project import public_project_update_safe
        baseline={
            "inputs":1000,"sessions":100,"unattributed_inputs":400,
            "privacy":{"min_sessions":5},
            "projects":[{"id":"example","inputs":600,"sessions":60,"direct_inputs":300,"workspace_inputs":300,"interventions":200,"observable":100,"verification_like":50}],
        }
        # Suppressed project at k-1 sessions emerging on +1 session must require review.
        emerged_one=copy.deepcopy(baseline)
        emerged_one["sessions"]=101;emerged_one["inputs"]=1003;emerged_one["unattributed_inputs"]=388
        emerged_one["projects"].append({"id":"emerged","inputs":15,"sessions":5,"direct_inputs":15,"workspace_inputs":0,"interventions":None,"observable":None,"verification_like":None})
        self.assertFalse(public_project_update_safe(baseline,emerged_one))
        # Even when total sessions grow by >=k (e.g. +5 on existing + 1 on emerged), new project row still requires review.
        emerged_batch=copy.deepcopy(baseline)
        emerged_batch["sessions"]=106;emerged_batch["inputs"]=1063;emerged_batch["unattributed_inputs"]=388
        r=emerged_batch["projects"][0]
        r["inputs"]+=60;r["sessions"]+=5;r["direct_inputs"]+=30;r["workspace_inputs"]+=30
        emerged_batch["projects"].append({"id":"emerged","inputs":15,"sessions":5,"direct_inputs":15,"workspace_inputs":0,"interventions":None,"observable":None,"verification_like":None})
        self.assertFalse(public_project_update_safe(baseline,emerged_batch))
        # Unchanged project rows with small unattributed/session delta (<k) MUST be rejected.
        unattr_small=copy.deepcopy(baseline)
        unattr_small["sessions"]=101;unattr_small["inputs"]=1002;unattr_small["unattributed_inputs"]=402
        self.assertFalse(public_project_update_safe(baseline,unattr_small))
        # Large unattributed_inputs delta (>=k) with small sessions delta (1 < k) MUST still be rejected.
        unattr_small_sess=copy.deepcopy(baseline)
        unattr_small_sess["sessions"]=101;unattr_small_sess["inputs"]=1010;unattr_small_sess["unattributed_inputs"]=410
        self.assertFalse(public_project_update_safe(baseline,unattr_small_sess))
        # Unchanged project rows with >=k unattributed_inputs and >=k sessions (or 0 session change) are safe.
        unattr_batched=copy.deepcopy(baseline)
        unattr_batched["sessions"]=105;unattr_batched["inputs"]=1005;unattr_batched["unattributed_inputs"]=405
        self.assertTrue(public_project_update_safe(baseline,unattr_batched))
        unattr_same_sess=copy.deepcopy(baseline)
        unattr_same_sess["inputs"]=1005;unattr_same_sess["unattributed_inputs"]=405
        self.assertTrue(public_project_update_safe(baseline,unattr_same_sess))

    def test_int_to_none_suppression_flip_on_changed_row_rejected(self):
        import copy
        from atif_analytics.project import public_project_update_safe
        baseline={
            "inputs":100,"sessions":20,"unattributed_inputs":75,
            "privacy":{"min_sessions":5},
            "projects":[{"id":"example","inputs":25,"sessions":6,"direct_inputs":25,"workspace_inputs":0,"interventions":None,"observable":None,"verification_like":None}],
        }
        # Row gains +5 sessions and +6 inputs, causing workspace_inputs to flip 0 -> 1..k-1
        # and (direct_inputs, workspace_inputs) to flip int -> None: MUST be rejected.
        flipped=copy.deepcopy(baseline)
        flipped["inputs"]=106;flipped["sessions"]=25
        flipped["projects"][0].update(inputs=31,sessions=11,direct_inputs=None,workspace_inputs=None)
        self.assertFalse(public_project_update_safe(baseline,flipped))
        # Pure policy redaction (row inputs & sessions unchanged, int -> None only) remains allowed.
        redacted=copy.deepcopy(baseline)
        redacted["projects"][0].update(direct_inputs=None,workspace_inputs=None)
        self.assertTrue(public_project_update_safe(baseline,redacted))

    def test_refresh_projects_acquires_semantic_lock_and_forwards_max_bytes(self):
        import fcntl,json,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from atif_analytics.project import refresh_projects
        from atif_analytics.safe_io import open_lock_file
        from atif_analytics.semantic_runner import refresh_semantic
        from test_semantic_runner import Fake
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);state=p/"state";cfg=p/"config.ini"
            for i in range(5):
                (p/f"{i}.json").write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":str(i),"steps":[{"source":"user","step_id":1,"message":"Build Example Project prototype"}]}))
            config={"state_dir":str(state),"max_file_bytes":4096,"sources":[{"format":"atif","harness":"ATIF","globs":[str(p/"*.json")]}],"semantic":{"python":"fixture"},"projects":{"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]}}
            cfg.write_text(json.dumps(config))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                sem=refresh_semantic(cfg,10)
            self.assertEqual((sem["inputs"],sem["coverage"]["failed"]),(5,0))
            # Holding semantic.lock exclusively must block refresh_projects (shared lock).
            with open_lock_file(state/"semantic.lock") as sem_lock:
                fcntl.flock(sem_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    refresh_projects(config,sem)
            # Forward max_bytes to adapters.trajectories.
            seen_max=[]
            orig=__import__("atif_analytics.adapters",fromlist=["trajectories"]).trajectories
            def spy(path,fmt,**kwargs):
                seen_max.append(kwargs.get("max_bytes"))
                yield from orig(path,fmt,**kwargs)
            with patch("atif_analytics.adapters.trajectories",spy):
                proj=refresh_projects(config,sem)
            self.assertEqual(proj["projects"][0]["sessions"],5)
            self.assertTrue(seen_max and all(v==4096 for v in seen_max))
