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

    def test_new_source_and_changed_current_source_retains_last_good(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";fixture(a,"a");state=p/"state";cfg=p/"config.ini"
            cfg.write_text(json.dumps({"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(p/"*.json")]}]}))
            old=refresh(cfg,10)
            def changed(path,fmt):
                yield from trajectories(path,fmt)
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

if __name__=="__main__":unittest.main()
