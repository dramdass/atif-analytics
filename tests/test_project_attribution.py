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
        semantic={"classifier":"test","generated_at":"2026-01-01T00:00:00Z","inputs":12,"sessions":6,"coverage":{"discovered":6,"processed":6,"failed":0,"skipped":0,"pending":0}}
        # Two inputs each from six sessions; five sessions publishable, one rare pooled.
        rows=[]
        for i in range(6):
            project="modelplane" if i<5 else "atif-evals"
            rows.append({"id":str(i),"items":[(project,"direct","implementation","verification_like"),(project,"workspace","question","not_observable")]})
        s=aggregate_projects(rows,semantic,5)
        self.assertEqual(len(s["projects"]),1);self.assertEqual(s["projects"][0]["inputs"],10)
        self.assertEqual(s["projects"][0]["sessions"],5);self.assertEqual(s["unattributed_inputs"],2)
        self.assertEqual(s["projects"][0]["direct_inputs"],5)
        self.assertEqual(s["projects"][0]["workspace_inputs"],5)
        self.assertEqual(s["projects"][0]["interventions"],5)
        self.assertEqual(s["projects"][0]["observable"],5)
        self.assertEqual(s["projects"][0]["verification_like"],5)
        validate_project_snapshot(s,semantic)
        restricted=aggregate_projects(rows,semantic,5,{"atif-evals"})
        self.assertEqual(restricted["projects"],[])
        self.assertEqual(restricted["unattributed_inputs"],12)
        s["projects"][0]["inputs"]+=1
        with self.assertRaises(ValueError):validate_project_snapshot(s,semantic)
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
