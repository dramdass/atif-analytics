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
