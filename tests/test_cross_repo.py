"""Optional offline Python producer -> JavaScript consumer contract regression."""
import json,os,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from atif_analytics.project import refresh_projects
from atif_analytics.semantic_runner import refresh_semantic,read_ready_flow
from test_semantic_runner import Fake

class CrossRepo(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ATIF_VISUALS_JS") and __import__("importlib").util.find_spec("atif_evals"),"requires pinned visuals and atif-evals")
    def test_shared_openai_converter_preserves_human_boundary(self):
        from atif_analytics.adapters import trajectories
        from atif_analytics.core import summarize_trajectory
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"openai.jsonl"
            p.write_text(json.dumps({"id":"example","messages":[{"role":"system","content":"PRIVATE_SYSTEM_SENTINEL"},{"role":"user","content":"Check example"},{"role":"assistant","content":"PRIVATE_AGENT_SENTINEL"}]})+"\n")
            t=next(trajectories(p,"openai-chat"));r=summarize_trajectory(t,"OpenAI")
            self.assertEqual(r["inputs"],1)
            self.assertNotIn("PRIVATE_",json.dumps(r))

    @unittest.skipUnless(os.environ.get("ATIF_VISUALS_JS"),"set ATIF_VISUALS_JS to the pinned consumer")
    def test_synthetic_source_to_verified_project_and_flow(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);state=p/"state";cfg=p/"config.ini"
            for i in range(5):
                (p/f"{i}.json").write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":str(i),"steps":[{"source":"user","step_id":1,"message":"Build Example Project prototype"}]}))
            config={"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(p/"*.json")]}],"semantic":{"python":"fixture"},"projects":{"public":{"example-project":{"aliases":["Example Project"]}},"publish_ids":["example-project"]}}
            cfg.write_text(json.dumps(config))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):s=refresh_semantic(cfg,10)
            f=read_ready_flow(state,s);proj=refresh_projects(config,s)
            self.assertEqual(proj["projects"][0]["sessions"],5)
            self.assertEqual(proj["projects"][0]["direct_inputs"],5)
            bundle=json.dumps({"s":s,"f":f,"p":proj})
            self.assertNotIn("Build Example Project prototype",bundle)
            self.assertEqual(s["schema"],"atif-analytics/semantic-v3")
            js="""const V=require(process.env.ATIF_VISUALS_JS); const A=require('node:assert/strict');
const {s,f,p}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
(async()=>{A.equal(V.validateSemantic(s),true);
A.equal(await V.verifySemanticDigest(f,s),true);
A.equal(await V.verifyProjectDigest(p,s),true); A.equal(V.projectDetailsSupported(p),true);
p.privacy.partition_support='input-count'; A.equal(V.projectDetailsSupported(p),false);
A.equal(await V.verifyProjectDigest(p,s),false);})().catch(e=>{console.error(e);process.exitCode=1});"""
            subprocess.run(["node","-e",js],input=bundle,text=True,check=True)

    @unittest.skipUnless(os.environ.get("ATIF_VISUALS_JS"),"set ATIF_VISUALS_JS to the pinned consumer")
    def test_semantic_v3_suppressed_triple_verified_in_visuals_js(self):
        from atif_analytics.flow import aggregate_flow,paired_privacy_audit
        from atif_analytics.project import aggregate_projects
        from atif_analytics.semantic import aggregate_semantic,analyze_run
        from test_flows import Embed,user,agent,call
        # Produce a semantic-v3 + flow-v1 + projects-v2 triple with suppressed by_intent cells,
        # pooled Other source, and suppressed formal model_check_activity, then verify in JS!
        records=[]
        for i in range(6):
            obj={"schema_version":"ATIF-v1.8","trajectory_id":f"c{i}","steps":[
                {"step_id":1,**user("Build Example Project prototype")},{"step_id":2,**agent("ok",call("pytest"))},
                {"step_id":3,**user("Fix the benchmark")},{"step_id":4,**agent("done")},
            ]}
            records.append(analyze_run(obj,"Claude",Embed()))
        for i in range(6):
            obj={"schema_version":"ATIF-v1.8","trajectory_id":f"h{i}","extra":{"capture_kind":"human-input-history","partial_capture":True},"steps":[
                {"step_id":1,**user("Check TLA+ spec")},{"step_id":2,**user("Build Example Project")},
            ]}
            records.append(analyze_run(obj,"Claude History",Embed()))
        # Add 1 Pi session (forces sources Other pooling) + 2 tiny full hypothesis/no_response turns
        pi_obj={"schema_version":"ATIF-v1.8","trajectory_id":"pi0","steps":[
            {"step_id":1,**user("Check the TLA+ model with TLC")},{"step_id":2,**agent("running",[{"tool_call_id":"t","function_name":"run","arguments":{"command":"tlc2.TLC"}}])},
            {"step_id":3,**user("What if we test this hypothesis")},
        ]}
        records.append(analyze_run(pi_obj,"Pi",Embed()))
        cov={"discovered":len(records),"processed":len(records),"failed":0,"skipped":0,"pending":0}
        s=aggregate_semantic(records,cov)
        f=aggregate_flow(records,s,k=5)
        proj_rows=[]
        for idx,r in enumerate(records):
            slug="example-project" if idx<6 else None
            method="direct" if slug else None
            # Align project items with turn_index and flow action states
            cap=r["capture"]
            items=[]
            for ti in r["turn_index"]:
                m=ti["intent"]
                if cap!="full":act="not_observable"
                elif m=="implementation":act="verification_like"
                elif m=="correction":act="response_only"
                elif m=="hypothesis":act="no_response"
                else:act="tool_activity"
                items.append((slug,method,m,act))
            proj_rows.append({"id":r["id"],"items":items})
        p=aggregate_projects(proj_rows,s,5)
        audit=paired_privacy_audit(s,f,p)
        self.assertTrue(audit["ok"],audit)
        self.assertEqual(audit["findings"],[])
        self.assertIsNone(s["formal"]["model_check_activity"])
        self.assertTrue(any(r["harness"]=="Other" for r in s["sources"]))
        self.assertIsNone(s["by_intent"]["hypothesis"]["no_response"])
        bundle=json.dumps({"s":s,"f":f,"p":p},allow_nan=False)
        js="""const V=require(process.env.ATIF_VISUALS_JS); const A=require('node:assert/strict');
const {s,f,p}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
(async()=>{A.equal(s.schema,'atif-analytics/semantic-v3');
A.equal(V.validateSemantic(s),true);
A.equal(await V.verifySemanticDigest(f,s),true);
A.equal(await V.verifyProjectDigest(p,s),true);})().catch(e=>{console.error(e);process.exitCode=1});"""
        subprocess.run(["node","-e",js],input=bundle,text=True,check=True)

    @unittest.skipUnless(__import__("importlib").util.find_spec("atif_evals"),"requires pinned atif-evals")
    def test_harbor_dual_write_counts_one_physical_trial_and_outcome(self):
        from atif_analytics.adapters import trajectories
        from atif_analytics.core import summarize_trajectory
        from contextlib import redirect_stderr
        import io
        with tempfile.TemporaryDirectory() as d:
            trial=Path(d)/"job"/"task__one";agent=trial/"agent";agent.mkdir(parents=True)
            (trial/"result.json").write_text(json.dumps({"trial_name":"task__one","task_name":"task","verifier_result":{"rewards":{"reward":1.0}}}))
            v1=agent/"trajectory.json"
            v1.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"task__one","agent":{"name":"synthetic","version":"1"},"steps":[{"step_id":1,"source":"user","message":"Check fixture."}]}))
            (agent/"trajectory.atif.jsonl").write_text('{"type":"meta","meta":{"schema_version":"ATIF-v2.0"}}\n')
            (agent/"trajectory.atif-e.jsonl").write_text('{"type":"event"}\n')
            got=list(trajectories(Path(d),"harbor-job"))
            self.assertEqual(len(got),1)
            self.assertEqual(got[0]["extra"]["harbor"]["reward"],1.0)
            self.assertEqual(summarize_trajectory(got[0],"ATIF")["inputs"],1)
            v1.unlink()
            err=io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(list(trajectories(Path(d),"harbor-job")),[])
            self.assertIn("ATIF v2-only",err.getvalue())

if __name__=="__main__":unittest.main()
