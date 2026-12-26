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
