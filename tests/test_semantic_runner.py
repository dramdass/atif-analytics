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

if __name__=="__main__":unittest.main()
