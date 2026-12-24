import json,tempfile,unittest
from pathlib import Path
from atif_analytics.adapters import antigravity,trajectories
from atif_analytics.core import summarize_trajectory

class TestAdapters(unittest.TestCase):
    def test_antigravity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"conversation"/".system_generated"/"logs"/"transcript.jsonl";p.parent.mkdir(parents=True)
            lines=[{"source":"USER_EXPLICIT","type":"USER_INPUT","content":"Evaluate a held-out benchmark","created_at":"2026-12-24T01:00:00Z"},{"source":"SYSTEM","type":"GENERIC","content":"do not count"},{"source":"MODEL","type":"GENERIC","content":"working"}]
            p.write_text("\n".join(json.dumps(x) for x in lines))
            obj=antigravity(p)
            self.assertEqual(summarize_trajectory(obj,"Antigravity")["inputs"],1)
            self.assertEqual(obj["trajectory_id"],"conversation")

    def test_direct_atif(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run.json";p.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"test","steps":[{"source":"user","message":"Agent evaluation"}]}))
            self.assertEqual(summarize_trajectory(next(trajectories(p,"atif")),"ATIF")["inputs"],1)

if __name__=="__main__": unittest.main()
