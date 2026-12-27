import json,tempfile,unittest
from pathlib import Path
from atif_analytics.adapters import antigravity,trajectories
from atif_analytics.core import summarize_trajectory

class TestAdapters(unittest.TestCase):
    def test_antigravity(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"conversation"/".system_generated"/"logs"/"transcript.jsonl";p.parent.mkdir(parents=True)
            lines=[{"source":"USER_EXPLICIT","type":"USER_INPUT","content":"Evaluate a held-out benchmark","created_at":"2026-12-24T01:00:00Z"},{"source":"SYSTEM","type":"GENERIC","content":"do not count"},{"source":"MODEL","type":"GENERIC","content":"working"}]
            raw="\n".join(json.dumps(x) for x in lines)
            p.write_text(raw)
            obj=antigravity(p)
            self.assertEqual(summarize_trajectory(obj,"Antigravity")["inputs"],1)
            self.assertEqual(obj["trajectory_id"],"conversation")
            # Shallow root-relative path where parents[2].name == "" falls back to path.stem.
            with patch("atif_analytics.adapters.read_regular_text",return_value=raw):
                shallow=antigravity(Path("/a/b/transcript.jsonl"))
            self.assertEqual(shallow["trajectory_id"],"transcript")

    def test_claude_history_projection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"history.jsonl"
            p.write_text("\n".join(json.dumps(x) for x in [
                {"sessionId":"a","display":"Verify benchmark","timestamp":1798070400000,"pastedContents":{"private":"never read"}},
                {"sessionId":"a","display":"Try a baseline","timestamp":True},
                {"sessionId":"b","display":"Run inference","timestamp":1798070402000},
                {"display":"missing identity"}]))
            runs=list(trajectories(p,"claude-history"))
            self.assertEqual(len(runs),2)
            self.assertEqual(summarize_trajectory(runs[0],"Claude History")["inputs"],2)
            # Boolean timestamp must be rejected (not coerced to 1970-01-01T00:00:00.001Z).
            self.assertNotIn("timestamp",runs[0]["steps"][1])
            self.assertNotIn("never read",json.dumps(runs))

    def test_direct_atif(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run.json";p.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"test","steps":[{"source":"user","message":"Agent evaluation"}]}))
            self.assertEqual(summarize_trajectory(next(trajectories(p,"atif")),"ATIF")["inputs"],1)

    def test_direct_v2_artifacts_are_explicitly_unsupported(self):
        with tempfile.TemporaryDirectory() as d:
            for suffix in (".atif.jsonl",".atif-e.jsonl",".atif.jsonl.gz",".atif-e.jsonl.gz"):
                p=Path(d)/("run"+suffix)
                p.write_text('{"type":"meta","meta":{"schema_version":"ATIF-v2.0"}}\n{"type":"step"}\n')
                with self.assertRaisesRegex(ValueError,"ATIF v2.*not supported"):
                    list(trajectories(p,"atif"))
            p=Path(d)/"run.json";p.write_text(json.dumps({"schema_version":"ATIF-v2.0","steps":[]}))
            with self.assertRaisesRegex(ValueError,"ATIF v2.*not supported"):
                list(trajectories(p,"atif"))

if __name__=="__main__": unittest.main()
