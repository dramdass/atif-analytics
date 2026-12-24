import json,tempfile,unittest
from pathlib import Path

from atif_analytics.review_bridge import select_turns,review_window,write_bundle


class ReviewBridgeTests(unittest.TestCase):
    def test_representative_stable_and_unique(self):
        recs={"a":{"inputs":10},"b":{"inputs":15}}
        a=select_turns(recs,7,"seed")
        self.assertEqual(a,select_turns(dict(reversed(list(recs.items()))),7,"seed"))
        self.assertEqual(len(a),len(set(a)))
        self.assertTrue(all(0<=i<recs[sid]["inputs"] for sid,i in a))

    def test_window_keeps_only_review_prose_and_private_manifest(self):
        obj={"schema_version":"ATIF-v1.8","trajectory_id":"private-id","steps":[
            {"source":"user","message":"GPU throughput"},
            {"source":"agent","message":"I checked the batch size","tool_calls":[{"arguments":{"secret":"not copied"}}],"observation":{"results":[{"content":"private logs"}]}},
            {"source":"user","message":"try a different size"},
            {"source":"agent","message":"next"},
            {"source":"user","message":"measure again"}]}
        trace,item=review_window(obj,"group-a",1,{"topic":"inference","resolution":"context"},"representative")
        self.assertNotIn("private-id",json.dumps(trace))
        self.assertNotIn("private logs",json.dumps(trace))
        self.assertNotIn("not copied",json.dumps(trace))
        self.assertTrue(trace["extra"]["partial_capture"])
        self.assertEqual(item["prediction"],"inference")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"private"
            write_bundle(path,[ (trace,item) ])
            self.assertEqual(path.stat().st_mode & 0o077,0)
            self.assertEqual((path/"manifest.json").stat().st_mode & 0o077,0)
            self.assertEqual((path/"atif"/(item["id"]+".json")).stat().st_mode & 0o077,0)
            self.assertEqual(json.loads((path/"manifest.json").read_text())["schema"],"atif-classification/v1")

if __name__=="__main__":unittest.main()
