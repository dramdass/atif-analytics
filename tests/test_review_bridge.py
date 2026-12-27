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
            # Rejects nonfinite float (NaN) with allow_nan=False.
            bad_item={**item,"nan":float("nan")}
            with self.assertRaises(ValueError):
                write_bundle(Path(d)/"bad-nan",[(trace,bad_item)])

if __name__=="__main__":unittest.main()


class ReviewExportIntegrityTests(unittest.TestCase):
    def test_fresh_v2_cache_export_and_source_mutation(self):
        from unittest.mock import patch
        from atif_analytics.semantic_runner import refresh_semantic
        from atif_analytics.review_bridge import export_review
        from test_semantic_runner import Fake
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);state=p/"state";a=p/"a.json";cfg=p/"config.ini"
            a.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"example","steps":[{"source":"user","step_id":1,"message":"Build a prototype"}]}))
            cfg.write_text(json.dumps({"state_dir":str(state),"sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],"semantic":{"python":"fixture"}}))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):refresh_semantic(cfg,10)
            out,n,_=export_review(cfg,state/"review",1,0)
            self.assertEqual(n,1);self.assertTrue((out/"manifest.json").exists())
            a.write_text(a.read_text()+" ")
            with self.assertRaises(ValueError):export_review(cfg,state/"review2",1,0)
            self.assertFalse((state/"review2").exists())

    def test_legacy_replay_uses_private_aliases(self):
        from unittest.mock import patch
        from atif_analytics.semantic_runner import refresh_semantic
        from atif_analytics.review_bridge import export_review
        from test_semantic_runner import Fake
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);state=p/"state";a=p/"a.json";cfg=p/"config.json"
            a.write_text(json.dumps({"schema_version":"ATIF-v1.8","trajectory_id":"alias-sess","steps":[{"source":"user","step_id":1,"message":"Private Fixture Product"}]}))
            cfg.write_text(json.dumps({
                "state_dir":str(state),
                "sources":[{"format":"atif","harness":"ATIF","globs":[str(a)]}],
                "semantic":{"python":"fixture","topic_aliases":{"agents":["Private Fixture Product"]}},
            }))
            with patch("atif_analytics.semantic_runner.EmbedClient",Fake):
                refresh_semantic(cfg,10)
            # Simulate an older aggregate-only cache entry missing turn_index.
            cache_path=state/"semantic-cache.json"
            cache=json.loads(cache_path.read_text())
            for entry in cache["entries"].values():
                for rec in entry["records"]:
                    rec.pop("turn_index",None)
            cache_path.write_text(json.dumps(cache))
            with patch("atif_analytics.review_bridge.EmbedClient",Fake):
                out,n,_=export_review(cfg,state/"review",1,0)
            self.assertEqual(n,1)
            manifest=json.loads((out/"manifest.json").read_text())
            self.assertEqual(manifest["samples"][0]["prediction"],"agents")
            self.assertEqual(manifest["samples"][0]["resolution"],"direct")
            # export_review forwards max_file_bytes to trajectories.
            seen_max=[]
            orig=__import__("atif_analytics.adapters",fromlist=["trajectories"]).trajectories
            def spy(path,fmt,**kwargs):
                seen_max.append(kwargs.get("max_bytes"))
                yield from orig(path,fmt,**kwargs)
            cfg_obj=json.loads(cfg.read_text());cfg_obj["max_file_bytes"]=8192
            cfg.write_text(json.dumps(cfg_obj))
            with patch("atif_analytics.review_bridge.trajectories",spy):
                export_review(cfg,state/"review-cap",1,0)
            self.assertEqual(seen_max,[8192])
