import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("atif_evals"),"requires pinned atif-evals")
class DecisionReceiptTests(unittest.TestCase):
    def test_shared_join_and_fail_closed(self):
        try:
            from atif_evals.receipts import SCHEMA,DIGEST,raw_digest,join,open_directory
        except ImportError:
            self.skipTest("requires atif-evals v0.1.11")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);traces=root/"traces";traces.mkdir()
            decision="f"*64
            trace={"schema_version":"ATIF-v1.8","trajectory_id":"private-id","agent":{"name":"synthetic","version":"1"},
                   "extra":{"partial_capture":True,"capture_kind":"decision-candidate-only","decision_id":decision,"numeric":0.0},
                   "steps":[{"step_id":1,"source":"user","message":"PRIVATE_SENTINEL"},{"step_id":2,"source":"agent","message":"claim success"}]}
            (traces/"candidate.json").write_text(json.dumps(trace))
            receipt=root/"receipt.json"
            raw=json.dumps({"schema":SCHEMA,"trace_digest_algorithm":DIGEST,"outcomes":[{"decision_id":decision,"trace_sha256":raw_digest(trace),"outcome":"failed"}]}).encode()
            receipt.write_bytes(raw);h=hashlib.sha256(raw).hexdigest()
            command=[sys.executable,"-m","atif_analytics","diagnose-receipts",str(traces),"--receipts",str(receipt),"--receipt-sha256",h]
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),join(traces,receipt,h))
            self.assertNotIn("private-id",result.stdout)
            self.assertNotIn("PRIVATE_SENTINEL",result.stdout)
            self.assertEqual(json.loads(result.stdout)["full_trajectory_eligible"],0)
            candidate=traces/"candidate.json"
            original=candidate.read_text()
            candidate.write_text(original.replace('"numeric": 0.0','"numeric": 1e-9999'))
            bad_number=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(bad_number.returncode,0)
            self.assertEqual(bad_number.stdout,"")
            candidate.write_text(original)
            receipt.write_bytes(raw.replace(b"failed",b"passed"))
            bad=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(bad.returncode,0)
            self.assertEqual(bad.stdout,"")
            self.assertNotIn(str(root),bad.stderr)
