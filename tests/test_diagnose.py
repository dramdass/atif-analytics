import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from importlib.util import find_spec
from atif_analytics.diagnose import diagnose,write_private_queue

@unittest.skipUnless(find_spec("atif_evals"),"requires shared atif-evals response windows")
class TestDiagnose(unittest.TestCase):
    def fixture(self,path,capture=None,tid="secret-session"):
        steps=[{"source":"user","step_id":1,"message":"Verify PRIVATE_SENTINEL"},
               {"source":"agent","step_id":2,"message":"claimed verification"},
               {"source":"user","step_id":3,"message":"Actually fix it"},
               {"source":"agent","step_id":4,"message":"running","tool_calls":[{"tool_call_id":"c1","function_name":"pytest","arguments":{}}]},
               {"source":"user","step_id":5,"message":"Measure again"}]
        obj={"schema_version":"ATIF-v1.8","trajectory_id":tid,"agent":{"name":"example","version":"1"},"steps":steps}
        if capture:obj["extra"]={"capture_kind":"message-projection","partial_capture":True}
        path.write_text(json.dumps(obj))
    def test_observed_partial_and_private_queue(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";b=p/"b.json";self.fixture(a);self.fixture(b,True,"partial-secret")
            r,q=diagnose([a,b],1)
            self.assertEqual((r["inputs"],r["sessions"],r["observed_inputs"]),(6,2,3))
            self.assertEqual(r["actions"]["verification_like"],1)
            slices={x["id"]:x for x in r["review_slices"]}
            self.assertEqual(slices["evidence_without_verification_marker"]["inputs"],2)
            self.assertEqual(slices["evidence_unobservable"]["inputs"],2)
            self.assertEqual(slices["correction_after_recorded_response"]["inputs"],1)
            self.assertNotIn("secret",json.dumps(r));self.assertNotIn("PRIVATE_SENTINEL",json.dumps(q))
            self.assertTrue(all(len(x["samples"])<=1 for x in q["slices"]))
            out=p/"queue.json";write_private_queue(out,q)
            self.assertEqual(out.stat().st_mode&0o077,0)
            with self.assertRaises(FileExistsError):write_private_queue(out,q)
            proc=subprocess.run([sys.executable,"-m","atif_analytics","diagnose",str(a),str(b)],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(json.loads(proc.stdout),r)
    def test_duplicate_invalid_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"a.json";b=p/"b.json";self.fixture(a);self.fixture(b)
            with self.assertRaises(ValueError):diagnose([a,b])
            b.write_text("bad")
            with self.assertRaises(ValueError):diagnose([a,b])
            with self.assertRaises(ValueError):diagnose([])


    def test_explicit_shared_vendor_normalization_no_copy(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/"chat.jsonl"
            a.write_text(json.dumps({"id":"vendor-private-id","messages":[{"role":"system","content":"private system"},{"role":"user","content":"Verify the fixture"},{"role":"assistant","content":"I checked"}]})+"\n")
            report,queue=diagnose([a],fmt="openai-chat")
            self.assertEqual(report["inputs"],1);self.assertEqual(report["evidence_markers"]["inputs"],1)
            self.assertEqual(report["actions"]["response_only"],1)
            self.assertNotIn("vendor-private-id",json.dumps(report))
            self.assertEqual(sorted(x.name for x in p.iterdir()),["chat.jsonl"])
            from atif_evals.convert import convert
            from atif_evals.atif import load
            [normalized]=convert(a,"openai-chat",p/"review")
            t=load(normalized)
            sample=queue["slices"][0]["samples"][0]
            self.assertEqual(sample["trajectory_id"],t.trajectory_id)
            self.assertEqual(sample["step_id"],next(s.step_id for s in t.steps if s.source=="user"))

    def test_rejects_symlinks_fifos_and_oversized_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);real=p/"real.json";self.fixture(real)
            link=p/"link.json";os.symlink(real,link)
            with self.assertRaises(ValueError):diagnose([link])
            subdir=p/"sub";subdir.mkdir();os.symlink(real,subdir/"a.json")
            with self.assertRaises(ValueError):diagnose([subdir])
            dirlink=p/"dirlink";os.symlink(subdir,dirlink)
            with self.assertRaises(ValueError):diagnose([dirlink])
            fifo=p/"pipe.json";os.mkfifo(fifo)
            with self.assertRaises(ValueError):diagnose([fifo])
            with self.assertRaises(ValueError):diagnose([real],max_file_bytes=32)

    def test_rejects_orphan_v2_files_including_gz_and_mutated_vendor_input(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            # Explicit .gz v2 artifacts rejected.
            for suffix in (".atif.jsonl",".atif-e.jsonl",".atif.jsonl.gz",".atif-e.jsonl.gz"):
                f=p/("trace"+suffix)
                f.write_text('{"type":"meta"}\n')
                with self.subTest(explicit=suffix), self.assertRaises(ValueError):
                    diagnose([f])
            # Orphan v2 files (including .gz) in a directory rejected, even alongside valid v1 files.
            for idx,suffix in enumerate((".atif.jsonl",".atif-e.jsonl",".atif.jsonl.gz",".atif-e.jsonl.gz")):
                sub=p/f"orphan_{idx}";sub.mkdir()
                self.fixture(sub/"ok.json",tid=f"ok-{idx}")
                (sub/("orphan"+suffix)).write_text('{"type":"meta"}\n')
                with self.subTest(orphan=suffix), self.assertRaises(ValueError):
                    diagnose([sub])
            # Dual-write directory (v1 .json counterpart present) succeeds.
            dual=p/"dual";dual.mkdir()
            self.fixture(dual/"run.json",tid="dual-1")
            (dual/"run.atif.jsonl").write_text('{"type":"meta"}\n')
            (dual/"run.atif-e.jsonl.gz").write_bytes(b"gz")
            report,_=diagnose([dual])
            self.assertEqual(report["sessions"],1)
            # Vendor file mutated during iter_trajectories is rejected BEFORE yielding/processing.
            chat=p/"chat.jsonl"
            chat.write_text(json.dumps({"id":"v1","messages":[{"role":"user","content":"Verify the fixture"},{"role":"assistant","content":"Done"}]})+"\n")
            from atif_evals.convert import iter_trajectories as real_iter
            def mutating_iter(file,fmt):
                for t in real_iter(file,fmt):
                    yield t
                    chat.write_text(chat.read_text()+" ")
            with patch("atif_evals.convert.iter_trajectories",mutating_iter):
                with self.assertRaises(ValueError):
                    diagnose([chat],fmt="openai-chat")

    def test_write_private_queue_rejects_nan(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"nan-queue.json"
            with self.assertRaises(ValueError):
                write_private_queue(out,{"bad":float("nan")})
