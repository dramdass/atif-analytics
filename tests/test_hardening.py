"""Regression tests for the 2026-12-28 hardening branch. Synthetic fixtures only."""
import base64,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

from atif_analytics.adapters import antigravity,claude_history
from atif_analytics.core import timestamp
from atif_analytics.safe_io import read_regular_lines_prefix,split_lines


def trace(sid,messages,extra=None):
    out={"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":[{"source":"user","step_id":i,"message":m} for i,m in enumerate(messages,1)]}
    if extra:out["extra"]=extra
    return out


class RecordParsing(unittest.TestCase):
    def test_unicode_line_separators_inside_json_strings_are_kept(self):
        texts=["plain","two\u2028parts","three\u2029parts","four\u0085parts"]
        with tempfile.TemporaryDirectory() as d:
            h=Path(d)/"history.jsonl"
            h.write_text("\r\n".join(json.dumps({"sessionId":"a","display":t},ensure_ascii=False) for t in texts)+"\n",encoding="utf-8",newline="")
            self.assertEqual([s["message"] for t in claude_history(h) for s in t["steps"]],texts)
            a=Path(d)/"run.jsonl"
            a.write_text("\n".join(json.dumps({"source":"USER_EXPLICIT","type":"USER_INPUT","content":t},ensure_ascii=False) for t in texts),encoding="utf-8")
            self.assertEqual([s["message"] for s in antigravity(a)["steps"]],texts)
            lines,_=read_regular_lines_prefix(a,150)
            self.assertEqual([json.loads(x)["content"] for x in lines],texts)
        self.assertEqual(split_lines(""),[])
        self.assertEqual(split_lines("a\r\n\nb\n"),["a","","b"])

    def test_out_of_range_timestamp_does_not_fail_the_source(self):
        self.assertIsNone(timestamp("0001-01-01T00:00:00+14:00"))
        self.assertIsNone(timestamp("9999-12-31T23:59:59-14:00"))


class Embed:
    def __init__(self,*_):pass
    def scores(self,texts):return [{"topic":["other",.40,.01],"intent":["other",.40,.01]} for _ in texts]
    def close(self):pass


class Census(unittest.TestCase):
    def corpus(self,d,**extra):
        (d/"in").mkdir();cfg=d/"config.json"
        cfg.write_text(json.dumps({"state_dir":str(d/"state"),"sources":[{"format":"atif","harness":"ATIF","globs":[str(d/"in"/"*.json")]}],"semantic":{"python":"fixture"},**extra}))
        return cfg

    def test_lexical_and_semantic_select_the_same_capture(self):
        from atif_analytics.core import aggregate,summarize_trajectory
        from atif_analytics.semantic import analyze_run,dedup_semantic
        full=trace("same",["Build a"]*2)
        partial=trace("same",["Build a"]*5,{"partial_capture":True,"capture_kind":"message-projection"})
        for order in ((full,partial),(partial,full)):
            lexical=aggregate([summarize_trajectory(o,"ATIF") for o in order],{})
            semantic=dedup_semantic([analyze_run(o,"ATIF",Embed()) for o in order])
            self.assertEqual((lexical["inputs"],sum(r["inputs"] for r in semantic)),(2,2))

    def test_lexical_cache_is_rebuilt_when_rules_or_converters_change(self):
        from atif_analytics import cli
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);cfg=self.corpus(d)
            for i in range(5):(d/"in"/f"{i}.json").write_text(json.dumps(trace(f"s{i}",["Build a prototype"])))
            reads=[];real=cli.trajectories
            def spy(path,fmt,**kw):
                reads.append(path);yield from real(path,fmt,**kw)
            with patch("atif_analytics.cli.trajectories",spy):
                cli.refresh(cfg,10);self.assertEqual(len(reads),5)
                cli.refresh(cfg,10);self.assertEqual(len(reads),5)
                with patch("atif_analytics.cli.converter_identity",return_value=("next","digest")):
                    cli.refresh(cfg,10)
                self.assertEqual(len(reads),10)

    def test_truncated_caches_cause_a_rescan(self):
        from atif_analytics.cli import refresh
        from atif_analytics.semantic_runner import refresh_semantic
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);cfg=self.corpus(d);(d/"in"/"a.json").write_text(json.dumps(trace("a",["Build a prototype"])))
            with patch("atif_analytics.semantic_runner.EmbedClient",Embed):
                first=(refresh(cfg,10)["inputs"],refresh_semantic(cfg,10)["inputs"])
                for name in ("cache.json","semantic-cache.json","semantic-work-cache.json"):(d/"state"/name).write_text("")
                self.assertEqual((refresh(cfg,10)["inputs"],refresh_semantic(cfg,10)["inputs"]),first)


def remote(files):
    """Fake gh api over a dict of published files; returns (run, writes)."""
    from types import SimpleNamespace
    writes=[]
    def run(cmd,**kw):
        path=cmd[2];method=cmd[cmd.index("--method")+1] if "--method" in cmd else "GET"
        if method!="GET":writes.append((method,path))
        def ok(v):return SimpleNamespace(returncode=0,stdout=json.dumps(v),stderr="")
        if path=="user":return ok({"login":"user"})
        if path=="repos/user/repo":return ok({"owner":{"login":"user"},"default_branch":"main"})
        if path.startswith("repos/user/repo/contents/") and method=="GET":
            name=path.removeprefix("repos/user/repo/contents/").split("?")[0]
            if name not in files:return SimpleNamespace(returncode=1,stdout="",stderr="HTTP 404")
            return ok({"sha":"old","content":base64.b64encode(json.dumps(files[name]).encode()).decode()})
        return ok({"sha":"new","object":{"sha":"new"},"tree":{"sha":"tree"},"commit":{"sha":"new"}})
    return run,writes


class PublishingGates(unittest.TestCase):
    def setUp(self):
        from atif_analytics.core import aggregate,summarize_trajectory
        from atif_analytics.flow import aggregate_flow
        from atif_analytics.semantic import aggregate_semantic,analyze_run
        runs=[trace(f"s{i}",["Build a prototype"]) for i in range(6)];cov={"discovered":6,"processed":6}
        self.public=aggregate([summarize_trajectory(r,"ATIF") for r in runs],cov)
        self.rows=[analyze_run(r,"ATIF",Embed()) for r in runs]
        self.semantic=aggregate_semantic(self.rows,cov);self.flow=aggregate_flow(self.rows,self.semantic)
        self.cov=cov

    def paired(self,files,semantic=None,flow=None,public=None):
        from atif_analytics.semantic_runner import publish_semantic
        run,writes=remote(files)
        with patch("atif_analytics.semantic_runner.subprocess.check_output",return_value="tok"),patch("atif_analytics.semantic_runner.subprocess.run",run):
            return publish_semantic(semantic or self.semantic,"user/repo","user",flow or self.flow,public=public),writes

    def test_lexical_file_cannot_move_without_its_companions(self):
        from atif_analytics.cli import publish
        run,writes=remote({"data/semantic-snapshot.json":self.semantic})
        with patch("atif_analytics.cli.subprocess.check_output",return_value="tok"),patch("atif_analytics.cli.subprocess.run",run):
            self.assertIn("paired snapshots present",publish(self.public,"user/repo","user"))
        self.assertEqual(writes,[])

    def test_companions_cannot_move_without_the_lexical_file(self):
        message,writes=self.paired({"data/public-snapshot.json":self.public})
        self.assertIn("matching lexical aggregate required",message);self.assertEqual(writes,[])
        message,_=self.paired({"data/public-snapshot.json":self.public},public=self.public)
        self.assertEqual(message,"published paired semantic and flow aggregates")

    def test_legacy_schema_and_lower_thresholds_are_not_publishable(self):
        from atif_analytics.flow import aggregate_flow
        from atif_analytics.semantic import aggregate_semantic
        with self.assertRaisesRegex(ValueError,"flow threshold"):
            self.paired({},flow=aggregate_flow(self.rows,self.semantic,k=2))
        legacy={k:v for k,v in self.semantic.items() if k!="privacy"};legacy["schema"]="atif-analytics/semantic-v2"
        legacy["by_intent"]={i:{k:v or 0 for k,v in row.items()} for i,row in legacy["by_intent"].items()}
        legacy["formal"]={k:v or 0 for k,v in legacy["formal"].items()}
        with self.assertRaisesRegex(ValueError,"not publishable"):self.paired({},semantic=legacy)
        strict=aggregate_semantic(self.rows,self.cov,min_count=6,min_sessions=6)
        message,writes=self.paired({"data/semantic-snapshot.json":strict})
        self.assertIn("lower privacy threshold",message);self.assertEqual(writes,[])


def record(sid,capture,turns):
    """One private semantic record from (move, action) pairs; no text involved."""
    from collections import Counter
    from atif_analytics.flow import record_paths
    from atif_analytics.semantic import FOLLOW,FORMAL_KEYS,INTERVENTIONS
    moves=[m for m,_ in turns];actions=[a if capture=="full" else "not_observable" for _,a in turns]
    follow=Counter({c:0 for c in FOLLOW});by={i:Counter({c:0 for c in FOLLOW}) for i in INTERVENTIONS}
    for m,a in zip(moves,actions):
        if m not in INTERVENTIONS:continue
        columns=[capture] if a=="not_observable" else ["tool_activity","verification_activity"] if a=="verification_like" else [a]
        for c in columns:follow[c]+=1;by[m][c]+=1
    n=len(turns);harness={"full":"Claude","history_only":"Claude History","message_only":"Antigravity"}[capture]
    return {"id":sid,"harness":harness,"inputs":n,"topics":{"agents":n},"resolution":{"direct":n},
            "intents":dict(Counter("other" if m=="unknown" else m for m in moves)),"followthrough":dict(follow),
            "formal":{k:0 for k in FORMAL_KEYS},"by_intent":{i:dict(v) for i,v in by.items()},"capture":capture,"flow":record_paths(capture,moves,actions)}


class CommandLine(unittest.TestCase):
    def call(self,*args):
        import io,sys
        from contextlib import redirect_stderr,redirect_stdout
        from atif_analytics.cli import main
        out,err=io.StringIO(),io.StringIO();code=0
        with patch.object(sys,"argv",["atif-analytics",*map(str,args)]),redirect_stdout(out),redirect_stderr(err):
            try:main()
            except SystemExit as e:
                code=e.code
                if isinstance(code,str):err.write(code);code=1
        return code or 0,out.getvalue(),err.getvalue()

    def test_expected_failures_exit_nonzero_without_a_traceback_or_content(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);bad=d/"bad.json";bad.write_text('{"PRIVATE_SENTINEL": ')
            good=d/"good.json";good.write_text(json.dumps(trace("a",["Build a prototype"])))
            for args in (("analyze",bad),("analyze",d/"absent.json"),("refresh","--config",d/"absent.json"),("refresh","--config",bad),("publish",bad,"--repo","a/b","--user","a")):
                with self.subTest(args=args[0]):
                    code,out,err=self.call(*args)
                    self.assertEqual(code,1);self.assertNotIn("PRIVATE_SENTINEL",out+err);self.assertNotIn("Traceback",err);self.assertTrue(err)
            code,out,err=self.call("analyze",good,bad)
            self.assertEqual((code,json.loads(out)["inputs"]),(0,1));self.assertIn("1 of 2",err)
            self.assertEqual(self.call("--version")[0],0)

    def test_shrinking_census_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/"in").mkdir();cfg=d/"config.json"
            cfg.write_text(json.dumps({"state_dir":str(d/"state"),"sources":[{"format":"atif","harness":"ATIF","globs":[str(d/"in"/"*.json")]}]}))
            for i in range(3):(d/"in"/f"{i}.json").write_text(json.dumps(trace(f"s{i}",["Build a prototype"])))
            self.assertEqual(self.call("refresh","--config",cfg)[2],"")
            (d/"in"/"0.json").unlink()
            code,_,err=self.call("refresh","--config",cfg)
            self.assertEqual(code,0);self.assertIn("census shrank from 3 to 2",err)


class JointSuppression(unittest.TestCase):
    COVERAGE={"discovered":1,"processed":1}

    def release(self,rows):
        from atif_analytics.flow import aggregate_flow,paired_privacy_audit
        from atif_analytics.semantic import aggregate_semantic
        semantic=aggregate_semantic(rows,self.COVERAGE);flow=aggregate_flow(rows,semantic)
        self.assertTrue(paired_privacy_audit(semantic,flow)["ok"])
        return semantic,flow

    def test_trajectory_prefixes_and_paths_leave_no_small_remainder(self):
        rows=[record(f"one{i}","history_only",[("correction",None)]) for i in range(8)]
        rows+=[record(f"two{i}","history_only",[("unknown",None),("correction",None)]) for i in range(3)]
        rows+=[record(f"mix{i}","history_only",[("approval",None),("question",None)]) for i in range(3)]
        rows+=[record(f"rest{i}","history_only",[("unknown",None)]*(1+i%3)) for i in range(30)]
        semantic,flow=self.release(rows)
        ended=[p["count"] for p in flow["intervention"]["paths"] if (p["intent"],p["next_move"])==("correction","none")]
        shown=[p["count"] for p in flow["trajectories"]["paths"] if p["moves"]==["correction","end_of_capture"]]
        self.assertEqual((ended,shown),([11],[]))
        self.assertEqual(sum(p["count"] for p in flow["trajectories"]["paths"]),len(rows))

    def test_audit_reports_small_trajectory_remainders(self):
        import copy
        from atif_analytics.flow import paired_privacy_audit,snapshot_digest
        rows=[record(f"one{i}","history_only",[("correction",None)]) for i in range(8)]
        rows+=[record(f"two{i}","history_only",[("unknown",None),("correction",None)]) for i in range(3)]
        rows+=[record(f"rest{i}","history_only",[("unknown",None)]) for i in range(30)]
        semantic,flow=self.release(rows);bad=copy.deepcopy(flow)
        bad["trajectories"]["paths"]=[{"capture":"history_only","moves":["correction","end_of_capture"],"count":8},{"capture":"history_only","moves":["suppressed"],"count":33}]
        bad["snapshot_digest"]=snapshot_digest(bad)
        self.assertIn("flow_trajectory_path_residual",{x["kind"] for x in paired_privacy_audit(semantic,bad)["findings"]})

    def test_withheld_cells_are_not_bounded_below_the_threshold(self):
        from collections import Counter
        from atif_analytics.semantic import INTERVENTIONS,STRATA,_bounded_small_cells
        tables=(
            [[0,0,0,0,0,0],[1,0,0,0,0,0],[12,21,16,7,14,25],[0,0,1,0,0,1],[18,20,9,3,16,21]],
            [[10,11,13,8,4,0],[11,13,3,4,8,2],[12,15,10,5,7,0],[12,17,4,7,9,2],[20,19,7,9,6,0]],
        )
        for table in tables:
            rows=[]
            for intent,counts in zip(INTERVENTIONS,table):
                for (capture,action),n in zip(STRATA,counts):
                    rows+=[record(f"{len(rows)}-{j}",capture,[(intent,action)]) for j in range(n)]
            semantic,_=self.release(rows)
            withheld={(i,c) for i,row in semantic["by_intent"].items() for c,v in row.items() if v is None}
            cells=Counter({(i,*s):n for i,counts in zip(INTERVENTIONS,table) for s,n in zip(STRATA,counts)})
            self.assertTrue(withheld);self.assertEqual(_bounded_small_cells(cells,withheld,5),[])
            # Disclosing one more withheld neighbour must be able to trip the check.
            self.assertTrue(any(_bounded_small_cells(cells,withheld-{x},5) for x in withheld))


if __name__=="__main__":unittest.main()
