"""Regression tests for the 2026-12-28 hardening branch. Synthetic fixtures only."""
import json,os,tempfile,unittest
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


if __name__=="__main__":unittest.main()
