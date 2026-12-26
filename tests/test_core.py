import json,time,unittest
from atif_analytics.core import summarize_trajectory, aggregate, validate_snapshot, human_text, strip_wrappers

def t(sid,after=None):
    steps=[{"step_id":1,"source":"user","message":"Verify inference benchmark and matched budget, SECRET_SENTINEL","timestamp":"2026-12-24T01:00:00Z"},
           {"step_id":2,"source":"agent","message":"ignore this private text"},
           {"step_id":3,"source":"user","message":"<system-reminder>credential SECRET</system-reminder>"}]
    if after:steps.append({"step_id":4,"source":"user","message":after})
    return {"schema_version":"ATIF-v1.8","trajectory_id":sid,"steps":steps}

class TestCore(unittest.TestCase):
    def test_private_aggregate(self):
        r=summarize_trajectory(t("secret-session"),"Claude")
        self.assertEqual(r["inputs"],1)
        s=aggregate([r],{"discovered":1,"processed":1})
        self.assertEqual(s["strict_controls"]["inputs"],1)
        self.assertNotIn("SECRET",json.dumps(s))
        self.assertNotIn("secret-session",json.dumps(s))
    def test_dedup_longer_session(self):
        a=summarize_trajectory(t("x"),"Claude")
        b=summarize_trajectory(t("x","Actually use a held-out test"),"Claude")
        self.assertEqual(aggregate([a,b],{"discovered":2,"processed":2})["inputs"],2)
    def test_history_fallback_prefers_transcript(self):
        full=summarize_trajectory(t("x"),"Claude")
        history=summarize_trajectory(t("x","Try a benchmark"),"Claude History")
        distinct=summarize_trajectory(t("y"),"Claude History")
        s=aggregate([history,full,distinct],{"discovered":3,"processed":3})
        self.assertEqual(s["sessions"],2)
        self.assertEqual(s["inputs"],2)
        self.assertEqual({r["harness"]:r["inputs"] for r in s["sources"]},{"Claude":1,"Claude History":1})

    def test_schema_rejection(self):
        s=aggregate([summarize_trajectory(t("x"),"Claude")],{"discovered":1,"processed":1})
        s["raw_prompt"]="not allowed"
        with self.assertRaises(ValueError):validate_snapshot(s)
    def test_unsupported(self):
        with self.assertRaises(ValueError):summarize_trajectory({"messages":[]},"Claude")

    def test_wrapper_cross_tag_preserved(self):
        # Mismatched tags must never delete legitimate text between them.
        self.assertEqual(strip_wrappers("<system-reminder>foo</tool_result>"),"<system-reminder>foo</tool_result>")
        self.assertEqual(
            human_text({"source":"user","message":"keep <system-reminder>foo</tool_result> end"}),
            "keep <system-reminder>foo</tool_result> end",
        )
        self.assertEqual(
            human_text({"source":"user","message":'<TOOL_RESULT id="1">hidden</tool_result>visible'}),
            "visible",
        )

    def test_wrapper_redos_linear_time(self):
        for payload in (
            "<system-reminder>"*5000,
            "prefix "+"<system-reminder>"*5000,
            "<system-reminder"*5000,
            "<system-reminder>"*5000+"tail</tool_result>",
        ):
            t0=time.perf_counter()
            strip_wrappers(payload)
            human_text({"source":"user","message":payload})
            elapsed_ms=(time.perf_counter()-t0)*1000
            self.assertLess(elapsed_ms,1000.0,f"non-linear wrapper stripping: {elapsed_ms:.1f}ms")

    def test_patterns_have_no_duplicate_tokens(self):
        from atif_analytics.core import PATTERNS
        for name,pat in PATTERNS.items():
            inner=pat.removeprefix(r"\b(?:").removesuffix(r")\b")
            tokens=inner.split("|")
            self.assertEqual(len(tokens),len(set(tokens)),f"duplicate token in {name}")

if __name__=="__main__": unittest.main()
