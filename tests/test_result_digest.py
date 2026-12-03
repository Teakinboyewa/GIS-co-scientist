"""The manuscript must be written from checked results, not from the plan.

Seen in AGSI Case1: the writers' step record was mostly the plan's own step
list (17,723 of 33,242 characters; 14 of 21 steps printed nothing), and the
output-file block, capped at 12,000 characters and filled alphabetically,
hid the spatial lag, spatial error and Moran's I result files. The abstract
reported none of them. Seen in AGSI Case4: no step ran, yet a manuscript was
written as if the analysis had been done.

The result digest reads each result table whole, keeps only findings whose
numbers are found in their source file, and states each objective's status.
"""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# agents/__init__ imports the modeling agent (scipy), which may be blocked on
# this machine; nothing here uses it.
for _name in ("agents.modeling_agent", "agents.modeling_agent.agm_modeling_agent"):
    if _name not in sys.modules:
        try:
            __import__(_name)
        except Exception:
            _mod = types.ModuleType(_name)
            _mod.ModelingAgent = type("ModelingAgent", (), {})
            sys.modules[_name] = _mod

from agents.result_analysis_agent import result_digest as rd  # noqa: E402


SPATIAL_LAG = pd.DataFrame({
    "variable": ["CONSTANT", "Gini Index", "W_pm25_mean_2019"],
    "estimate": [0.8304362627161339, 7.531771841180214, 0.41692372308217124],
    "std_err": [5.907173067752987, 12.622788112095343, 0.15776713949249305],
    "p_value": [0.8882009635504815, 0.5507206972512908, 0.008225941601629897],
    "n": [44, 44, 44],
})


def step(index, desc, status="completed", files=(), error=None):
    return {"step_index": index, "step_description": desc, "status": status,
            "error_message": error, "result": {"created_files": list(files), "output": ""}}


class Verification(unittest.TestCase):
    numbers = [0.41692372308217124, 0.008225941601629897, 44.0, 0.000031]

    def test_rounded_copies_are_accepted(self):
        self.assertTrue(rd.value_in_source(0.417, self.numbers))
        self.assertTrue(rd.value_in_source(0.4169, self.numbers))
        self.assertTrue(rd.value_in_source(0.008, self.numbers))
        self.assertTrue(rd.value_in_source(44, self.numbers))
        self.assertTrue(rd.value_in_source("0.417", self.numbers))

    def test_invented_or_transformed_values_are_rejected(self):
        self.assertFalse(rd.value_in_source(0.52, self.numbers))
        self.assertFalse(rd.value_in_source(41.7, self.numbers))      # as a percentage
        self.assertFalse(rd.value_in_source(-0.417, self.numbers))    # sign flipped
        self.assertFalse(rd.value_in_source(None, self.numbers))

    def test_p_value_bounds(self):
        self.assertTrue(rd.value_in_source("<0.001", self.numbers))
        self.assertFalse(rd.value_in_source("<0.001", [0.008, 0.5]))

    def test_a_finding_needs_every_number_found(self):
        ok, _ = rd.verify_finding({"value": 0.417, "p_value": 0.008, "n": 44}, self.numbers)
        self.assertTrue(ok)
        ok, problems = rd.verify_finding({"value": 0.417, "p_value": 0.03}, self.numbers)
        self.assertFalse(ok)
        self.assertIn("p_value", problems[0])


class BuildDigest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "tables"))
        self.lag = os.path.join(self.dir, "tables", "spatial_lag.csv")
        SPATIAL_LAG.to_csv(self.lag, index=False)
        self.units = os.path.join(self.dir, "county_values.csv")
        pd.DataFrame({"GEOID": range(300), "pm25": [i / 10 for i in range(300)]}).to_csv(self.units, index=False)
        self.moran = os.path.join(self.dir, "moran.json")
        with open(self.moran, "w", encoding="utf-8") as f:
            json.dump({"moran_I": 0.23697862112441562, "p_value": 0.009}, f)
        self.audit = os.path.join(self.dir, "join_audit.txt")
        with open(self.audit, "w", encoding="utf-8") as f:
            f.write("44 of 58 counties matched")
        self.ctx = {
            "output_dir": self.dir,
            "artifacts": {
                "research_plan_final": {
                    "research_question": "Is PM2.5 spatially dependent?",
                    "objectives": [
                        {"number": 1, "title": "Spatial models", "hypothesis": "H1",
                         "steps": [{"step_number": 1}, {"step_number": 2}, {"step_number": 3}]},
                        {"number": 2, "title": "Never run", "steps": [{"step_number": 1}]},
                    ],
                },
                "step_execution_results": {
                    "objective_1": [
                        # Recorded path no longer exists: resolved by name in output_dir.
                        step(1, "Prepare county values", files=["C:/old/place/county_values.csv", self.audit]),
                        step(2, "Fit spatial lag", files=[self.lag, self.moran]),
                        step(3, "Fit GWR", status="failed", error="singular matrix"),
                    ],
                },
            },
        }
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def fake_extract(self, system, user):
        self.calls.append(user.splitlines()[0])
        if "spatial_lag.csv" in user:
            self.assertIn("W_pm25_mean_2019", user)          # the whole table is sent
            return {"kind": "results", "findings": [
                {"statement": "Spatial lag of PM2.5 is positive", "statistic": "rho",
                 "value": 0.417, "p_value": 0.008, "n": 44, "where": "row W_pm25_mean_2019"},
                {"statement": "Gini effect", "statistic": "coefficient",
                 "value": 0.52, "p_value": 0.55, "n": 44, "where": "row Gini Index"},
            ]}
        if "moran.json" in user:
            return {"kind": "results", "findings": [
                {"statement": "PM2.5 clusters", "statistic": "Moran's I",
                 "value": 0.237, "p_value": 0.009, "n": None, "where": "moran_I"}]}
        return {"kind": "data", "findings": []}

    def build(self, **kw):
        return rd.build_result_digest(self.ctx, extract=self.fake_extract, **kw)

    def test_findings_are_checked_against_their_source(self):
        d = self.build()
        obj = d["objectives"][0]
        stats = {(f["statistic"], f["value"]) for f in obj["findings"]}
        self.assertEqual(stats, {("rho", 0.417), ("Moran's I", 0.237)})
        self.assertEqual([u["value"] for u in obj["unverified"]], [0.52])
        self.assertEqual(d["counts"]["findings"], 2)
        self.assertEqual(d["counts"]["unverified"], 1)
        self.assertTrue(os.path.isfile(os.path.join(self.dir, rd.DIGEST_FILE)))

    def test_large_tables_are_summarised_by_code_not_sent(self):
        d = self.build()
        self.assertFalse(any("county_values.csv" in c for c in self.calls))
        layer = d["data_layers"]["county_values.csv"]
        self.assertEqual(layer["rows"], 300)
        self.assertEqual(layer["numeric"]["pm25"]["max"], 29.9)
        self.assertIn("join_audit.txt", d["objectives"][0]["audit_files"])

    def test_objective_status_names_what_is_missing(self):
        d = self.build()
        by_key = {o["key"]: o for o in d["objectives"]}
        self.assertEqual(by_key["objective_1"]["status"], "partial")
        self.assertEqual(by_key["objective_1"]["missing"][0]["step"], 3)
        self.assertIn("singular matrix", by_key["objective_1"]["missing"][0]["reason"])
        self.assertEqual(by_key["objective_2"]["status"], "not_run")
        self.assertIn("planned but never run", by_key["objective_2"]["missing"][0]["reason"])

    def test_rendered_digest_for_writers(self):
        text = rd.render_result_digest(self.build())
        self.assertIn("rho = 0.417 (p = 0.008, n = 44)", text)
        self.assertIn("PARTIAL", text)
        self.assertIn("NOT RUN", text)
        self.assertIn("Fit GWR", text)
        self.assertNotIn("0.52", text)                        # unverified stays out
        self.assertIn("county_values.csv: 300 rows", text)

    def test_a_failed_read_is_recorded_not_raised(self):
        def broken(system, user):
            raise RuntimeError("model unavailable")
        d = rd.build_result_digest(self.ctx, extract=broken)
        self.assertEqual(d["result_files"]["spatial_lag.csv"]["status"], "error")
        self.assertEqual(d["counts"]["findings"], 0)

    def test_digest_is_reused_until_the_results_change(self):
        self.build()
        self.calls.clear()
        rd.ensure_result_digest(self.ctx, extract=self.fake_extract)
        self.assertEqual(self.calls, [])
        self.ctx["artifacts"]["step_execution_results"]["objective_1"][2]["status"] = "completed"
        d = rd.ensure_result_digest(self.ctx, extract=self.fake_extract)
        self.assertNotEqual(self.calls, [])
        self.assertEqual(d["objectives"][0]["status"], "completed")

    def test_a_run_with_no_executed_steps_says_so(self):
        self.ctx["artifacts"]["step_execution_results"] = {}
        text = rd.render_result_digest(self.build())
        self.assertIn("NO RESULTS", text)


class WritersUseTheDigest(unittest.TestCase):

    def setUp(self):
        import agents.reporting_agent.section_writers as sw
        self.sw = sw
        self.digest = {"objectives": [{
            "key": "objective_1", "title": "Spatial models", "status": "completed",
            "executed_steps": 2, "completed_steps": 2, "planned_steps": 2, "missing": [],
            "findings": [{"statement": "Spatial lag positive", "statistic": "rho", "value": 0.417,
                          "p_value": 0.008, "n": 44, "source": "lag.csv", "where": "row W"}],
            "data_layers": [], "figures": []}], "data_layers": {}}
        self.brief = {"research_question": "Q", "objectives": [],
                      "collated_results": {"objective_1": {"planned_steps": ["PLAN TEXT"]}},
                      "output_files": {}, "figure_catalog_text": "", "citation_store_snapshot": {}}
        self.messages = []

    def capture(self, ctx, **kw):
        self.messages.append(kw["user_message"])
        return "ok"

    def run_writers(self, digest):
        ctx = {"artifacts": {"manuscript_brief": {**self.brief, "result_digest": digest}}}
        with mock.patch.object(self.sw, "_run_pure_writer", self.capture), \
                mock.patch.object(self.sw, "_run_agentic_writer", self.capture):
            self.sw.write_title_abstract(ctx)
            self.sw.write_results(ctx, drafted_sections={})
        return self.messages

    def test_abstract_and_results_get_the_digest_instead_of_the_plan(self):
        for msg in self.run_writers(self.digest):
            self.assertIn("Result Digest", msg)
            self.assertIn("rho = 0.417", msg)
            self.assertNotIn("PLAN TEXT", msg)

    def test_without_a_digest_the_old_inputs_are_used(self):
        for msg in self.run_writers(None):
            self.assertNotIn("Result Digest", msg)
            self.assertIn("PLAN TEXT", msg)


if __name__ == "__main__":
    unittest.main()
