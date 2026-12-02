"""Manuscript References must list every paper the manuscript cites.

Seen in AGSI Case1: Update Manuscript rewrote title/abstract, results,
discussion and conclusion. The unchanged Introduction and Methodology were
taken from the assembled manuscript, whose [REF_N] markers had already been
stripped, so Severen 2021, DellaVigna 2025 and Watts 2020 were cited in the
text but missing from References.

Seen in AGSI Case4: the writer produced "[REF_1 not pre-registered]", which
neither the stripper nor the reference compiler recognised, so it was left
in the final text.
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.citation_tools import (  # noqa: E402
    ref_numbers_in, strip_ref_markers, ref_numbers_by_inline_citation,
)


def paper(pid, authors, year, title):
    return {"paper_id": pid, "authors": authors, "year": year, "title": title,
            "venue": "J", "doi": ""}


CITATION_STORE = {
    "1": paper("p1", ["Michael Bleaney", "Akira Nishiyama"], 2004, "Income inequality"),
    "3": paper("p3", ["Stefano DellaVigna", "Guido Imbens", "Woojin Kim"], 2025, "Spatial errors"),
    "6": paper("p6", ["Nick Watts", "Markus Amann", "Nigel Arnell"], 2020, "Lancet Countdown"),
    "15": paper("p15", ["Christopher Severen"], 2021, "Commuting"),
    "22": paper("p22", [], 2015, "No authors"),
}


class RefMarkers(unittest.TestCase):

    def test_malformed_and_grouped_markers_are_recognised(self):
        text = ("GWR (Brunsdon 1996 [REF_1 not pre-registered]). "
                "Others [REF_3, REF_6] and [REF_15; REF_22] and [REF_7][REF_8].")
        self.assertEqual(ref_numbers_in(text), {"1", "3", "6", "15", "22", "7", "8"})

    def test_strip_removes_every_marker_form(self):
        text = ("A (Smith, 2020) [REF_1]. B [REF_1 not pre-registered].\n"
                "C (Jones, 2019) [REF_3, REF_5].")
        out = strip_ref_markers(text)
        self.assertNotIn("REF_", out)
        self.assertEqual(out, "A (Smith, 2020). B.\nC (Jones, 2019).")

    def test_ordinary_brackets_are_kept(self):
        text = "See [Figure 2](fig.png) and [1] and [REFERENCE]."
        self.assertEqual(strip_ref_markers(text), text)
        self.assertEqual(ref_numbers_in(text), set())

    def test_inline_citations_match_without_markers(self):
        text = ("Prior work (DellaVigna et al., 2025; Watts et al., 2020) and "
                "Severen (2021). Bleaney & Nishiyama 2004. (Unknown, 2015)")
        self.assertEqual(ref_numbers_by_inline_citation(text, CITATION_STORE),
                         {"1", "3", "6", "15"})


def _import_pipeline():
    # agents/__init__ imports the modeling agent (scipy), which may be
    # unavailable; the reporting pipeline never touches it.
    import types
    for name in ("agents.modeling_agent", "agents.modeling_agent.agm_modeling_agent"):
        if name not in sys.modules:
            try:
                __import__(name)
            except Exception:
                mod = types.ModuleType(name)
                mod.ModelingAgent = type("ModelingAgent", (), {})
                sys.modules[name] = mod
    import agents.reporting_agent.manuscript_pipeline as mp
    return mp


INTRO = ("## 1. Introduction\n\nExposure matters (Watts et al., 2020) [REF_6]. "
         "Spatial errors (DellaVigna et al., 2025) [REF_3]. "
         "Commuting (Severen, 2021) [REF_15].")
METHODS = "## 2. Methodology\n\nWe follow (Bleaney and Nishiyama, 2004) [REF_1]."
RESULTS_OLD = "## 3. Results\n\nOld results."
RESULTS_NEW = "## 3. Results\n\nNew results (no citations)."


class UpdateKeepsCitationsOfUnchangedSections(unittest.TestCase):

    def setUp(self):
        self.mp = _import_pipeline()
        self.dir = tempfile.mkdtemp()
        sections = {"title_abstract": "# Title\n\n## Abstract\n\nText.",
                    "introduction": INTRO, "methodology": METHODS,
                    "results": RESULTS_OLD,
                    "discussion": "## 4. Discussion\n\nDiscussion.",
                    "conclusion": "## 5. Conclusion\n\nDone."}
        self.sections = sections
        assembled = self.mp._assemble_full(dict(sections))
        self.assertNotIn("REF_", assembled)
        self.ctx = {
            "output_dir": self.dir,
            "artifacts": {
                "citation_store": {k: dict(v) for k, v in CITATION_STORE.items()},
                "manuscript_content": assembled,
                # literature already present, so no network search runs
                "pre_searched_literature": [{"paper_id": "p1"}],
                "literature_by_role": {"foundational": []},
            },
        }
        self.patches = [
            mock.patch.object(self.mp, "write_results", lambda ctx, drafted_sections=None: RESULTS_NEW),
            mock.patch.object(self.mp, "build_manuscript_brief", lambda ctx: {}),
            mock.patch("agents.result_analysis_agent.report_converter.convert_md_report",
                       lambda *a, **k: None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _write_checkpoints(self):
        ckpt = os.path.join(self.dir, "manuscript_sections")
        os.makedirs(ckpt)
        for name, md in self.sections.items():
            with open(os.path.join(ckpt, f"{name}.md"), "w", encoding="utf-8") as f:
                f.write(md)

    def _references(self, result):
        return result["drafted_sections"]["references"]

    def test_unchanged_sections_from_checkpoints_keep_their_references(self):
        self._write_checkpoints()
        result = self.mp.build_update_manuscript_pipeline(self.ctx, sections_to_update=["results"])
        refs = self._references(result)
        for name in ("Watts", "DellaVigna", "Severen", "Bleaney"):
            self.assertIn(name, refs)
        self.assertIn("New results", result["manuscript_md"])
        self.assertNotIn("REF_", result["manuscript_md"])

    def test_without_checkpoints_inline_citations_are_matched(self):
        result = self.mp.build_update_manuscript_pipeline(self.ctx, sections_to_update=["results"])
        refs = self._references(result)
        for name in ("Watts", "DellaVigna", "Severen", "Bleaney"):
            self.assertIn(name, refs)
        self.assertNotIn("No authors", refs)

    def test_reference_failure_still_saves_the_manuscript(self):
        self._write_checkpoints()
        with mock.patch.object(self.mp, "compile_references", side_effect=RuntimeError("boom")):
            result = self.mp.build_update_manuscript_pipeline(self.ctx, sections_to_update=["results"])
        self.assertIn("Reference compilation failed", self._references(result))
        with open(os.path.join(self.dir, "manuscript.md"), encoding="utf-8") as f:
            self.assertIn("New results", f.read())

    def test_references_node_never_raises(self):
        state = {"ctx": self.ctx, "drafted_sections": dict(self.sections)}
        with mock.patch.object(self.mp, "compile_references", side_effect=RuntimeError("boom")):
            out = self.mp.references_node(state)
        self.assertIn("Reference compilation failed", out["drafted_sections"]["references"])


if __name__ == "__main__":
    unittest.main()
