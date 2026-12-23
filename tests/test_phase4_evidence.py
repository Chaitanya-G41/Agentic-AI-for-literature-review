import re
import unittest

from src.agents.comparative import generate_heuristic_comparative_analysis
from src.agents.report_generator import build_dynamic_diagram_data, generate_research_gaps_flowchart
from src.agents.extraction import PaperSchema


def diagram(shared):
    papers = []
    for i, pid in enumerate(("local-" + "a"*24, "local-" + "b"*24)):
        quote = "High inference latency limits the deployment of this system in practice."
        if i and not shared:
            quote = "The small sample size limits the precision of the reported estimates."
        papers.append(PaperSchema(paper_id=pid, paper_title='Sensor "A" | [trial]', core_problem="Sensor calibration", methodology_summary="Sensor calibration", empirical_results="", explicit_limitations=quote))
    data = build_dynamic_diagram_data(schemas=papers, report_title="Sensor calibration")
    return papers, data, generate_research_gaps_flowchart(schemas=papers, diag_data=data)


class PhaseFourTests(unittest.TestCase):
    def test_shared_evidence(self):
        papers, data, chart = diagram(True)
        gaps = data["research_gaps"]["gaps"]
        shared = next(g for g in gaps if g["type"] == "synthesized_frontier_gap")
        self.assertEqual(set(shared["supporting_papers"]), {p.paper_id for p in papers})
        self.assertEqual(chart.count('"Shared evidence"'), 2 * sum(g["type"] == "synthesized_frontier_gap" for g in gaps))
        nodes = re.findall(r'^\s*((?:GAP|LIM|OPP)_\w+)\["',chart,re.M)
        self.assertEqual(len(nodes),len(set(nodes)))
        for left,right in re.findall(r'^\s*(\w+) (?:-->|-\. "Shared evidence" .->) (\w+)',chart,re.M):
            self.assertIn(left,nodes)
            self.assertIn(right,nodes)

    def test_unshared_evidence(self):
        _, _, chart = diagram(False)
        self.assertIn("No shared limitation",chart)
        self.assertNotIn('"Shared evidence"',chart)

    def test_matrix_uses_only_reported_data(self):
        pid = "local-" + "b"*24
        summaries = {"2210.03629": {"paper_title":""}, pid: {"empirical_results":{"evaluated_datasets":["HotpotQA","Oxford Flowers"]}}}
        analysis = generate_heuristic_comparative_analysis(summaries)
        self.assertEqual(analysis.dataset_overlap_matrix, {"HotpotQA":[pid],"Oxford Flowers":[pid]})
        self.assertNotIn("consistently outperforms",str(analysis))
        summaries[pid] = {}
        self.assertEqual(generate_heuristic_comparative_analysis(summaries).dataset_overlap_matrix,{})
