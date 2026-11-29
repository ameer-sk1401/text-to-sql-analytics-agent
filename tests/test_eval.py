import tempfile
import unittest
from pathlib import Path

from app.agent.service import build_agent
from app.config import Settings
from app.eval.harness import EvalCase, run_evaluation


class EvalTests(unittest.TestCase):
    def test_execution_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                duckdb_path=str(root / "demo.duckdb"),
                trace_dir=str(root / "traces"),
                optimized_prompt_path=str(root / "missing.json"),
            )
            agent = build_agent(settings)
            cases = [
                EvalCase(
                    id="1",
                    question="What is revenue by month?",
                    gold_sql="SELECT date_trunc('month', order_date) AS month, SUM(total) AS revenue FROM orders WHERE status = 'completed' GROUP BY 1 ORDER BY 1",
                ),
                EvalCase(
                    id="2",
                    question="How many customers do we have?",
                    gold_sql="SELECT COUNT(*) AS customer_count FROM customers",
                ),
            ]
            report = run_evaluation(agent, cases)
            self.assertEqual(report["summary"]["execution_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
