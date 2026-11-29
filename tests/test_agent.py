import tempfile
import unittest
from pathlib import Path

from app.agent.service import build_agent
from app.config import Settings
from app.llm.client import LLMResponse


class BadThenGoodLLM:
    model = "bad-then-good"

    def generate_sql(self, question, schema_text, previous_sql=None, error_feedback=None):
        if error_feedback:
            sql = "SELECT SUM(total) AS revenue FROM orders WHERE status = 'completed'"
        else:
            sql = "SELECT SUM(totl) AS revenue FROM orders WHERE status = 'completed'"
        return LLMResponse(sql=sql, model=self.model, input_tokens=10, output_tokens=10, latency_ms=1.0)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(
            duckdb_path=str(root / "demo.duckdb"),
            trace_dir=str(root / "traces"),
            optimized_prompt_path=str(root / "missing.json"),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_revenue_by_month(self):
        agent = build_agent(self.settings)
        result = agent.ask("What is revenue by month?")
        self.assertEqual(result["status"], "success")
        self.assertIn("date_trunc", result["sql"])
        self.assertGreater(result["row_count"], 0)

    def test_repairs_failed_sql(self):
        agent = build_agent(self.settings, llm=BadThenGoodLLM())
        result = agent.ask("What is total revenue?")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["attempts"], 2)

    def test_masks_customer_emails(self):
        agent = build_agent(self.settings)
        result = agent.ask("Show customer emails")
        self.assertEqual(result["status"], "success")
        self.assertTrue(all("***@" in row["email"] for row in result["rows"]))


if __name__ == "__main__":
    unittest.main()
