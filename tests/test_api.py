import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings


class ApiTests(unittest.TestCase):
    def test_health_and_ask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                duckdb_path=str(root / "demo.duckdb"),
                trace_dir=str(root / "traces"),
                optimized_prompt_path=str(root / "missing.json"),
            )
            client = TestClient(create_app(settings))
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/ask", json={"question": "What is revenue by month?"})
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "success")
            self.assertGreater(payload["row_count"], 0)


if __name__ == "__main__":
    unittest.main()
