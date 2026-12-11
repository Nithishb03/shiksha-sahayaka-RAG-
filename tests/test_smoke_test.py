"""Offline tests for the production smoke-test client."""
import unittest
from io import BytesIO

from PyPDF2 import PdfReader

from scripts.smoke_test import SmokeTestError, make_test_pdf, run_smoke


class SmokeTestClientTests(unittest.TestCase):
    def test_generated_pdf_has_pdf_signature_and_eof(self):
        pdf = make_test_pdf()
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf)
        reader = PdfReader(BytesIO(pdf))
        self.assertEqual(len(reader.pages), 1)
        self.assertIn("smoke test evidence", reader.pages[0].extract_text().lower())

    def test_smoke_checks_successful_http_contract(self):
        calls = []
        def fake_request(url, method="GET", headers=None, body=None, timeout=45):
            calls.append((url, method, headers or {}, body))
            if url.endswith("/health"):
                return 200, {"status": "healthy", "qdrant": "connected", "redis": "connected"}
            if url.endswith("/ingest") and "X-API-Key" not in (headers or {}):
                return 401, {}
            if url.endswith("/ingest"):
                return 200, {"count": 1}
            return 200, {"grounded": False, "citations": []}

        self.assertTrue(run_smoke("https://example.test", "secret", request_fn=fake_request))
        self.assertEqual(len(calls), 4)

    def test_degraded_health_stops_smoke_checks(self):
        def fake_request(*args, **kwargs):
            return 503, {"status": "degraded"}
        with self.assertRaises(SmokeTestError):
            run_smoke("https://example.test", "secret", request_fn=fake_request)


if __name__ == "__main__":
    unittest.main()
