#!/usr/bin/env python3
"""Run authenticated end-to-end smoke checks against a deployed instance."""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class SmokeTestError(RuntimeError):
    pass


def make_test_pdf():
    """Build a tiny valid one-page PDF without third-party dependencies."""
    stream = b"BT /F1 12 Tf 50 750 Td (Shiksha Sahayaka smoke test evidence.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\\nstream\\n" + stream + b"\\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\\n".encode() + obj + b"\\nendobj\\n")
    xref = len(data)
    data.extend(f"xref\\n0 {len(objects) + 1}\\n0000000000 65535 f \\n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \\n".encode())
    data.extend(
        f"trailer\\n<< /Size {len(objects) + 1} /Root 1 0 R >>\\nstartxref\\n{xref}\\n%%EOF\\n".encode()
    )
    return bytes(data)


def request_json(url, method="GET", headers=None, body=None, timeout=45):
    request = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = {}
        return exc.code, payload


def multipart_pdf(pdf_bytes, filename="rag-smoke-test.pdf"):
    boundary = "----ShikshaSmoke" + uuid.uuid4().hex
    body = (
        f"--{boundary}\\r\\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\\r\\n'
        "Content-Type: application/pdf\\r\\n\\r\\n"
    ).encode() + pdf_bytes + f"\\r\\n--{boundary}--\\r\\n".encode()
    return boundary, body


def run_smoke(base_url, api_key, pdf_path=None, question=None, request_fn=request_json):
    base_url = base_url.rstrip("/")
    status, health = request_fn(base_url + "/health")
    if status != 200 or health.get("status") != "healthy":
        raise SmokeTestError("Health check failed or service dependencies are degraded.")
    if health.get("qdrant") != "connected" or health.get("redis") != "connected":
        raise SmokeTestError("Health endpoint did not confirm Qdrant and Redis connectivity.")
    print("PASS: /health reports Qdrant and Redis connected")

    pdf_bytes = Path(pdf_path).read_bytes() if pdf_path else make_test_pdf()
    boundary, body = multipart_pdf(pdf_bytes)
    content_type = "multipart/form-data; boundary=" + boundary
    status, _ = request_fn(base_url + "/ingest", "POST",
                           {"Content-Type": content_type}, body)
    if status != 401:
        raise SmokeTestError(f"Unauthenticated ingestion should return 401, got {status}.")
    print("PASS: unauthenticated /ingest returns 401")

    status, ingest = request_fn(base_url + "/ingest", "POST", {
        "Content-Type": content_type, "X-API-Key": api_key,
    }, body)
    if status != 200:
        raise SmokeTestError(f"Authenticated PDF ingestion failed with HTTP {status}.")
    print(f"PASS: authenticated PDF ingestion succeeded ({ingest.get('count', 'unknown')} chunks)")

    status, answer = request_fn(base_url + "/chat", "POST", {
        "Content-Type": "application/json",
    }, b'{"text":"What is the current weather on Mars today?"}')
    if status != 200 or answer.get("grounded") is not False:
        raise SmokeTestError("Out-of-scope chat did not return a fail-closed refusal.")
    print("PASS: out-of-scope /chat request returns grounded=false")

    if question:
        payload = json.dumps({"text": question}).encode()
        status, grounded = request_fn(base_url + "/chat", "POST", {
            "Content-Type": "application/json",
        }, payload)
        if status != 200 or grounded.get("grounded") is not True or not grounded.get("citations"):
            raise SmokeTestError("Grounded question did not return a cited answer.")
        print("PASS: optional grounded question returned citations")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("LIVE_BASE_URL"))
    parser.add_argument("--ingest-api-key", default=os.getenv("INGEST_API_KEY"))
    parser.add_argument("--pdf", help="Optional PDF to ingest instead of a generated test PDF")
    parser.add_argument("--question", help="Optional question expected to be answerable from the uploaded PDF")
    args = parser.parse_args()
    if not args.base_url or not args.ingest_api_key:
        parser.error("Provide --base-url and --ingest-api-key, or set LIVE_BASE_URL and INGEST_API_KEY.")
    try:
        run_smoke(args.base_url, args.ingest_api_key, args.pdf, args.question)
    except (SmokeTestError, OSError, ValueError) as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        return 1
    print("All production smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
