"""
eval/ingest_contracts.py
------------------------
Uploads all contract files from data/sample_contracts/ to the running
backend API so they are indexed in pgvector before running the eval suite.

Usage:
    # Backend must be running on localhost:8000
    python eval/ingest_contracts.py

    # Point at a different backend
    python eval/ingest_contracts.py --api-url http://localhost:9000
"""

import argparse
import os
import sys
import json
import urllib.request
import urllib.error

CONTRACTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "sample_contracts",
)


def upload_file(api_url: str, filepath: str) -> dict:
    filename = os.path.basename(filepath)
    with open(filepath, "rb") as f:
        file_bytes = f.read()

    # Build a minimal multipart/form-data body by hand (no external deps)
    boundary = "----FormBoundary7MA4YWxkTrZu0gW"
    ext = filename.rsplit(".", 1)[-1].lower()
    mime = "application/pdf" if ext == "pdf" else "text/plain"

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{api_url}/api/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main():
    parser = argparse.ArgumentParser(description="Ingest sample contracts into the RAG backend")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Backend base URL")
    args = parser.parse_args()

    if not os.path.isdir(CONTRACTS_DIR):
        print(f"ERROR: contracts directory not found: {CONTRACTS_DIR}")
        sys.exit(1)

    files = sorted(
        f for f in os.listdir(CONTRACTS_DIR)
        if f.endswith(".pdf") or f.endswith(".txt")
    )

    if not files:
        print(f"No .pdf or .txt files found in {CONTRACTS_DIR}")
        sys.exit(1)

    print(f"Found {len(files)} contract(s) in {CONTRACTS_DIR}")
    print(f"Uploading to {args.api_url}\n")

    success, failed = [], []

    for filename in files:
        filepath = os.path.join(CONTRACTS_DIR, filename)
        print(f"  Uploading {filename} ...", end=" ", flush=True)
        try:
            result = upload_file(args.api_url, filepath)
            print(
                f"OK  (id={result['document_id']}, "
                f"{result['total_chunks']} chunks, "
                f"{result['total_pages']} pages)"
            )
            success.append(filename)
        except urllib.error.HTTPError as e:
            body = e.read().decode()
            print(f"FAILED  HTTP {e.code}: {body}")
            failed.append(filename)
        except urllib.error.URLError as e:
            print(f"FAILED  Could not reach backend: {e.reason}")
            failed.append(filename)
        except Exception as e:
            print(f"FAILED  {e}")
            failed.append(filename)

    print(f"\n{'─' * 50}")
    print(f"  Ingested : {len(success)}/{len(files)}")
    if failed:
        print(f"  Failed   : {', '.join(failed)}")
        print("\n  Make sure the backend is running:  uvicorn app.main:app --reload --port 8000")
        sys.exit(1)
    else:
        print("  All contracts indexed. Ready to run eval/test_retrieval.py")


if __name__ == "__main__":
    main()
