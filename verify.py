"""Validate the original release files with Python's standard library."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
entries = (root/"SHA256SUMS").read_text("utf8").splitlines()
for row in entries:
    digest, name = row.split("  ", 1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Checksum mismatch in {name}")
print(f"PASS | {len(entries)} release files match SHA256SUMS")
