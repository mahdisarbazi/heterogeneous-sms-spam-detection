"""Check exact local research inputs before installing ML dependencies."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    expected = json.loads((ROOT / "config/data_sha256.json").read_text(encoding="utf-8"))
    failed = False
    for name, digest in sorted(expected.items()):
        path = ROOT / "data" / name
        if not path.is_file():
            print(f"MISSING: data/{name}")
            failed = True
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            print(f"MISMATCH: data/{name}\n  expected: {digest}\n  actual:   {actual}")
            failed = True
        else:
            print(f"PASS: data/{name}")
    if failed:
        print("See data/README.md. Obtain the exact files; do not modify the reference checksums.")
        return 1
    print("Both files match the reference experiment. Continue with tests/check_protocol.py after installing dependencies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
