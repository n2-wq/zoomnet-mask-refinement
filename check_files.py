"""Check extracted files against the packaged manifest. Unlisted outputs are ignored."""
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    seen = set()
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        item = (root / name).resolve()
        if item in seen or not item.is_relative_to(root) or not item.is_file():
            raise ValueError(f"Missing, repeated or invalid entry: {name}")
        seen.add(item)
        with item.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed file: {name}")
    if not seen:
        raise ValueError("Empty manifest")
    print(f"Verified {len(seen)} files.")


if __name__ == "__main__":
    main()
