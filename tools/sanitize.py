#!/usr/bin/env python3
"""Redact host details from evidence files, then fail if any remain.

Usage: sanitize.py DIR [--literal TEXT=REPLACEMENT ...]

Pass host-specific strings such as the hostname with --literal, so this file
never contains them. Counts go to DIR/REDACTIONS.txt. Media files are not
rewritten, only searched.
"""

import argparse
import pathlib
import re
import sys

MEDIA = {".wav", ".opus", ".png", ".jpg", ".gz"}
PATTERNS = {
    "token": (
        r"\b(?:hf_\w{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|sk-[\w-]{20,}|ms-[0-9a-f]{8}-[0-9a-f-]{20,})",
        "<token>",
    ),
    "bearer": (r"(?i)\bbearer\s+(?!<)[\w.~+/=-]{12,}", "Bearer <token>"),
    "url credentials": (r"://[^/\s:@'\"<]+:[^/\s@'\"]+@", "://<credentials>@"),
    "mac": (r"(?i)(?<![0-9a-f:])(?:[0-9a-f]{2}:){5}[0-9a-f]{2}(?![0-9a-f:])", "<mac>"),
    "ipv6": (r"(?i)\b(?:fe80|fd[0-9a-f]{2}|2[0-9a-f]{3}):(?=[0-9a-f:]*:)[0-9a-f:]+(?:%\w+)?", "<ip6>"),
    "ipv4": (r"(?<![\d.])(?!127\.|0\.0\.0\.0)(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", "<ip>"),
    "email": (r"[\w.+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}", "<email>"),
    "home": (r"/(?:home|Users)/[^/\s'\":,;)\]}]+", "$HOME"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--literal", action="append", default=[])
    args = parser.parse_args()
    literals = [item.rpartition("=")[::2] for item in args.literal]
    if any(len(text) < 3 for text, _ in literals):
        parser.error("--literal needs TEXT=REPLACEMENT with at least 3 characters of TEXT")
    rules = {name: (re.compile(rx), new) for name, (rx, new) in PATTERNS.items()}
    for index, (text, new) in enumerate(literals, 1):
        rules[f"literal {index}"] = (re.compile(re.escape(text), re.IGNORECASE), new)

    report, left = [], []
    for path in sorted(p for p in args.root.rglob("*") if p.is_file() and p.name != "REDACTIONS.txt"):
        name = path.relative_to(args.root)
        if path.suffix in MEDIA:
            blob = path.read_bytes().lower()
            left += [f"{name}: literal {i}" for i, (text, _) in enumerate(literals, 1) if text.lower().encode() in blob]
            continue
        text, counts = path.read_text(encoding="utf-8", errors="replace"), []
        for rule, (rx, new) in rules.items():
            text, hits = rx.subn(lambda _match, new=new: new, text)
            if hits:
                counts.append(f"{rule} x{hits}")
        path.write_text(text, encoding="utf-8")
        if counts:
            report.append(f"{name}: {', '.join(counts)}")
        left += [f"{name}: {rule}" for rule, (rx, _) in rules.items() if rx.search(text)]
    (args.root / "REDACTIONS.txt").write_text("\n".join(report or ["none"]) + "\n", encoding="utf-8")
    print("\n".join(report or ["nothing redacted"]))
    if left:
        print("STILL PRESENT:\n" + "\n".join(left), file=sys.stderr)
        return 1
    print("clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
