#!/usr/bin/env python3
"""Redact host details from evidence files, then fail if any remain.

Usage: sanitize.py DIR [--literal TEXT=REPLACEMENT ...]

Pass host-specific strings such as the hostname with --literal, so this file
never contains them. Counts go to DIR/REDACTIONS.txt.

Media files are never rewritten. Their compressed payload is not searched
either: a short literal matches random bytes in compressed audio often enough
to make that check useless (a 3-character literal is expected to match about
once per 4.7 MB, case-insensitively). Instead, for Ogg Opus the OpusTags packet
- the vendor string and the user comments, the only places a tool can write a
path, host or user name - is parsed and checked against every rule.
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


def opus_tags(path: pathlib.Path) -> list[str]:
    """Return the OpusTags vendor string and user comments of an Ogg Opus file."""
    data = path.read_bytes()
    packets, pos = [], 0
    while pos + 27 <= len(data) and len(packets) < 4:
        if data[pos : pos + 4] != b"OggS":
            break
        segments = data[pos + 26]
        table = data[pos + 27 : pos + 27 + segments]
        body = pos + 27 + segments
        packets.append(data[body : body + sum(table)])
        pos = body + sum(table)
    blob = b"".join(packets)
    start = blob.find(b"OpusTags")
    if start < 0:
        return []
    cursor = start + 8
    out: list[str] = []

    def take() -> str:
        nonlocal cursor
        size = int.from_bytes(blob[cursor : cursor + 4], "little")
        cursor += 4
        if size > len(blob) - cursor:
            raise ValueError("OpusTags field runs past the header packet")
        value = blob[cursor : cursor + size]
        cursor += size
        return value.decode("utf-8", "replace")

    try:
        out.append(take())
        count = int.from_bytes(blob[cursor : cursor + 4], "little")
        cursor += 4
        for _ in range(min(count, 1024)):
            out.append(take())
    except (ValueError, IndexError):
        pass
    return out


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
            if path.suffix == ".opus":
                tags = "\n".join(opus_tags(path))
                left += [f"{name}: {rule} in OpusTags" for rule, (rx, _) in rules.items() if rx.search(tags)]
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
