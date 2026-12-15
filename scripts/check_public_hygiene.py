#!/usr/bin/env python3
"""Public-hygiene, Vision-always-on, JSON, and Markdown link checker for flare-recipes.

Designed to be safe for publication in a public repository (zero private hostnames
or internal environment names embedded). Operators can pass `--extra-blocklist FILE`
(one regex per line) for local pre-release checks against private identifiers.

Usage:
    python3 scripts/check_public_hygiene.py
    python3 scripts/check_public_hygiene.py --extra-blocklist /path/to/private-patterns.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
BINARY_EXTENSIONS = {".cubin", ".safetensors", ".flare", ".bin", ".pt", ".pth", ".gguf", ".so", ".a"}

# Generic public-hygiene rules (no internal hostnames or private identifiers embedded).
HYGIENE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-lan-domain", re.compile(r"\b[a-z0-9_-]+\.(?:lan|internal|home\.arpa)\b", re.IGNORECASE)),
    ("rfc1918-192-168", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918-10-net", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918-172-net", re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    ("cgnat-100-64", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("local-home-or-srv-path", re.compile(r"(?:^|[\s`'\"(=])(?:/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|/srv/[a-zA-Z0-9._-]+)")),
    ("indexed-gpu-or-node-host", re.compile(r"\b(?:gpu\d{1,2}|spark\d{1,2})\b", re.IGNORECASE)),
    ("secret-token-prefix", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("private-key-header", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
]

# Active config/script files must never disable vision.
VISION_DISABLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("language-model-only-flag", re.compile(r"--language-model-only\b")),
    ("vision-off-setting", re.compile(r"\bVISION\s*=\s*off\b", re.IGNORECASE)),
]

# Markdown inline links: [label](target) while ignoring image data URIs and external URLs.
MD_LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)]+)\)")
CODE_FENCE_RE = re.compile(r"^\s*```")


def iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def load_extra_patterns(path: Path | None) -> list[tuple[str, re.Pattern[str]]]:
    if path is None:
        return []
    out: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append((f"extra:{idx}", re.compile(line, re.IGNORECASE)))
    return out


def check_markdown_links(md_path: Path, root: Path) -> list[str]:
    errors: list[str] = []
    in_fence = False
    for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), 1):
        if CODE_FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        # Strip inline code spans so literal examples don't trigger false positives.
        cleaned = re.sub(r"`[^`]*`", "", line)
        for match in MD_LINK_RE.finditer(cleaned):
            raw_target = match.group(1).strip()
            if not raw_target:
                continue
            # Strip optional title: (path "title")
            target = raw_target.split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_part = target.split("#", 1)[0]
            if not rel_part:
                continue
            resolved = (md_path.parent / rel_part).resolve()
            try:
                resolved.relative_to(root.resolve())
            except ValueError:
                errors.append(f"{md_path.relative_to(root)}:{lineno}: link escapes repository root -> {target}")
                continue
            if not resolved.exists():
                errors.append(f"{md_path.relative_to(root)}:{lineno}: broken relative link -> {target}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to scan")
    parser.add_argument("--extra-blocklist", type=Path, default=None, help="Optional newline-delimited regex blocklist")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    patterns = list(HYGIENE_PATTERNS) + load_extra_patterns(args.extra_blocklist)
    self_path = Path(__file__).resolve()

    violations: list[str] = []
    checked_files = 0
    md_files = 0
    json_files = 0

    for path in iter_repo_files(root):
        rel = path.relative_to(root)
        checked_files += 1

        if path.suffix.lower() in BINARY_EXTENSIONS:
            violations.append(f"{rel}: forbidden binary/weight artifact extension ({path.suffix})")
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append(f"{rel}: non-UTF-8 file detected (review before publishing)")
            continue

        if path.suffix == ".json":
            json_files += 1
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                violations.append(f"{rel}: invalid JSON: {exc}")

        if path.suffix == ".md":
            md_files += 1
            violations.extend(check_markdown_links(path, root))

        # Skip scanning regex definitions inside this checker script itself.
        if path.resolve() == self_path:
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, rx in patterns:
                if rx.search(line):
                    snippet = line.strip()
                    if len(snippet) > 120:
                        snippet = snippet[:117] + "..."
                    violations.append(f"{rel}:{lineno}: [{rule_name}] {snippet}")

        # Active deploy configs, Dockerfiles, scripts, and JSON must never disable vision.
        is_deploy_artifact = (
            path.name == "Dockerfile"
            or path.name.endswith(".toml.example")
            or path.suffix in {".sh", ".toml", ".json"}
            or (path.suffix == ".py" and not path.name.startswith("test_"))
        )
        if is_deploy_artifact:
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                for rule_name, rx in VISION_DISABLE_PATTERNS:
                    if rx.search(line):
                        violations.append(f"{rel}:{lineno}: [{rule_name}] vision must remain enabled: {line.strip()}")

    if violations:
        print(f"FAIL: {len(violations)} public-hygiene violation(s) across {checked_files} files:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(
        f"PASS: 0 violations across {checked_files} files "
        f"({md_files} markdown files link-checked, {json_files} JSON files validated)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
