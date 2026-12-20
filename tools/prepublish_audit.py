#!/usr/bin/env python3
import json
import re
import subprocess
import sys
from pathlib import Path

SECRET_PATTERNS = [
    ("home_path", re.compile(bytes((47, 85, 115, 101, 114, 115, 47, 112, 97, 118, 101, 108)))),
    ("macos_var_folders", re.compile(rb"/var/folders/[A-Za-z0-9_/-]+")),
    ("github_pat", re.compile(rb"\bgh" + rb"p_[A-Za-z0-9]{20,}")),
    ("hf_token", re.compile(rb"\bh" + rb"f_[A-Za-z0-9]{20,}")),
    ("api_sk_key", re.compile(rb"\bs" + rb"k-[A-Za-z0-9_-]{20,}")),
    ("aws_key", re.compile(rb"\bAK" + rb"IA[0-9A-Z]{16}")),
    ("private_key", re.compile(rb"BEGIN [A-Z ]*PRIVATE " + rb"KEY")),
]
URL = re.compile(rb"https?://(?!(?:127\.0\.0\.1|localhost|\[::1\])(?::|/|$))", re.I)
CONNECT = re.compile(rb"\bconnect\s*\(")

def main():
    report = {"pass": True, "checked_files": 0, "failures": []}
    paths = subprocess.check_output(["git", "ls-files", "--others", "--cached", "--exclude-standard"], text=True).splitlines()
    for name in paths:
        path = Path(name)
        try:
            data = path.read_bytes()
        except (OSError, IsADirectoryError):
            continue
        report["checked_files"] += 1
        if len(data) > 5 * 1024 * 1024:
            report["failures"].append(f"{name}: exceeds 5 MiB")
        for label, pat in SECRET_PATTERNS:
            if pat.search(data):
                report["failures"].append(f"{name}: forbidden pattern {label}")
        if name.startswith("src/") and (URL.search(data) or CONNECT.search(data)):
            report["failures"].append(f"{name}: external URL or socket connect")
    for required in ("LICENSE", "NOTICE", ".gitignore"):
        if not Path(required).is_file():
            report["failures"].append(f"missing {required}")
    report["pass"] = not report["failures"]
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1

if __name__ == "__main__":
    sys.exit(main())
