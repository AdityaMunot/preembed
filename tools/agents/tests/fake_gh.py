"""Stand-in for the `gh` CLI: logs argv and returns canned output."""

from __future__ import annotations

import json
import os
import sys

with open(os.environ["FAKE_GH_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\n")

if sys.argv[1:3] == ["issue", "list"]:
    print(os.environ.get("FAKE_ISSUES", "[]"))
elif sys.argv[1:3] == ["pr", "create"]:
    print("https://github.invalid/owner/repo/pull/1")
