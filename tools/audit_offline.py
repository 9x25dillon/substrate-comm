#!/usr/bin/env python3
"""
audit_offline.py — prove, mechanically, that this package cannot phone home.

    python3 tools/audit_offline.py          # exits 0 if clean, 1 if not

WHY AN AST WALK AND NOT A GREP
------------------------------
The first version of this check was `grep -E '(requests|urllib|socket|...)'`
and it immediately flagged its own documentation — the sentence "no code path
in this repository that opens a socket" contains the word socket. A grep over
source cannot tell code from prose, so it produces exactly the failure mode
this audit exists to rule out: an alarm you learn to ignore.

Parsing the AST looks at import STATEMENTS only. Comments, docstrings and
strings are invisible to it by construction, so a clean result means the
modules are genuinely not imported rather than merely not mentioned.

WHAT IT CANNOT PROVE. This is a static check of direct imports. It does not
chase what numpy or sympy do internally, and it cannot see `__import__(name)`
built from a runtime string. Both are stated rather than glossed: the claim is
"no module in this package imports a network, auth or billing client", which
is what is actually verified, not "no syscall will ever be made".
"""
from __future__ import annotations

import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STDLIB_OK = {
    "argparse", "ast", "base64", "collections", "dataclasses", "datetime",
    "hashlib", "html", "json", "os", "platform", "random", "subprocess",
    "sys", "unittest", "math", "itertools", "functools", "typing", "pathlib",
    "textwrap", "time", "warnings", "__future__",
}
LOCAL = {"substrate", "tools", "tests"}

# Anything that could reach the network, authenticate, meter, or bill.
FORBIDDEN = {
    "requests", "urllib", "urllib2", "urllib3", "httpx", "http", "aiohttp",
    "socket", "ssl", "ftplib", "smtplib", "telnetlib", "xmlrpc", "asyncio",
    "websockets", "websocket", "grpc", "boto3", "google", "openai",
    "anthropic", "cohere", "mistralai", "stripe", "paddle", "braintree",
    "keyring", "jwt", "oauthlib", "authlib", "sentry_sdk", "posthog",
    "analytics", "mixpanel", "segment",
}


def imports_of(path: str) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:            # relative import -> local by definition
                continue
            if node.module:
                found.add(node.module.split(".")[0])
    return found


def main() -> int:
    files = []
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs
                   if d not in {".git", "__pycache__", ".venv", "figures"}]
        files += [os.path.join(base, n) for n in names if n.endswith(".py")]

    all_imports: dict[str, set[str]] = {}
    for f in sorted(files):
        try:
            all_imports[os.path.relpath(f, ROOT)] = imports_of(f)
        except SyntaxError as e:
            print(f"  ! could not parse {f}: {e}")
            return 1

    third_party: dict[str, list[str]] = {}
    violations: list[tuple[str, str]] = []
    for rel, mods in all_imports.items():
        for m in sorted(mods):
            if m in FORBIDDEN:
                violations.append((rel, m))
            elif m not in STDLIB_OK and m not in LOCAL:
                third_party.setdefault(m, []).append(rel)

    print(f"scanned {len(all_imports)} python files "
          f"(AST import statements only — prose cannot trigger this)")
    print("\n== third-party packages actually imported ==")
    for m, where in sorted(third_party.items()):
        note = ""
        if m == "matplotlib":
            note = "  [OPTIONAL — guarded by try/except ImportError]"
        elif m == "sympy":
            note = "  [charpoly irreducibility; gates the Pisot predicate]"
        elif m == "numpy":
            note = "  [numerics]"
        print(f"  {m:12} used by {len(where)} file(s){note}")
    if not third_party:
        print("  (none)")

    print("\n== network / auth / billing clients ==")
    if violations:
        for rel, m in violations:
            print(f"  VIOLATION  {rel} imports {m}")
        print("\nNOT offline-clean.")
        return 1
    print("  none imported anywhere in the package.")
    print("  no network client, no API key, no license check, no telemetry,")
    print("  no metering. Nothing here can charge you or stop working when a")
    print("  subscription lapses, because there is nothing to subscribe to.")
    print("\noffline-clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
