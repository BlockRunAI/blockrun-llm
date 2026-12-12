"""Regenerate ``blockrun_llm/router_core/model_capabilities.py`` from upstream.

Upstream ``@blockrun/router-core`` generates ``src/model-capabilities.ts`` from
the public catalog plus a live function-calling probe. This script translates
that file to the Python port: same entries, same order, same override comments
(wrapped at 92 columns), with the catalog date in the module docstring updated.
The rest of the module header is kept from the current Python file.

Usage, from the repository root, against a router-core checkout at a commit:

    python scripts/port_router_core_capabilities.py \\
        --router-core ../router-core --ref ccd2d00

or against a copy of the TypeScript file:

    python scripts/port_router_core_capabilities.py --ts-file model-capabilities.ts

``--check`` writes nothing and exits 1 if the committed file differs from what
the source would generate. Rerunning it on the commit named in
``blockrun_llm/router_core/__init__.py`` must reproduce the committed file byte
for byte.

A re-sync also needs ``src/model-profiles.generated.json`` copied to
``blockrun_llm/router_core/model_profiles.generated.json``, the upstream commit
markers updated, and upstream test changes mirrored by hand.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET = REPO_ROOT / "blockrun_llm" / "router_core" / "model_capabilities.py"
TS_PATH = "src/model-capabilities.ts"
COMMENT_WIDTH = 92

_ENTRY = re.compile(
    r'^    "([^"]+)": \{(?: // (.*))?\n'
    r"      contextWindow: ([\d_]+),\n"
    r"      maxOutputTokens: ([\d_]+),\n"
    r"      supportsTools: (true|false),\n"
    r"      supportsVision: (true|false),\n"
    r"    \},$",
    re.MULTILINE,
)
_KEY = re.compile(r'^    "([^"]+)": \{', re.MULTILINE)
_DATE = re.compile(r"(api/v1/models\) on )(\d{4}-\d{2}-\d{2})")


def port(ts: str, current_py: str) -> str:
    """Return the Python module for ``ts``, keeping ``current_py``'s header."""
    date_match = _DATE.search(ts)
    if date_match is None:
        raise ValueError("no catalog date found in the TypeScript header")
    head, sep, _ = current_py.partition("DEFAULT_MODEL_CAPABILITIES: Mapping")
    if not sep:
        raise ValueError("DEFAULT_MODEL_CAPABILITIES not found in the current Python file")
    head = _DATE.sub(lambda m: m.group(1) + date_match.group(2), head)

    body = ts[ts.index("Object.freeze({") :]
    entries = _ENTRY.findall(body)
    if [e[0] for e in entries] != _KEY.findall(body):
        raise ValueError("an entry in the TypeScript file does not have the expected shape")

    out = [
        head,
        "DEFAULT_MODEL_CAPABILITIES: Mapping[str, ModelCapabilities] = MappingProxyType(\n",
        "    {\n",
    ]
    for key, comment, context, max_output, tools, vision in entries:
        if comment:
            lines = textwrap.wrap(comment, width=COMMENT_WIDTH)
            out.append("\n".join("        # " + line for line in lines) + "\n")
        out.append(
            f'        "{key}": {{\n'
            f'            "context_window": {context},\n'
            f'            "max_output_tokens": {max_output},\n'
            f'            "supports_tools": {tools.capitalize()},\n'
            f'            "supports_vision": {vision.capitalize()},\n'
            "        },\n"
        )
    out.append("    }\n)\n")
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--router-core", type=Path, help="path to a router-core git checkout")
    source.add_argument("--ts-file", type=Path, help="path to a model-capabilities.ts file")
    parser.add_argument("--ref", default="HEAD", help="router-core commit (default: HEAD)")
    parser.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = parser.parse_args(argv)

    if args.ts_file is not None:
        ts = args.ts_file.read_text(encoding="utf-8")
    else:
        ts = subprocess.run(
            ["git", "-C", str(args.router_core), "show", f"{args.ref}:{TS_PATH}"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout

    current = TARGET.read_text(encoding="utf-8")
    generated = port(ts, current)
    count = generated.count('"context_window"')

    if args.check:
        if generated != current:
            print(f"{TARGET.relative_to(REPO_ROOT)} is out of date ({count} entries)")
            return 1
        print(f"{TARGET.relative_to(REPO_ROOT)} is up to date ({count} entries)")
        return 0

    TARGET.write_text(generated, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(REPO_ROOT)} ({count} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
