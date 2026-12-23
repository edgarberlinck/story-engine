"""Compute the next release version (used by CI on every push to main).

    python scripts/release.py next-version          # prints e.g. 1.0.3

A release is just the tag ``v<version>``: install.sh and `story-engine update`
download the tagged source and build it locally.

Versioning: VERSION holds the base version. While no tag at or above it
exists, the base is released as is; after that every push to main bumps the
patch of the latest tag. Raise VERSION to start a new minor or major line.
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse(tag: str) -> tuple[int, int, int] | None:
    match = SEMVER.match(tag.strip())
    return tuple(int(part) for part in match.groups()) if match else None


def next_version(base: str, tags: list[str]) -> str:
    base_version = parse(base)
    if base_version is None:
        raise SystemExit(f"VERSION is not semver: {base!r}")
    released = [version for version in map(parse, tags) if version]
    latest = max(released, default=None)
    if latest is None or base_version > latest:
        return "%d.%d.%d" % base_version
    return "%d.%d.%d" % (latest[0], latest[1], latest[2] + 1)


def git_tags() -> list[str]:
    output = subprocess.run(
        ["git", "tag", "--list", "v*"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return output.split()



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("next-version")
    parser.parse_args()
    print(next_version((ROOT / "VERSION").read_text(), git_tags()))


if __name__ == "__main__":
    main()
