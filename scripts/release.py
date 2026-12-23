"""Release helpers used by CI: compute the next version and build the tarball.

    python scripts/release.py next-version          # prints e.g. 1.0.3
    python scripts/release.py package 1.0.3 [--models-ui PATH] [--out dist]

Versioning: VERSION holds the base version. While no tag at or above it
exists, the base is released as is; after that every push to main bumps the
patch of the latest tag. Raise VERSION to start a new minor or major line.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = [
    "api", "generators", "service", "scripts", "docs", ".agents",
    "models.py", "requirements.txt", "requirements-cosmos-mlx.txt",
    "requirements-latentsync.txt", "README.md", "LICENSE.md", "install.sh",
]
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


def _ignored(directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in ("__pycache__", ".DS_Store") or name.endswith(".pyc")}


def package(version: str, out: Path, models_ui: Path | None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    name = f"story-engine-{version}"
    tarball = out / f"{name}-macos-arm64.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for item in PACKAGE:
            source = ROOT / item
            if source.is_dir():
                shutil.copytree(source, stage / item, ignore=_ignored, symlinks=True)
            else:
                shutil.copy2(source, stage / item)
        (stage / "VERSION").write_text(version + "\n")
        if models_ui:
            (stage / "bin").mkdir()
            shutil.copy2(models_ui, stage / "bin" / "models-ui")
        with tarfile.open(tarball, "w:gz") as archive:
            archive.add(stage, arcname=name)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    (out / f"{tarball.name}.sha256").write_text(f"{digest}  {tarball.name}\n")
    shutil.copy2(ROOT / "install.sh", out / "install.sh")
    return tarball


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("next-version")
    pack = sub.add_parser("package")
    pack.add_argument("version")
    pack.add_argument("--out", type=Path, default=ROOT / "dist")
    pack.add_argument("--models-ui", type=Path, help="Built models-ui binary to include")
    args = parser.parse_args()
    if args.command == "next-version":
        print(next_version((ROOT / "VERSION").read_text(), git_tags()))
    else:
        print(package(args.version, args.out, args.models_ui))


if __name__ == "__main__":
    main()
