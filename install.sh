#!/bin/bash
# Story Engine installer for macOS on Apple Silicon.
#
#   curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
#
# Environment:
#   STORY_ENGINE_HOME     install location (default ~/.story-engine)
#   STORY_ENGINE_VERSION  version to install (default: latest release)
#   STORY_ENGINE_TARBALL  install from a local source tarball (`make package`)
#
# Installs from the tagged source: Python environments are created and the
# Rust model manager is compiled on this machine.
set -euo pipefail

REPO="edgarberlinck/story-engine"
HOME_DIR="${STORY_ENGINE_HOME:-$HOME/.story-engine}"

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf 'story-engine install: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] \
  || die "Story Engine requires macOS on Apple Silicon."
case "$HOME_DIR" in
  *" "*) die "STORY_ENGINE_HOME must not contain spaces: $HOME_DIR" ;;
esac

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
command -v brew >/dev/null || die "Homebrew is required: https://brew.sh"
missing=()
command -v ffmpeg >/dev/null || missing+=(ffmpeg)
command -v git >/dev/null || missing+=(git)
command -v python3.12 >/dev/null || missing+=(python@3.12)
command -v python3.10 >/dev/null || missing+=(python@3.10)
command -v cargo >/dev/null || [ -x "$HOME/.cargo/bin/cargo" ] || missing+=(rust)
if [ ${#missing[@]} -gt 0 ]; then
  say "Installing ${missing[*]} with Homebrew"
  brew install "${missing[@]}"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [ -n "${STORY_ENGINE_TARBALL:-}" ]; then
  tarball="$STORY_ENGINE_TARBALL"
  [ -f "$tarball" ] || die "no such file: $tarball"
  version="${STORY_ENGINE_VERSION:-0.0.0-local}"
else
  version="${STORY_ENGINE_VERSION:-}"
  if [ -z "$version" ]; then
    version="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -nE 's/.*"tag_name": *"v?([^"]+)".*/\1/p' | head -n 1)"
    [ -n "$version" ] || die "could not find the latest release of $REPO"
  fi
  version="${version#v}"
  say "Downloading Story Engine $version"
  tarball="$tmp/story-engine-$version.tar.gz"
  curl -fL --progress-bar -o "$tarball" "https://github.com/$REPO/archive/refs/tags/v$version.tar.gz" \
    || die "could not download version $version"
fi

say "Installing Story Engine $version into $HOME_DIR"
mkdir -p "$HOME_DIR/app"
mkdir -p "$tmp/src"
tar -xzf "$tarball" -C "$tmp/src"
src="$(find "$tmp/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
[ -f "$src/service/cli.py" ] || die "not a Story Engine source archive: $tarball"
echo "$version" > "$src/VERSION"
rm -rf "$HOME_DIR/app/$version"
mv "$src" "$HOME_DIR/app/$version"

[ -x "$HOME_DIR/.venv/bin/python" ] || python3.12 -m venv "$HOME_DIR/.venv"

say "Setting up Python environments and building the model manager (first install takes a few minutes)"
export STORY_ENGINE_HOME="$HOME_DIR"
"$HOME_DIR/.venv/bin/python" "$HOME_DIR/app/$version/service/cli.py" setup --activate

cat <<EOF

Story Engine $version is installed and starts automatically at login.

  story-engine status         service and job status
  story-engine models         download the models (required before generating)
  story-engine log --watch    follow what the service is doing
  story-engine update         install new releases

EOF
