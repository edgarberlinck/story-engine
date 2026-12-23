#!/bin/bash
# Story Engine installer for macOS on Apple Silicon.
#
#   curl -fsSL https://github.com/edgarberlinck/story-engine/releases/latest/download/install.sh | bash
#
# Environment:
#   STORY_ENGINE_HOME     install location (default ~/.story-engine)
#   STORY_ENGINE_VERSION  version to install (default: latest release)
#   STORY_ENGINE_TARBALL  install from a local release tarball instead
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
if [ ${#missing[@]} -gt 0 ]; then
  say "Installing ${missing[*]} with Homebrew"
  brew install "${missing[@]}"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [ -n "${STORY_ENGINE_TARBALL:-}" ]; then
  tarball="$STORY_ENGINE_TARBALL"
  [ -f "$tarball" ] || die "no such file: $tarball"
  version="$(basename "$tarball" | sed -E 's/^story-engine-(.+)-macos-arm64\.tar\.gz$/\1/')"
else
  version="${STORY_ENGINE_VERSION:-}"
  if [ -z "$version" ]; then
    version="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -nE 's/.*"tag_name": *"v?([^"]+)".*/\1/p' | head -n 1)"
    [ -n "$version" ] || die "could not find the latest release of $REPO"
  fi
  version="${version#v}"
  name="story-engine-$version-macos-arm64.tar.gz"
  url="https://github.com/$REPO/releases/download/v$version"
  say "Downloading Story Engine $version"
  curl -fL --progress-bar -o "$tmp/$name" "$url/$name"
  curl -fsSL -o "$tmp/$name.sha256" "$url/$name.sha256"
  (cd "$tmp" && shasum -a 256 -c "$name.sha256" >/dev/null) || die "checksum mismatch"
  tarball="$tmp/$name"
fi

say "Installing Story Engine $version into $HOME_DIR"
mkdir -p "$HOME_DIR/app"
tar -xzf "$tarball" -C "$tmp"
[ -f "$tmp/story-engine-$version/service/cli.py" ] || die "unexpected archive layout"
rm -rf "$HOME_DIR/app/$version"
mv "$tmp/story-engine-$version" "$HOME_DIR/app/$version"

[ -x "$HOME_DIR/.venv/bin/python" ] || python3.12 -m venv "$HOME_DIR/.venv"

say "Setting up Python environments (first install takes a few minutes)"
export STORY_ENGINE_HOME="$HOME_DIR"
"$HOME_DIR/.venv/bin/python" "$HOME_DIR/app/$version/service/cli.py" setup --activate

cat <<EOF

Story Engine $version is installed and starts automatically at login.

  story-engine status         service and job status
  story-engine models         download the models (required before generating)
  story-engine log --watch    follow what the service is doing
  story-engine update         install new releases

EOF
