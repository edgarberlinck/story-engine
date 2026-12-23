#!/usr/bin/env python3
"""Download the registered models into <data dir>/models/<type>/<name>.

Usage: python scripts/install.py [model_name ...]   (default: all models)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generators.common import DATA_DIR  # noqa: E402
from models import MODEL_METADATA, MODEL_PATHS, MODEL_REGISTRIES  # noqa: E402


def download(name: str, model_type: str) -> bool:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    metadata = MODEL_METADATA[name]
    repo_id = metadata["repo_id"]
    destination = DATA_DIR / MODEL_PATHS[model_type] / name
    print(f"Downloading {name} ({repo_id}) -> {destination}")
    try:
        snapshot_download(
            repo_id,
            local_dir=destination,
            revision=metadata.get("revision"),
            allow_patterns=metadata.get("include"),
            ignore_patterns=["*.jpg", "*.jpeg", "*.png", "*.gif", "*.md"],
        )
    except GatedRepoError:
        print(f"✗ {name} is gated: accept the license at https://huggingface.co/{repo_id}")
        print("  and log in with `hf auth login`.")
        return False
    except RepositoryNotFoundError:
        print(f"✗ Repository not found: {repo_id}")
        return False
    except Exception as exc:  # noqa: BLE001 - report and continue with the rest
        print(f"✗ Failed to download {name}: {exc}")
        return False
    print(f"✓ {name}")
    return True


def main(argv: list[str]) -> int:
    models = {
        name: model_type
        for model_type, registry in MODEL_REGISTRIES.items()
        for name in registry
    }
    requested = argv or list(models)
    unknown = [name for name in requested if name not in models]
    if unknown:
        print(f"Unknown models: {', '.join(unknown)}. Available: {', '.join(models)}")
        return 2
    failed = [name for name in requested if not download(name, models[name])]
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
