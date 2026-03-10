"""
Memory Gates — Dataset Download Script
=======================================
Downloads and caches all benchmark datasets used in the Memory Gates project.

Supported datasets
------------------
* ToolBench          — tool-interaction traces (HuggingFace)
* HotpotQA           — multi-hop QA (HuggingFace)
* 2WikiMultihopQA    — multi-hop QA (HuggingFace)
* ALFWorld           — text-based RL environment data
* LongBench          — long-context evaluation (HuggingFace)
* ZeroSCROLLS        — long-context evaluation (HuggingFace)

Usage
-----
    python scripts/download_datasets.py [--datasets all|toolbench|hotpotqa|...]
                                        [--output-dir data/raw]
                                        [--hf-token YOUR_HF_TOKEN]

All raw data is saved to ``data/raw/`` (excluded from version control via
.gitignore).  A ``manifest.json`` file is written to ``data/raw/`` listing
every downloaded dataset with its version hash for reproducibility.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Dataset registry ──────────────────────────────────────────────────────────
#  Each entry: (hf_repo_id, config_name_or_None, split_or_None)
DATASET_REGISTRY: dict[str, tuple[str, str | None, str | None]] = {
    "hotpotqa":         ("hotpot_qa",               "distractor",  None),
    "2wikimultihopqa":  ("wikimedia/wikipedia",      None,          None),
    "longbench":        ("THUDM/LongBench",          None,          None),
    "zeroscrolls":      ("tau/zero_scrolls",         None,          None),
    # ToolBench and ALFWorld require manual steps — handled separately below.
}


def _download_hf_dataset(
    name: str,
    repo_id: str,
    config: str | None,
    split: str | None,
    output_dir: Path,
    hf_token: str | None,
) -> dict:
    """Download a single HuggingFace dataset and return metadata."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        log.error("'datasets' package not found. Activate the conda environment first.")
        sys.exit(1)

    dest = output_dir / name
    dest.mkdir(parents=True, exist_ok=True)

    log.info("Downloading %s (repo=%s, config=%s, split=%s)…", name, repo_id, config, split)
    kwargs: dict = {"path": repo_id, "cache_dir": str(dest), "token": hf_token}
    if config:
        kwargs["name"] = config
    if split:
        kwargs["split"] = split

    ds = load_dataset(**kwargs)
    log.info("  → saved to %s", dest)

    # Capture version info
    meta: dict = {
        "dataset": name,
        "repo_id": repo_id,
        "config": config,
        "split": split,
        "local_path": str(dest),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    # Attempt to record the dataset's git revision for reproducibility
    try:
        from huggingface_hub import dataset_info  # type: ignore

        info = dataset_info(repo_id, token=hf_token)
        meta["sha"] = info.sha
    except Exception:
        meta["sha"] = "unknown"

    return meta


def _download_toolbench(output_dir: Path) -> dict:
    """ToolBench requires a form submission; print instructions instead."""
    log.warning(
        "ToolBench must be downloaded manually from:\n"
        "  https://github.com/OpenBMB/ToolBench\n"
        "Place the extracted files in: %s/toolbench/",
        output_dir,
    )
    return {
        "dataset": "toolbench",
        "status": "manual_download_required",
        "instructions": "https://github.com/OpenBMB/ToolBench",
    }


def _download_alfworld(output_dir: Path) -> dict:
    """ALFWorld data is installed via the alfworld pip package."""
    log.info("ALFWorld: attempting pip-based download…")
    try:
        import alfworld  # type: ignore  # noqa: F401
        import alfworld.data  # type: ignore

        dest = output_dir / "alfworld"
        dest.mkdir(parents=True, exist_ok=True)
        alfworld.data.download(str(dest))
        log.info("  → ALFWorld data saved to %s", dest)
        return {"dataset": "alfworld", "local_path": str(dest)}
    except ImportError:
        log.warning("'alfworld' package not installed — skipping. Install with: pip install alfworld")
        return {"dataset": "alfworld", "status": "skipped — alfworld not installed"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Memory Gates benchmark datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        choices=["all", "toolbench", "alfworld"] + list(DATASET_REGISTRY),
        help="Which datasets to download (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory for raw data (default: data/raw).",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="HuggingFace API token (or set HF_TOKEN env var).",
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    targets: list[str] = (
        list(DATASET_REGISTRY) + ["toolbench", "alfworld"]
        if "all" in args.datasets
        else args.datasets
    )

    manifest: list[dict] = []

    for name in targets:
        if name == "toolbench":
            manifest.append(_download_toolbench(output_dir))
        elif name == "alfworld":
            manifest.append(_download_alfworld(output_dir))
        elif name in DATASET_REGISTRY:
            repo_id, config, split = DATASET_REGISTRY[name]
            meta = _download_hf_dataset(
                name, repo_id, config, split, output_dir, args.hf_token
            )
            manifest.append(meta)
        else:
            log.warning("Unknown dataset '%s' — skipping.", name)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to %s", manifest_path)
    log.info("All requested datasets processed.")


if __name__ == "__main__":
    main()
