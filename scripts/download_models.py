"""
Memory Gates — Model Download Script
======================================
Downloads pretrained model weights for the student and teacher models used
in Memory Gates training and evaluation.

Student model  : meta-llama/Meta-Llama-3-8B  (4-bit quantised via bitsandbytes)
Teacher model  : meta-llama/Meta-Llama-3-70B  OR  OpenAI GPT-4o (API-only)

Usage
-----
    python scripts/download_models.py [--models student|teacher|all]
                                      [--output-dir models/pretrained]
                                      [--hf-token YOUR_HF_TOKEN]

Model weights are saved to ``models/pretrained/`` (excluded from version
control via .gitignore).  A ``manifest.json`` is written alongside the
weights recording the exact model revision hash for reproducibility.

Notes
-----
* GPT-4o is **API-only** — no local download is performed.  The script
  validates that the OPENAI_API_KEY environment variable is set.
* A valid HuggingFace token with access to the Llama-3 gated repository is
  required.  Obtain one at https://huggingface.co/settings/tokens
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

# ── Model registry ────────────────────────────────────────────────────────────
MODEL_REGISTRY: dict[str, dict] = {
    "student": {
        "repo_id": "meta-llama/Meta-Llama-3-8B",
        "description": "Student LLM — Llama-3-8B (runs locally with 4-bit quant on RTX 4080)",
        "local": True,
    },
    "teacher_local": {
        "repo_id": "meta-llama/Meta-Llama-3-70B",
        "description": "Teacher LLM — Llama-3-70B (local, requires high-VRAM setup)",
        "local": True,
    },
    "teacher_api": {
        "repo_id": "gpt-4o",
        "description": "Teacher LLM — GPT-4o via OpenAI API (no local download)",
        "local": False,
    },
}


def _download_hf_model(key: str, repo_id: str, output_dir: Path, hf_token: str | None) -> dict:
    """Download a HuggingFace model snapshot."""
    try:
        from huggingface_hub import snapshot_download, model_info  # type: ignore
    except ImportError:
        log.error("'huggingface_hub' not found. Activate the conda environment first.")
        sys.exit(1)

    dest = output_dir / key
    dest.mkdir(parents=True, exist_ok=True)

    log.info("Downloading %s (repo=%s)…", key, repo_id)
    log.info("  → destination: %s", dest)

    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        token=hf_token,
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )

    # Record the exact commit sha for reproducibility
    try:
        info = model_info(repo_id, token=hf_token)
        sha = info.sha
    except Exception:
        sha = "unknown"

    log.info("  → %s downloaded (sha=%s)", key, sha)
    return {
        "model_key": key,
        "repo_id": repo_id,
        "local_path": local_path,
        "sha": sha,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }


def _validate_api_model(key: str, repo_id: str) -> dict:
    """Validate that the API key for an API-only model is configured."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        log.warning(
            "OPENAI_API_KEY is not set. GPT-4o (%s) will not be accessible at runtime. "
            "Set the environment variable before running experiments.",
            repo_id,
        )
        status = "api_key_missing"
    else:
        log.info("OPENAI_API_KEY detected — %s will be accessible via API.", repo_id)
        status = "api_ready"

    return {
        "model_key": key,
        "repo_id": repo_id,
        "type": "api_only",
        "status": status,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Memory Gates model weights.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["student"],
        choices=["all", "student", "teacher_local", "teacher_api"],
        help="Which models to download (default: student).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/pretrained"),
        help="Root directory for pretrained weights (default: models/pretrained).",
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
        list(MODEL_REGISTRY) if "all" in args.models else args.models
    )

    if not args.hf_token and any(
        MODEL_REGISTRY[t]["local"] for t in targets if t in MODEL_REGISTRY
    ):
        log.warning(
            "No HuggingFace token provided.  Llama-3 is a gated model — "
            "pass --hf-token or set the HF_TOKEN environment variable."
        )

    manifest: list[dict] = []
    for key in targets:
        if key not in MODEL_REGISTRY:
            log.warning("Unknown model key '%s' — skipping.", key)
            continue
        entry = MODEL_REGISTRY[key]
        if entry["local"]:
            meta = _download_hf_model(key, entry["repo_id"], output_dir, args.hf_token)
        else:
            meta = _validate_api_model(key, entry["repo_id"])
        manifest.append(meta)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to %s", manifest_path)
    log.info("Done.")


if __name__ == "__main__":
    main()
