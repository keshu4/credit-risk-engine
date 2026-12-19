from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
title: {title}
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: {short}
---

Loan default prediction API. Open /docs to try it. Code: {source}
"""


def stage_build_context(dst: Path, title: str, short: str, source: str) -> None:
    shutil.copy(ROOT / "deploy" / "Dockerfile", dst / "Dockerfile")
    (dst / "deploy").mkdir()
    shutil.copy(
        ROOT / "deploy" / "requirements-serve.txt", dst / "deploy" / "requirements-serve.txt"
    )
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src", dst / "src", ignore=skip)
    shutil.copytree(ROOT / "models", dst / "models", ignore=skip)
    (dst / "README.md").write_text(CARD.format(title=title, short=short, source=source))


def app_url(space: str) -> str:
    owner, name = space.lower().split("/")

    def clean(s: str) -> str:
        return s.replace("_", "-").replace(".", "-")

    return f"https://{clean(owner)}-{clean(name)}.hf.space"


def main() -> None:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    parser = argparse.ArgumentParser(description="Push the serving image to a HF Docker Space.")
    parser.add_argument("--space", required=True, help="<hf-username>/<space-name>")
    parser.add_argument("--title", default="Credit Risk Engine")
    parser.add_argument("--short", default="Predicts loan default risk")
    parser.add_argument("--source", default="https://github.com/<you>/credit-risk-engine")
    parser.add_argument("--wait", action="store_true", help="poll until the Space is running")
    args = parser.parse_args()
    for needed in ("deploy/requirements-serve.txt", "models"):
        if not (ROOT / needed).exists():
            sys.exit(f"missing {needed}: run `make requirements` and `make bundle` first")

    api = HfApi()
    try:
        api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    except HfHubHTTPError as exc:
        sys.exit(
            f"Could not create the Space ({exc}).\nDocker Spaces need a Hugging Face PRO "
            "plan; the free alternative is Render (see render.yaml / README)."
        )
    with tempfile.TemporaryDirectory() as tmp:
        stage_build_context(Path(tmp), args.title, args.short[:60], args.source)
        api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=tmp,
            commit_message="Deploy serving image",
            delete_patterns=["src/**", "models/**"],
        )
    print(f"Space: https://huggingface.co/spaces/{args.space}\nApp:   {app_url(args.space)}")

    if args.wait:
        for _ in range(60):
            stage = api.get_space_runtime(args.space).stage
            print("stage:", stage, flush=True)
            if stage in ("RUNNING", "BUILD_ERROR", "RUNTIME_ERROR"):
                break
            time.sleep(20)


if __name__ == "__main__":
    main()
