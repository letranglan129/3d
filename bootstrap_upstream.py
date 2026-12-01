"""Fetch the pinned Tencent source and apply the Colab compatibility patch."""
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent
UPSTREAM = "tencent/Hunyuan3D-2mini-Turbo"
REVISION = "b03e38974342a741ab606156d22d565e953671d3"
STAMP = ROOT / ".upstream-ready"


def main():
    required_paths = ("gradio_app.py", "hy3dgen/__init__.py", "assets/example_images/example_000.png")
    source_present = all((ROOT / name).is_file() for name in required_paths)
    if source_present and not STAMP.is_file():
        # The workspace and the ZIP can already contain the adapted source.
        return

    patch = ROOT / "upstream-colab.patch"
    stamp = f"{REVISION}\n{hashlib.sha256(patch.read_bytes()).hexdigest()}\n"
    if STAMP.is_file() and STAMP.read_text(encoding="utf-8") == stamp and source_present:
        return

    with TemporaryDirectory(prefix="hunyuan-upstream-") as directory:
        source = Path(directory)
        snapshot_download(
            UPSTREAM,
            repo_type="space",
            revision=REVISION,
            local_dir=source,
            allow_patterns=["gradio_app.py", "hy3dgen/*", "assets/*", "LICENSE", "NOTICE"],
            ignore_patterns=["*/__pycache__/*", "*/.DS_Store", "*.bat"],
        )
        subprocess.run(["git", "apply", str(patch)], cwd=source, check=True)

        STAMP.write_text("installing\n", encoding="utf-8")
        for folder in ("hy3dgen", "assets"):
            shutil.copytree(source / folder, ROOT / folder, dirs_exist_ok=True)
        for filename in ("gradio_app.py", "LICENSE", "NOTICE"):
            shutil.copy2(source / filename, ROOT / filename)
        STAMP.write_text(stamp, encoding="utf-8")


if __name__ == "__main__":
    main()
