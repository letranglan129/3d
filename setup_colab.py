"""Install the project in a virtual environment using Colab's CUDA PyTorch."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture", action="store_true", help="Build the optional CUDA rasterizer")
    args = parser.parse_args()

    if sys.platform != "linux":
        parser.error("Run setup inside a Colab Linux GPU runtime.")
    if sys.version_info[:2] not in {(3, 12), (3, 13)}:
        parser.error("Select a Colab GPU runtime with Python 3.12 or 3.13.")

    subprocess.run(
        [sys.executable, "-c",
         "import torch, torchvision; "
         "assert torch.cuda.is_available(), 'Select a Colab GPU runtime'; "
         "torch.zeros(1, device='cuda').add_(1); "
         "torch.cuda.synchronize(); "
         "print(torch.cuda.get_device_name(), 'PyTorch', torch.__version__, flush=True)"],
        check=True,
    )

    prefix = [] if os.geteuid() == 0 else ["sudo"]
    subprocess.run([*prefix, "apt-get", "update", "-qq"], check=True)
    subprocess.run(
        [*prefix, "apt-get", "install", "-y", "-qq",
         "libgl1", "libegl1", "libopengl0", "libglu1-mesa", "libgomp1"],
        check=True,
    )

    environment = ROOT / ".venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(environment)
    python = environment / "bin" / "python"
    pip = [str(python), "-m", "pip"]
    subprocess.run([*pip, "install", "setuptools>=70", "wheel"], check=True)
    subprocess.run([*pip, "install", "-r", str(ROOT / "requirements.txt")], check=True)
    bootstrap = ROOT / "bootstrap_upstream.py"
    if bootstrap.is_file():
        subprocess.run([str(python), str(bootstrap)], check=True)
    subprocess.run(
        [str(python), "-c",
         "import gradio_app; import rembg; import pymeshlab; "
         "assert hasattr(pymeshlab.MeshSet(), 'meshing_decimation_quadric_edge_collapse'), "
         "'PyMeshLab mesh filters failed to load'"],
        cwd=ROOT,
        check=True,
    )

    if args.texture:
        # Build against the same PyTorch/CUDA ABI used for inference.
        subprocess.run(
            [str(python), "-c",
             "from pathlib import Path; import torch; "
             "from torch.utils.cpp_extension import CUDA_HOME; "
             "assert CUDA_HOME and (Path(CUDA_HOME) / 'bin/nvcc').is_file(), "
             "'Texture requires nvcc from a toolkit compatible with PyTorch CUDA ' + str(torch.version.cuda)"],
            check=True,
        )
        subprocess.run([*pip, "install", "-r", str(ROOT / "requirements-texture.txt")], check=True)
        texgen = ROOT / "hy3dgen" / "texgen"
        build_env = os.environ.copy()
        build_env.setdefault("MAX_JOBS", "2")
        subprocess.run(
            [*pip, "install", "--force-reinstall", "--no-cache-dir", "--no-deps",
             "--no-build-isolation", str(texgen / "custom_rasterizer")],
            env=build_env,
            check=True,
        )
        subprocess.run(
            [str(python), "setup.py", "build_ext", "--inplace"],
            cwd=texgen / "differentiable_renderer",
            check=True,
        )
        subprocess.run(
            [str(python), "-c",
             "import torch, custom_rasterizer; from hy3dgen.texgen import Hunyuan3DPaintPipeline"],
            cwd=ROOT,
            check=True,
        )

    print(f"Setup complete. Python: {python}", flush=True)


if __name__ == "__main__":
    main()
