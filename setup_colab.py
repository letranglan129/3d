"""Install the project in a virtual environment using Colab's CUDA PyTorch."""
import argparse
from ctypes import CDLL
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent


def run_step(name, command, **options):
    print(f"\n== {name} ==", flush=True)
    try:
        subprocess.run(command, check=True, **options)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Setup failed during {name.lower()}: {exc}") from None


def install_system_libraries():
    libraries = {
        "libGL.so.1": "libgl1",
        "libEGL.so.1": "libegl1",
        "libOpenGL.so.0": "libopengl0",
        "libGLU.so.1": "libglu1-mesa",
        "libgomp.so.1": "libgomp1",
    }
    missing = []
    for library, package in libraries.items():
        try:
            CDLL(library)
        except OSError:
            missing.append(package)
    if not missing:
        return

    prefix = [] if os.geteuid() == 0 else ["sudo"]
    run_step("Updating Ubuntu package lists",
             [*prefix, "apt-get", "-o", "Acquire::Retries=2", "update", "-qq"])
    run_step("Installing native mesh libraries",
             [*prefix, "apt-get", "install", "-y", "-qq", *missing])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture", action="store_true", help="Build the optional CUDA rasterizer")
    args = parser.parse_args()

    if sys.platform != "linux":
        parser.error("Run setup inside a Colab Linux GPU runtime.")
    if sys.version_info[:2] not in {(3, 12), (3, 13)}:
        parser.error("Select a Colab GPU runtime with Python 3.12 or 3.13.")

    run_step(
        "Checking Colab CUDA and PyTorch",
        [sys.executable, "-c",
         "import torch, torchvision; "
         "assert torch.cuda.is_available(), 'Select a Colab GPU runtime'; "
         "torch.zeros(1, device='cuda').add_(1); "
         "torch.cuda.synchronize(); "
         "print(torch.cuda.get_device_name(), 'PyTorch', torch.__version__, flush=True)"],
    )
    install_system_libraries()

    environment = ROOT / ".venv"
    print("\n== Creating the Python environment ==", flush=True)
    # Colab can provide pip without the distro's python*-venv/ensurepip package.
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(environment)
    python = environment / "bin" / "python"
    pip = [sys.executable, "-m", "pip", "--python", str(python)]
    run_step("Installing Python dependencies",
             [*pip, "install", "setuptools>=70", "wheel", "-r", str(ROOT / "requirements.txt")])
    bootstrap = ROOT / "bootstrap_upstream.py"
    if bootstrap.is_file():
        run_step("Preparing Tencent source and assets", [str(python), str(bootstrap)])
    run_step(
        "Verifying Python imports and mesh filters",
        [str(python), "-c",
         "import gradio_app; import rembg; import pymeshlab; "
         "assert hasattr(pymeshlab.MeshSet(), 'meshing_decimation_quadric_edge_collapse'), "
         "'PyMeshLab mesh filters failed to load'"],
        cwd=ROOT,
    )

    if args.texture:
        # Build against the same PyTorch/CUDA ABI used for inference.
        run_step(
            "Checking the CUDA compiler",
            [str(python), "-c",
             "from pathlib import Path; import torch; "
             "from torch.utils.cpp_extension import CUDA_HOME; "
             "assert CUDA_HOME and (Path(CUDA_HOME) / 'bin/nvcc').is_file(), "
             "'Texture requires nvcc from a toolkit compatible with PyTorch CUDA ' + str(torch.version.cuda)"],
        )
        run_step("Installing texture dependencies",
                 [*pip, "install", "-r", str(ROOT / "requirements-texture.txt")])
        texgen = ROOT / "hy3dgen" / "texgen"
        build_env = os.environ.copy()
        build_env.setdefault("MAX_JOBS", "2")
        run_step(
            "Building the CUDA rasterizer",
            [*pip, "install", "--force-reinstall", "--no-cache-dir", "--no-deps",
             "--no-build-isolation", str(texgen / "custom_rasterizer")],
            env=build_env,
        )
        run_step(
            "Building the mesh painter",
            [str(python), "setup.py", "build_ext", "--inplace"],
            cwd=texgen / "differentiable_renderer",
        )
        run_step(
            "Verifying the texture pipeline",
            [str(python), "-c",
             "import torch, custom_rasterizer; from hy3dgen.texgen import Hunyuan3DPaintPipeline"],
            cwd=ROOT,
        )

    print(f"Setup complete. Python: {python}", flush=True)


if __name__ == "__main__":
    main()
