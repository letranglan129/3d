"""Generate a GLB mesh with Hunyuan3D-2mini-Turbo."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--prompt")
    parser.add_argument("--output", type=Path, required=True, help="Output .glb file")
    parser.add_argument("--texture", action="store_true")
    parser.add_argument("--keep-background", action="store_true", help="Use the original image alpha")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.image is not None and not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.output.suffix.lower() != ".glb":
        parser.error("--output must have a .glb extension")
    if args.steps < 1 or args.resolution < 16:
        parser.error("--steps must be positive and --resolution must be at least 16")

    import torch
    from PIL import Image, ImageOps
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh

    if not torch.cuda.is_available():
        parser.error("Select a Colab GPU runtime and run setup_colab.py.")

    if args.image is not None:
        with Image.open(args.image) as uploaded:
            image = ImageOps.exif_transpose(uploaded).convert("RGBA")
    else:
        from hy3dgen.text2image import HunyuanDiTPipeline

        text_to_image = HunyuanDiTPipeline("Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled")
        image = text_to_image(args.prompt, seed=args.seed).convert("RGBA")
        del text_to_image
        torch.cuda.empty_cache()

    if not args.keep_background:
        from hy3dgen.rembg import BackgroundRemover

        image = BackgroundRemover()(image.convert("RGB"))

    shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini-turbo",
        use_safetensors=True, device="cuda",
    )
    shape.enable_flashvdm(mc_algo="mc")
    outputs = shape(
        image=image,
        num_inference_steps=args.steps,
        guidance_scale=5.0,
        generator=torch.Generator().manual_seed(args.seed),
        octree_resolution=args.resolution,
        num_chunks=8000,
        output_type="mesh",
    )
    mesh = export_to_trimesh(outputs)[0]
    if mesh is None or mesh.is_empty:
        raise RuntimeError("The model generated an empty mesh. Try another image or seed.")

    if args.texture:
        from hy3dgen.shapegen import FaceReducer
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        del shape, outputs
        torch.cuda.empty_cache()
        paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
        paint.enable_model_cpu_offload()
        mesh = paint(FaceReducer()(mesh), image)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output, file_type="glb", include_normals=args.texture)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
