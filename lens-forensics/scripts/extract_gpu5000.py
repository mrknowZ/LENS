"""Frozen image embeddings on CUDA, checkpointed in manifest order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoModel, CLIPVisionModelWithProjection

from scripts.train_and_ablate import _load_records_from_manifest


def prepare(record):
    with Image.open(record.image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resized = ImageOps.contain(rgb, (224, 224), method=Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (224, 224), (123, 117, 104))
        canvas.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
        return np.asarray(canvas)


@torch.inference_mode()
def extract(name, records):
    clip = name == "clip"
    if clip:
        local = Path("data/weights/clip")
        if (local / "model.safetensors").exists():
            model = CLIPVisionModelWithProjection.from_pretrained(local, local_files_only=True)
        else:
            model = CLIPVisionModelWithProjection.from_pretrained(
                "openai/clip-vit-large-patch14", revision="32bd64288804d66eefd0ccbe215aa642df71cc41"
            )
        mean, std = (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)
    else:
        model = AutoModel.from_pretrained("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
        mean, std = (.485, .456, .406), (.229, .224, .225)
    model = model.eval().half().cuda()
    mean = torch.tensor(mean, device="cuda")
    std = torch.tensor(std, device="cuda")
    folder = Path("data/features/gpu5000")
    folder.mkdir(exist_ok=True, parents=True)
    ids = np.array([r.sample_id for r in records])
    if len(ids) != 5000 or len(set(ids)) != len(ids):
        raise ValueError("Expected 5,000 unique image IDs")
    chunks = []
    with ThreadPoolExecutor(5) as pool:
        for start in range(0, len(records), 250):
            path = folder / f"{name}_{start}.npz"
            group = records[start:start + 250]
            if path.exists():
                with np.load(path) as cached:
                    np.testing.assert_array_equal(cached["sample_ids"], ids[start:start + 250])
                    chunks.append(cached["embeddings"])
                continue
            images = pool.map(prepare, group)
            batches = []
            for offset in range(0, len(group), 24):
                batch = np.stack([next(images) for _ in group[offset:offset + 24]])
                x = torch.from_numpy(batch).cuda().float() / 255
                output = model(pixel_values=((x - mean) / std).permute(0, 3, 1, 2).half())
                vectors = output.image_embeds if clip else output.last_hidden_state[:, 0]
                batches.append(vectors.float().cpu().numpy())
            chunk = np.concatenate(batches)
            if not np.isfinite(chunk).all() or np.any(np.linalg.norm(chunk, axis=1) == 0):
                raise ValueError(f"Invalid embeddings in {path}")
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, sample_ids=ids[start:start + 250], embeddings=chunk)
            temporary.replace(path)
            chunks.append(chunk)
            print(name, start + len(chunk), "peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    vectors = np.concatenate(chunks)
    assert vectors.shape == (5000, 768) and np.isfinite(vectors).all()
    np.savez(folder / f"{name}.npz", sample_ids=ids, embeddings=vectors, gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["dino", "clip"])
    parser.add_argument("--path-prefix", default="")
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), flush=True)
    extract(args.name, _load_records_from_manifest(Path("data/expanded/manifest.json"), args.path_prefix))
