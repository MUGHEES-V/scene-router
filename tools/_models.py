"""The models of the comparison, each as a function from a set of prepared photos to class probabilities."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scene_router import prep, stats  # noqa: E402
from scene_router.nets import Teacher  # noqa: E402
from scene_router.onnx_model import softmax  # noqa: E402

CLIP_NAME = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_PROMPTS = ("a photo taken inside a building or a room",
                "a photo taken outside at ground level, of a street, a building or a landscape",
                "an aerial photo taken from a drone, looking down from above")


def onnx_probs(path: str, data, batch: int = 16) -> np.ndarray:
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = []
    for k in range(0, len(data), batch):
        out.append(sess.run(None, {name: data.inputs(np.arange(k, min(len(data), k + batch)))})[0])
    return softmax(np.concatenate(out))


@torch.no_grad()
def teacher_probs(head_path: str, data, dev: str = "cuda", batch: int = 64) -> np.ndarray:
    t = Teacher(Teacher.load_backbone()).to(dev).eval()
    saved = torch.load(head_path, map_location=dev)
    t.mean.copy_(saved["mean"])
    t.scale.copy_(saved["scale"])
    t.head.load_state_dict(saved["head"])
    out = []
    for k in range(0, len(data), batch):
        x = torch.from_numpy(data.inputs(np.arange(k, min(len(data), k + batch)))).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(t(x).float().cpu())
    return torch.softmax(torch.cat(out), 1).numpy()


@torch.no_grad()
def clip_probs(data, dev: str = "cuda", batch: int = 64) -> np.ndarray:
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(CLIP_NAME, revision=CLIP_REVISION).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME, revision=CLIP_REVISION)
    text = model.get_text_features(**tok(list(CLIP_PROMPTS), padding=True, return_tensors="pt").to(dev))
    text = text if isinstance(text, torch.Tensor) else text.pooler_output
    text = text / text.norm(dim=-1, keepdim=True)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    out = []
    import cv2
    for k in range(0, len(data), batch):
        idx = range(k, min(len(data), k + batch))
        x = np.stack([cv2.resize(np.asarray(data.images[i]), (224, 224), interpolation=cv2.INTER_CUBIC) for i in idx])
        x = (torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        img = model.get_image_features(pixel_values=x)
        img = img if isinstance(img, torch.Tensor) else img.pooler_output
        img = img / img.norm(dim=-1, keepdim=True)
        out.append((100.0 * img @ text.T).float().cpu())
    return torch.softmax(torch.cat(out), 1).numpy()


def picture_stats(data) -> np.ndarray:
    return np.stack([stats.features(np.asarray(data.images[i])) for i in range(len(data))])


def majority_probs(n: int, train_labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(train_labels, minlength=3)
    p = np.zeros((n, 3))
    p[:, int(counts.argmax())] = 1.0
    return p
