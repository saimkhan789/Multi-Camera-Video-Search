"""Marqo FashionSigLIP image and text embeddings (L2-normalised, so inner product = cosine)."""
import threading

import numpy as np
import open_clip
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 768

_model = None
_preprocess = None
_tokenizer = None
_lock = threading.Lock()


def load():
    global _model, _preprocess, _tokenizer
    _model, _, _preprocess = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP", device=DEVICE)
    _model.eval()
    _tokenizer = open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionSigLIP")


def is_ready():
    return _model is not None


def _normalise(feats):
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")


def _square(crop):
    """Pad a (tall) person crop with grey to a square; the model would otherwise centre-crop away head and feet."""
    h, w = crop.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), 114, dtype=crop.dtype)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    return canvas


def embed_images(bgr_crops):
    """List of BGR numpy crops -> (n, 512) float32 array."""
    images = [_preprocess(Image.fromarray(_square(c)[:, :, ::-1])) for c in bgr_crops]
    batch = torch.stack(images).to(DEVICE)
    with _lock, torch.inference_mode():
        return _normalise(_model.encode_image(batch))


def embed_text(query):
    tokens = _tokenizer([query]).to(DEVICE)
    with _lock, torch.inference_mode():
        return _normalise(_model.encode_text(tokens))
