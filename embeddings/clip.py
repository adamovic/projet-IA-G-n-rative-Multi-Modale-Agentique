"""Encodeur CLIP (OpenCLIP ViT-B-32) : images et textes dans le même espace vectoriel."""

from functools import lru_cache
from typing import List, Tuple

import open_clip
import torch
from PIL import Image

from config import settings

# Étiquettes proposées à CLIP pour reconnaître le type d'une figure.
IMAGE_TYPES = {
    "schéma d'architecture": "a block diagram of a neural network architecture",
    "organigramme": "a flowchart with boxes and arrows",
    "graphique": "a line chart or bar chart with axes",
    "photographie d'une machine": "a photograph of an industrial machine",
    "photographie d'un panneau de commande": "a photograph of a control panel with buttons and lights",
    "schéma électrique": "an electrical wiring diagram",
    "logo": "a company logo",
}


@lru_cache(maxsize=1)
def _load():
    model, _, preprocess = open_clip.create_model_and_transforms(
        settings.CLIP_MODEL_NAME, pretrained=settings.CLIP_PRETRAINED, force_quick_gelu=True
    )
    return model.eval(), preprocess, open_clip.get_tokenizer(settings.CLIP_MODEL_NAME)


@torch.inference_mode()
def embed_image(path: str) -> List[float]:
    model, preprocess, _ = _load()
    with Image.open(path) as image:
        features = model.encode_image(preprocess(image.convert("RGB")).unsqueeze(0))
    return torch.nn.functional.normalize(features, dim=-1)[0].tolist()


@torch.inference_mode()
def embed_texts(texts: List[str]) -> List[List[float]]:
    model, _, tokenizer = _load()
    return torch.nn.functional.normalize(model.encode_text(tokenizer(texts)), dim=-1).tolist()


def classify_image(vector: List[float]) -> Tuple[str, float]:
    """Type le plus probable parmi IMAGE_TYPES, avec sa probabilité."""
    labels = torch.tensor(embed_texts(list(IMAGE_TYPES.values())))
    probabilities = (100 * labels @ torch.tensor(vector)).softmax(dim=0)
    best = int(probabilities.argmax())
    return list(IMAGE_TYPES)[best], float(probabilities[best])
