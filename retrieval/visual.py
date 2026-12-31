"""
ContextMesh — Optional Vision-First Retriever (SigLIP).

Scores user queries directly against frame/diagram images without relying on OCR.
Lazy-loaded so text/hybrid retrieval and offline evals do NOT download or allocate
vision weights unless `use_visual=True` is explicitly enabled.

Tradeoff ladder:
  - Parse-and-caption (OCR): cheapest, fails on dense charts/layout.
  - Vision-first (SigLIP): joint image-text embedding, fits on an RTX 3050 (6 GB).
  - Late interaction (ColPali/ColQwen, MaxSim): best on dense tables/pages, 7B cost.
"""

from typing import List, Tuple
from PIL import Image

DEFAULT_VISUAL_MODEL = "google/siglip-base-patch16-224"


class VisualRetriever:
    """Lazy-loading SigLIP query-vs-image scorer."""

    def __init__(self, model_name: str = DEFAULT_VISUAL_MODEL, device: str = "auto"):
        self.model_name = model_name
        self._requested_device = device
        self._model = None
        self._proc = None
        self._device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._proc is not None:
            return
        import torch
        from transformers import SiglipModel, SiglipProcessor

        if self._requested_device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self._requested_device

        self._proc = SiglipProcessor.from_pretrained(self.model_name)
        self._model = SiglipModel.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def rank(self, query: str, images: List[Tuple[str, str]]) -> List[Tuple[str, float]]:
        """
        Rank image candidates against `query`.

        Args:
            query: Natural-language query string.
            images: List of `(evidence_id, image_path)`.

        Returns:
            List of `(evidence_id, score)` sorted best-first, where `score` is
            the sigmoid probability `sigmoid(logits_per_image)` in [0, 1].
        """
        if not images:
            return []
        self._ensure_loaded()

        import torch

        pil_images = []
        valid_ids = []
        for ev_id, img_path in images:
            try:
                with Image.open(img_path) as im:
                    pil_images.append(im.convert("RGB"))
                valid_ids.append(ev_id)
            except Exception:
                continue

        if not pil_images:
            return []

        inputs = self._proc(
            text=[query],
            images=pil_images,
            return_tensors="pt",
            padding="max_length",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.sigmoid(outputs.logits_per_image.squeeze(-1))

        scores = [float(s) for s in probs.detach().cpu().tolist()]
        ranked = sorted(zip(valid_ids, scores), key=lambda pair: pair[1], reverse=True)
        return ranked
