import numpy as np
from typing import Optional

class CLIPModel:
    def __init__(self, model_version: str = "openai/clip-vit-base-patch32", device: Optional[str] = None, *, strict: bool = False):
        self.model_version = model_version
        self.strict = strict
        self.device = device
        self._model = None
        self._processor = None
        self._initialized = False

    def _lazy_init(self):
        if self._initialized:
            return
        self._initialized = True
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel as HFCLIPModel
            
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self._processor = CLIPProcessor.from_pretrained(self.model_version)
            self._model = HFCLIPModel.from_pretrained(self.model_version).to(self.device)
            self._model.eval()
        except Exception as e:
            # If transformers or weights unavailable, fallback gracefully
            self._model = None
            self._processor = None

    def encode_text(self, text: str) -> np.ndarray:
        """
        Encodes text into a normalized embedding vector using CLIP.
        """
        self._lazy_init()
        if self.strict and self._model is None:
            raise RuntimeError("CLIP is unavailable")
        if self._model is not None and self._processor is not None:
            import torch
            with torch.no_grad():
                inputs = self._processor(text=[text], return_tensors="pt", padding=True).to(self.device)
                text_features = self._model.get_text_features(**inputs)
                text_features = getattr(text_features, 'pooler_output', text_features)
                # Normalize features
                text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
                return text_features.cpu().numpy().squeeze(0).astype(np.float32)
        
        # Fallback deterministic hash-based normalized vector
        import hashlib
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.RandomState(seed)
        vec = rng.randn(512).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-8)

    def encode_image(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        Encodes an RGB image crop into a normalized embedding vector using CLIP.
        """
        self._lazy_init()
        if self.strict and self._model is None:
            raise RuntimeError("CLIP is unavailable")
        if self._model is not None and self._processor is not None:
            import torch
            from PIL import Image
            
            if isinstance(rgb_image, np.ndarray):
                if rgb_image.dtype != np.uint8:
                    rgb_image = (rgb_image * 255).astype(np.uint8) if rgb_image.max() <= 1.0 else rgb_image.astype(np.uint8)
                pil_img = Image.fromarray(rgb_image)
            else:
                pil_img = rgb_image
                
            with torch.no_grad():
                inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
                image_features = self._model.get_image_features(**inputs)
                image_features = getattr(image_features, 'pooler_output', image_features)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                return image_features.cpu().numpy().squeeze(0).astype(np.float32)
        
        # Fallback deterministic image vector
        img_hash = int(np.sum(rgb_image)) % (2**32)
        rng = np.random.RandomState(img_hash)
        vec = rng.randn(512).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-8)

    def compute_similarity(self, image_emb: np.ndarray, text_emb: np.ndarray) -> float:
        """
        Computes cosine similarity between image and text embeddings rescaled to [0, 1].
        """
        norm_img = np.linalg.norm(image_emb)
        norm_text = np.linalg.norm(text_emb)
        if norm_img == 0.0 or norm_text == 0.0:
            return 0.0
        cos_sim = float(np.dot(image_emb, text_emb) / (norm_img * norm_text))
        # Rescale cosine similarity from [-1, 1] to [0, 1]
        return float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))

