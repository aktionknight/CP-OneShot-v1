import numpy as np
from typing import Tuple

class CLIPModel:
    def __init__(self, model_version: str = "ViT-B/32"):
        self.model_version = model_version
        
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encodes text into an embedding vector.
        """
        # Return a dummy 512-dimensional vector
        return np.random.rand(512).astype(np.float32)
        
    def encode_image(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        Encodes an RGB image into an embedding vector.
        """
        # Return a dummy 512-dimensional vector
        return np.random.rand(512).astype(np.float32)

    def compute_similarity(self, image_emb: np.ndarray, text_emb: np.ndarray) -> float:
        """
        Computes cosine similarity between image and text embeddings.
        """
        # Dummy similarity
        norm_img = np.linalg.norm(image_emb)
        norm_text = np.linalg.norm(text_emb)
        return float(np.dot(image_emb, text_emb) / (norm_img * norm_text + 1e-8))
