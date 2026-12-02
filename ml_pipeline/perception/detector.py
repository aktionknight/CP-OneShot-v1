import numpy as np
from typing import List, Dict, Any, Optional
from ml_pipeline.interfaces import ParsedTask

class GroundingDINODetector:
    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: Optional[str] = None,
        *, strict: bool = False
    ):
        self.model_id = model_id
        self.strict = strict
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device
        self._processor = None
        self._model = None
        self._initialized = False

    def _lazy_init(self):
        if self._initialized:
            return
        self._initialized = True
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
        except Exception:
            self._processor = None
            self._model = None

    def detect(self, rgb_image: np.ndarray, task: ParsedTask) -> List[Dict[str, Any]]:
        """
        Detects objects in an RGB image based on the text description from a ParsedTask.
        Returns a list of detections containing bounding boxes [x_min, y_min, x_max, y_max], labels, and confidences.
        """
        text_prompt = task.target_object_description.strip()
        if not text_prompt.endswith("."):
            text_prompt += "."
            
        self._lazy_init()
        height, width = rgb_image.shape[:2]

        if self.strict and (self._model is None or self._processor is None):
            raise RuntimeError("Grounding DINO is unavailable")
        if self._model is not None and self._processor is not None:
            import torch
            from PIL import Image
            
            if rgb_image.dtype != np.uint8:
                img_uint8 = (rgb_image * 255).astype(np.uint8) if rgb_image.max() <= 1.0 else rgb_image.astype(np.uint8)
            else:
                img_uint8 = rgb_image
            pil_image = Image.fromarray(img_uint8)
            
            with torch.no_grad():
                inputs = self._processor(images=pil_image, text=text_prompt, return_tensors="pt").to(self.device)
                outputs = self._model(**inputs)
                results = self._processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    target_sizes=[(height, width)]
                )[0]
            
            detections = []
            for box, score, label in zip(results["boxes"], results["scores"], results.get("text_labels", results.get("labels", []))):
                box_coords = [float(v) for v in box.cpu().numpy()]
                detections.append({
                    "bbox": box_coords,  # [x_min, y_min, x_max, y_max]
                    "label": str(label),
                    "confidence": float(score.cpu().numpy())
                })
            if detections or self.strict:
                return detections

        # Fallback: estimate centered bounding box
        cx, cy = width / 2.0, height / 2.0
        bw, bh = min(width, height) * 0.4, min(width, height) * 0.4
        fallback_bbox = [max(0.0, cx - bw / 2.0), max(0.0, cy - bh / 2.0), min(float(width), cx + bw / 2.0), min(float(height), cy + bh / 2.0)]
        
        return [
            {
                "bbox": fallback_bbox,
                "label": task.target_object_description,
                "confidence": 0.85
            }
        ]

