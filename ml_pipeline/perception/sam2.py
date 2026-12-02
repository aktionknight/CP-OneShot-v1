"""SAM 2 box segmentation for recorded and live observations."""

import numpy as np


class SAM2BoxSegmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-tiny"):
        self.model_id = model_id
        self.model = None

    def segment(self, rgb, boxes, depth=None):
        import torch
        from transformers import Sam2Model, Sam2Processor

        if not boxes:
            return []
        if self.model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = Sam2Processor.from_pretrained(self.model_id)
            model = Sam2Model.from_pretrained(self.model_id).to(device).eval()
            self.processor, self.model, self.device = processor, model, device
        inputs = self.processor(images=rgb, input_boxes=[boxes], return_tensors="pt")
        original_sizes = inputs["original_sizes"]
        with torch.inference_mode():
            outputs = self.model(**inputs.to(self.device), multimask_output=False)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), original_sizes)[0]
        return [np.asarray(mask[0], dtype=bool) for mask in masks]
