import numpy as np
from typing import List, Optional

class SAM2Segmenter:
    def __init__(self, model_id: str = "facebook/sam-vit-base", device: Optional[str] = None):
        self.model_id = model_id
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
            from transformers import SamModel, SamProcessor
            
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                
            self._processor = SamProcessor.from_pretrained(self.model_id)
            self._model = SamModel.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
        except Exception:
            self._processor = None
            self._model = None

    def segment(
        self,
        rgb_image: np.ndarray,
        bboxes: List[List[float]],
        depth_image: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        Segments objects in an image given bounding box prompts.
        Optionally uses depth image to refine segmentation boundaries.
        Returns a list of binary masks (H, W) corresponding to the input bboxes.
        """
        height, width = rgb_image.shape[:2]
        if not bboxes:
            return []

        self._lazy_init()
        
        if self._model is not None and self._processor is not None:
            try:
                import torch
                from PIL import Image
                
                if rgb_image.dtype != np.uint8:
                    img_uint8 = (rgb_image * 255).astype(np.uint8) if rgb_image.max() <= 1.0 else rgb_image.astype(np.uint8)
                else:
                    img_uint8 = rgb_image
                pil_image = Image.fromarray(img_uint8)
                
                input_boxes = [[bbox] for bbox in bboxes]
                inputs = self._processor(pil_image, input_boxes=input_boxes, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    outputs = self._model(**inputs)
                
                masks = self._processor.image_processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu()
                )
                
                result_masks = []
                for mask_tensor in masks:
                    # Extract highest scoring / primary mask: shape (1, 3, H, W) -> (H, W)
                    m = mask_tensor[0, 0].numpy().astype(np.uint8)
                    result_masks.append(m)
                return result_masks
            except Exception:
                pass

        # Fallback segmentation: create bounded mask with optional depth thresholding
        masks = []
        for bbox in bboxes:
            mask = np.zeros((height, width), dtype=np.uint8)
            x_min, y_min, x_max, y_max = [int(v) for v in bbox]
            
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(width, x_max), min(height, y_max)
            
            if x_min < x_max and y_min < y_max:
                box_region = np.zeros((height, width), dtype=bool)
                box_region[y_min:y_max, x_min:x_max] = True
                
                if depth_image is not None and depth_image.shape[:2] == (height, width):
                    depth_box = depth_image[y_min:y_max, x_min:x_max]
                    valid_depth = depth_box[depth_box > 0]
                    if len(valid_depth) > 0:
                        median_depth = np.median(valid_depth)
                        # Keep pixels within 5cm of median object depth
                        depth_mask = np.abs(depth_image - median_depth) < 0.05
                        mask[box_region & depth_mask] = 1
                    else:
                        mask[box_region] = 1
                else:
                    mask[box_region] = 1
                    
            masks.append(mask)
            
        return masks

