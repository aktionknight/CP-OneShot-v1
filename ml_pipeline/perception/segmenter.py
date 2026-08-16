import numpy as np
from typing import List, Optional

class SAM2Segmenter:
    def __init__(self, model_type: str = "sam2_base"):
        self.model_type = model_type
        
    def segment(self, rgb_image: np.ndarray, bboxes: List[List[float]], depth_image: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """
        Segments objects in an image given bounding box prompts.
        Optionally uses depth image to refine segmentation boundaries.
        Returns a list of binary masks corresponding to the input bboxes.
        """
        height, width = rgb_image.shape[:2]
        masks = []
        
        for bbox in bboxes:
            # Create a dummy mask (zeros with a rectangle of ones in the bbox area)
            mask = np.zeros((height, width), dtype=np.uint8)
            x_min, y_min, x_max, y_max = [int(v) for v in bbox]
            
            # Ensure coordinates are within bounds
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(width, x_max), min(height, y_max)
            
            if x_min < x_max and y_min < y_max:
                mask[y_min:y_max, x_min:x_max] = 1
            masks.append(mask)
            
        return masks
