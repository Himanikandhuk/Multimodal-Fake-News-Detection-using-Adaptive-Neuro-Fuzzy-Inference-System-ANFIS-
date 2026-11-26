
import torch

from .text_encoder import XLMRTextEncoder
from .image_encoder import CLIPImageEncoder
from .ocr import IndianMultilingualOCR


class MultimodalFeatureExtractor:
    """
    Text: XLM-R -> 768-D
    Image: CLIP -> 512-D
    OCR text: XLM-R -> 768-D
    Fusion: 2048-D
    """

    def __init__(self, ocr=None):
        print("\nInitializing multimodal feature extractor...")

        self.text_encoder = XLMRTextEncoder()
        self.image_encoder = CLIPImageEncoder()

        # Training can inject OptimizedTrainingOCR.
        # Inference defaults to the original OCR implementation.
        self.ocr = ocr if ocr is not None else IndianMultilingualOCR(
            mode="auto"
        )

        print("Feature extractor initialized.")

    def extract(self, text, image_path):
        print("\nExtracting multimodal features...")

        text_features = self.text_encoder.encode(text)
        image_features = self.image_encoder.encode(image_path)

        ocr_result = self.ocr.extract_text(image_path)
        ocr_text = ocr_result["text"]

        ocr_features = self.text_encoder.encode(ocr_text)

        fused_features = torch.cat(
            [
                text_features.reshape(-1),
                image_features.reshape(-1),
                ocr_features.reshape(-1),
            ],
            dim=0,
        )

        if fused_features.numel() != 2048:
            raise ValueError(
                f"Expected 2048 fused features, got "
                f"{fused_features.numel()}"
            )

        return {
            "text": text,
            "ocr_text": ocr_text,
            "text_features": text_features,
            "image_features": image_features,
            "ocr_features": ocr_features,
            "fused_features": fused_features,
            "ocr_result": ocr_result,
        }
