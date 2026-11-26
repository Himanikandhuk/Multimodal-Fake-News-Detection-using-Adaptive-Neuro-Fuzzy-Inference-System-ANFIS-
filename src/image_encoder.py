
import torch
from PIL import Image
import open_clip

from .config import (
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    IMAGE_FEATURE_DIM,
    DEVICE,
)


class CLIPImageEncoder:

    def __init__(self):

        print("Loading CLIP...")

        self.model, _, self.preprocess = (
            open_clip.create_model_and_transforms(
                CLIP_MODEL_NAME,
                pretrained=CLIP_PRETRAINED,
            )
        )

        self.model.to(DEVICE)
        self.model.eval()

        # CLIP is a frozen pretrained feature extractor.
        # Only the downstream projection MLP and ANFIS are trained.
        for param in self.model.parameters():
            param.requires_grad = False


        print("CLIP loaded.")
        print("Feature dimension:", IMAGE_FEATURE_DIM)

    @torch.no_grad()
    def encode(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image_tensor = self.preprocess(image)

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)

        features = self.model.encode_image(
            image_tensor
        )

        features = features.squeeze(0)

        return features
