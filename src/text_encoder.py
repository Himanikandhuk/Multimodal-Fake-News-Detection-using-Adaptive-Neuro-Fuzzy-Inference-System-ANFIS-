import torch
from transformers import AutoTokenizer, AutoModel

from .config import TEXT_MODEL_NAME, TEXT_FEATURE_DIM, DEVICE


class XLMRTextEncoder:
    """
    XLM-RoBERTa feature extractor.

    Used for:
        1. Original meme text
        2. OCR-generated text

    Both produce a 768-D feature vector.
    """

    def __init__(self):

        print("Loading XLM-RoBERTa...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            TEXT_MODEL_NAME
        )

        self.model = AutoModel.from_pretrained(
            TEXT_MODEL_NAME
        )

        self.model.to(DEVICE)
        self.model.eval()

        # XLM-R is a frozen pretrained feature extractor.
        # Only the downstream projection MLP and ANFIS are trained.
        for param in self.model.parameters():
            param.requires_grad = False


        print("XLM-RoBERTa loaded.")
        print("Feature dimension:", TEXT_FEATURE_DIM)
        print("Device:", DEVICE)

    def encode(self, text):

        if text is None:
            text = ""

        text = str(text)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(**inputs)

            hidden_states = outputs.last_hidden_state

            attention_mask = inputs["attention_mask"]

            mask = attention_mask.unsqueeze(-1).expand(
                hidden_states.size()
            ).float()

            summed = torch.sum(
                hidden_states * mask,
                dim=1
            )

            counts = torch.clamp(
                mask.sum(dim=1),
                min=1e-9
            )

            embedding = summed / counts

        return embedding.squeeze(0)

    def encode_batch(self, texts):

        if not texts:
            return torch.empty(
                (0, TEXT_FEATURE_DIM),
                device=DEVICE
            )

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(**inputs)

            hidden_states = outputs.last_hidden_state

            attention_mask = inputs["attention_mask"]

            mask = attention_mask.unsqueeze(-1).expand(
                hidden_states.size()
            ).float()

            summed = torch.sum(
                hidden_states * mask,
                dim=1
            )

            counts = torch.clamp(
                mask.sum(dim=1),
                min=1e-9
            )

            embeddings = summed / counts

        return embeddings
