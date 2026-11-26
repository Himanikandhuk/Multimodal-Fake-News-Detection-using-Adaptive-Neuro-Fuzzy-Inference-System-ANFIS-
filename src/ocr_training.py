
from .ocr import IndianMultilingualOCR


class OptimizedTrainingOCR(IndianMultilingualOCR):
    """
    Lower-cost OCR for training feature extraction.

    - Loads English recognition first.
    - Tries other scripts only when English recognition is weak.
    - Keeps the same extract_text() output structure as the original OCR.
    - Does not modify the original inference OCR.
    """

    def __init__(
        self,
        confidence_threshold=0.75,
        script_threshold=0.50,
    ):
        self.confidence_threshold = confidence_threshold
        self.script_threshold = script_threshold

        # Initialize detector and English recognizer only.
        super().__init__(mode="language", language="en")

    def _recognize_one(self, crop, language):
        """Run one recognizer and score its result."""
        import cv2

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        result = self.recognizers[language].predict(input=crop_rgb)

        text = ""
        confidence = 0.0

        for item in result:
            data = item.json
            if callable(data):
                data = data()

            if not isinstance(data, dict):
                continue

            res = data.get("res", data)

            if "rec_text" in res:
                text = str(res["rec_text"]).strip()

            if "rec_score" in res:
                confidence = float(res["rec_score"])

        if not text:
            return None

        script_score = self._script_score(text, language)
        combined_score = 0.60 * confidence + 0.40 * script_score

        return {
            "language": language,
            "text": text,
            "confidence": confidence,
            "script_score": script_score,
            "combined_score": combined_score,
        }

    def _recognize_crop(self, crop):
        # Always try English first.
        try:
            english = self._recognize_one(crop, "en")
        except Exception as exc:
            print(f"English OCR warning: {exc}")
            english = None

        # Accept a reasonably confident Latin-script result.
        if (
            english is not None
            and english["confidence"] >= self.confidence_threshold
            and english["script_score"] >= self.script_threshold
        ):
            return {
                "best": english,
                "candidates": [english],
            }

        # Only load/use multilingual recognizers when needed.
        candidates = []
        if english is not None:
            candidates.append(english)

        for language in ("devanagari", "ta", "te"):
            try:
                if language not in self.recognizers:
                    self._load_recognizer(language)

                candidate = self._recognize_one(crop, language)

                if candidate is not None:
                    candidates.append(candidate)

            except Exception as exc:
                print(f"{language} OCR warning: {exc}")

        if not candidates:
            return None

        best = max(candidates, key=lambda item: item["combined_score"])

        return {
            "best": best,
            "candidates": candidates,
        }
