
import cv2
import numpy as np

from paddleocr import TextDetection, TextRecognition


class IndianMultilingualOCR:
    """
    Multilingual OCR for Indian social-media images.

    Pipeline:
        Image
          -> text detection (once)
          -> individual text regions
          -> candidate multilingual recognizers
          -> best recognition per region
          -> combined OCR text

    Modes:
        auto     : tries all supported recognizers and selects the best
        language : uses only the requested recognizer

    Current PP-OCRv5 recognition coverage used here:
        en          -> Latin/English
        devanagari  -> Devanagari script group
        ta          -> Tamil
        te          -> Telugu
    """

    def __init__(self, mode="auto", language=None):

        self.mode = mode
        self.language = language

        self.language_models = {
            "en": "en_PP-OCRv5_mobile_rec",
            "devanagari": "devanagari_PP-OCRv5_mobile_rec",
            "ta": "ta_PP-OCRv5_mobile_rec",
            "te": "te_PP-OCRv5_mobile_rec",
        }

        self.recognizers = {}

        print("Loading multilingual OCR...")

        # Detect text regions once. Recognition is done separately.
        self.detector = TextDetection(
            model_name="PP-OCRv5_server_det",
            engine="transformers"
        )

        print("Text detector loaded.")

        if mode == "language":

            if language not in self.language_models:
                raise ValueError(
                    f"Unsupported OCR language: {language}. "
                    f"Available: {list(self.language_models.keys())}"
                )

            self._load_recognizer(language)

        elif mode == "auto":

            for language_name in self.language_models:
                self._load_recognizer(language_name)

        else:
            raise ValueError(
                "mode must be either 'auto' or 'language'"
            )

    def _load_recognizer(self, language):

        print(f"Loading OCR recognizer: {language}")

        self.recognizers[language] = TextRecognition(
            model_name=self.language_models[language],
            engine="transformers"
        )

        print(f"Loaded OCR recognizer: {language}")

    def _extract_boxes(self, detection_result):

        boxes = []

        for result in detection_result:

            data = result.json

            if callable(data):
                data = data()

            if not isinstance(data, dict):
                continue

            res = data.get("res", data)

            if "rec_boxes" in res:
                boxes = res["rec_boxes"]

            elif "dt_polys" in res:
                boxes = res["dt_polys"]

        return boxes

    def _crop_region(self, image, box):

        box = np.array(box).astype(np.int32)

        # Handle both polygon-style boxes and [x1,y1,x2,y2].
        if box.ndim == 1 and len(box) >= 4:
            x_min = int(box[0])
            y_min = int(box[1])
            x_max = int(box[2])
            y_max = int(box[3])

        else:
            x_min = int(np.min(box[:, 0]))
            y_min = int(np.min(box[:, 1]))
            x_max = int(np.max(box[:, 0]))
            y_max = int(np.max(box[:, 1]))

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(image.shape[1], x_max)
        y_max = min(image.shape[0], y_max)

        if x_max <= x_min or y_max <= y_min:
            return None

        crop = image[y_min:y_max, x_min:x_max]

        if crop.size == 0:
            return None

        return crop

    def _script_score(self, text, language):

        if not text:
            return 0.0

        total = len(text)
        score = 0

        for char in text:

            code = ord(char)

            if language == "en":

                if (
                    0x0041 <= code <= 0x005A
                    or 0x0061 <= code <= 0x007A
                    or 0x0030 <= code <= 0x0039
                ):
                    score += 1

            elif language == "devanagari":

                if 0x0900 <= code <= 0x097F:
                    score += 1

            elif language == "ta":

                if 0x0B80 <= code <= 0x0BFF:
                    score += 1

            elif language == "te":

                if 0x0C00 <= code <= 0x0C7F:
                    score += 1

        return score / total

    def _recognize_crop(self, crop):

        candidates = []

        if self.mode == "language":
            languages = [self.language]
        else:
            languages = list(self.recognizers.keys())

        # IMPORTANT:
        # PaddleOCR 3.7 Transformers backend expects numpy.ndarray
        # or a string, not a PIL Image.
        crop_rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        )

        for language in languages:

            try:

                result = self.recognizers[language].predict(
                    input=crop_rgb
                )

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
                        text = str(res["rec_text"])

                    if "rec_score" in res:
                        confidence = float(res["rec_score"])

                if text.strip():

                    script_score = self._script_score(
                        text,
                        language
                    )

                    combined_score = (
                        0.60 * confidence
                        + 0.40 * script_score
                    )

                    candidates.append({
                        "language": language,
                        "text": text.strip(),
                        "confidence": confidence,
                        "script_score": script_score,
                        "combined_score": combined_score
                    })

            except Exception as e:

                print(
                    f"Warning: {language} recognition failed: {e}"
                )

        if not candidates:
            return None

        best = max(
            candidates,
            key=lambda x: x["combined_score"]
        )

        return {
            "best": best,
            "candidates": candidates
        }

    def extract_text(self, image_path):

        print("\nRunning multilingual OCR...")

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        # Detection happens only once.
        detection_results = self.detector.predict(
            input=image
        )

        boxes = self._extract_boxes(
            detection_results
        )

        print(
            "Detected text regions:",
            len(boxes)
        )

        selected_regions = []

        for index, box in enumerate(boxes):

            crop = self._crop_region(
                image,
                box
            )

            if crop is None:
                continue

            recognition = self._recognize_crop(
                crop
            )

            if recognition is None:
                continue

            best = recognition["best"]

            selected_regions.append({
                "index": index,
                "box": box,
                "text": best["text"],
                "language": best["language"],
                "confidence": best["confidence"],
                "script_score": best["script_score"],
                "combined_score": best["combined_score"],
                "candidates": recognition["candidates"]
            })

        # Reading order: top-to-bottom, then left-to-right.
        selected_regions.sort(
            key=lambda x: (
                np.min(np.array(x["box"])[:, 1])
                if np.array(x["box"]).ndim > 1
                else np.array(x["box"])[1],
                np.min(np.array(x["box"])[:, 0])
                if np.array(x["box"]).ndim > 1
                else np.array(x["box"])[0]
            )
        )

        combined_text = " ".join(
            region["text"]
            for region in selected_regions
            if region["text"]
        )

        confidences = [
            region["confidence"]
            for region in selected_regions
        ]

        return {
            "text": combined_text,
            "confidences": confidences,
            "boxes": [
                region["box"]
                for region in selected_regions
            ],
            "regions": selected_regions
        }
