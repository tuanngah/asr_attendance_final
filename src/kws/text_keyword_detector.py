import re
import unicodedata


class TextKeywordDetector:
    """
    Text-based keyword detector for Vietnamese attendance phrase.

    It checks the ASR transcript instead of classifying audio directly.

    Target keyword:
    - "có mặt"

    Supported forms after normalization:
    - có mặt
    - co mat
    - em có mặt
    - tôi có mặt
    - xác nhận có mặt
    """

    def __init__(self):
        self.keyword_forms = [
            "co mat",
            "co mat.",
            "co mat!",
            "co mat?",
        ]

    @staticmethod
    def remove_vietnamese_accents(text: str) -> str:
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        text = text.replace("đ", "d").replace("Đ", "D")
        return text

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.lower().strip()
        text = TextKeywordDetector.remove_vietnamese_accents(text)

        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def detect(self, transcript: str) -> dict:
        normalized = self.normalize_text(transcript)

        detected = "co mat" in normalized

        return {
            "keyword": "có mặt",
            "detected": bool(detected),
            "decision": "keyword_present" if detected else "keyword_absent",
            "transcript": transcript,
            "normalized_transcript": normalized,
        }