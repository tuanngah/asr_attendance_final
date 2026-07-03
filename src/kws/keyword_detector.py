from pathlib import Path
import json

import joblib

from src.kws.logmel_extractor import LogMelExtractor


class KeywordDetector:
    """
    Utterance-level keyword detector.

    It predicts whether an input audio contains the attendance phrase,
    represented by the keyword "có mặt".

    Decision:
    - keyword_probability >= keyword_threshold -> keyword_present
    - otherwise -> keyword_absent
    """

    def __init__(
        self,
        model_dir: str | Path,
        keyword_threshold: float | None = None,
    ):
        self.model_dir = Path(model_dir)

        self.model_path = self.model_dir / "kws_logmel_logreg.joblib"
        self.metadata_path = self.model_dir / "kws_logmel_metadata.json"

        if not self.model_path.exists():
            raise FileNotFoundError(f"Missing KWS model file: {self.model_path}")

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Missing KWS metadata file: {self.metadata_path}")

        self.model = joblib.load(self.model_path)
        self.metadata = self._load_metadata()

        self.extractor = LogMelExtractor(
            sample_rate=int(self.metadata["sample_rate"]),
            n_mels=int(self.metadata["n_mels"]),
        )

        self.keyword_threshold = (
            float(keyword_threshold)
            if keyword_threshold is not None
            else float(self.metadata["keyword_threshold"])
        )

    def _load_metadata(self) -> dict:
        with self.metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def score(self, audio_path: str | Path) -> dict:
        feature = self.extractor.extract(audio_path)
        probability = float(self.model.predict_proba(feature.reshape(1, -1))[0, 1])

        detected = probability >= self.keyword_threshold

        return {
            "keyword": self.metadata["keyword"],
            "decision": "keyword_present" if detected else "keyword_absent",
            "detected": bool(detected),
            "keyword_probability": probability,
            "keyword_threshold": float(self.keyword_threshold),
        }

    def detect(self, audio_path: str | Path) -> bool:
        result = self.score(audio_path)
        return result["detected"]