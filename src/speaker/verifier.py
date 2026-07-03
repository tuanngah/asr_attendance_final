from pathlib import Path
import json

import numpy as np

from src.speaker.mfcc_extractor import MFCCExtractor


class SpeakerVerifier:
    """
    Verifies whether an input audio belongs to a claimed student.

    Decision:
    - score_claim = cosine(input_embedding, claimed_profile)
    - score_impostor = max cosine(input_embedding, other_profiles)
    - margin = score_claim - score_impostor

    Accept if:
    - score_claim >= score_threshold
    - margin >= margin_epsilon
    """

    def __init__(
        self,
        profile_dir: str | Path,
        score_threshold: float | None = None,
        margin_epsilon: float | None = None,
    ):
        self.profile_dir = Path(profile_dir)

        self.profiles_path = self.profile_dir / "mfcc_attendance_only_profiles.npz"
        self.scaler_path = self.profile_dir / "mfcc_attendance_only_scaler_params.npz"
        self.metadata_path = self.profile_dir / "mfcc_attendance_only_metadata.json"

        if not self.profiles_path.exists():
            raise FileNotFoundError(f"Missing profiles file: {self.profiles_path}")

        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Missing scaler file: {self.scaler_path}")

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {self.metadata_path}")

        self.metadata = self._load_metadata()
        self.profiles = self._load_profiles()
        self.scaler_mean, self.scaler_scale = self._load_scaler()

        self.extractor = MFCCExtractor(
            sample_rate=int(self.metadata["sample_rate"]),
            n_mfcc=int(self.metadata["n_mfcc"]),
        )

        self.score_threshold = (
            float(score_threshold)
            if score_threshold is not None
            else float(self.metadata["score_threshold"])
        )

        self.margin_epsilon = (
            float(margin_epsilon)
            if margin_epsilon is not None
            else float(self.metadata["margin_epsilon"])
        )

    def _load_metadata(self) -> dict:
        with self.metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _load_profiles(self) -> dict[str, np.ndarray]:
        data = np.load(self.profiles_path)

        profiles = {
            student_id: data[student_id].astype(np.float32)
            for student_id in data.files
        }

        return profiles

    def _load_scaler(self) -> tuple[np.ndarray, np.ndarray]:
        data = np.load(self.scaler_path)

        mean = data["mean"].astype(np.float32)
        scale = data["scale"].astype(np.float32)

        scale = np.where(scale == 0.0, 1.0, scale)

        return mean, scale

    def list_students(self) -> list[str]:
        return sorted(self.profiles.keys())

    def transform_feature(self, feature: np.ndarray) -> np.ndarray:
        return ((feature - self.scaler_mean) / self.scaler_scale).astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)

        if denom == 0:
            return 0.0

        return float(np.dot(a, b) / denom)

    def score(self, audio_path: str | Path, claimed_student_id: str) -> dict:
        if claimed_student_id not in self.profiles:
            raise ValueError(
                f"Unknown claimed_student_id: {claimed_student_id}. "
                f"Available: {self.list_students()}"
            )

        feature = self.extractor.extract(audio_path)
        feature_scaled = self.transform_feature(feature)

        claimed_profile = self.profiles[claimed_student_id]
        score_claim = self.cosine_similarity(feature_scaled, claimed_profile)

        impostor_scores = {
            student_id: self.cosine_similarity(feature_scaled, profile)
            for student_id, profile in self.profiles.items()
            if student_id != claimed_student_id
        }

        best_impostor_id = max(impostor_scores, key=impostor_scores.get)
        score_impostor = impostor_scores[best_impostor_id]

        margin = score_claim - score_impostor

        accept = (
            score_claim >= self.score_threshold
            and margin >= self.margin_epsilon
        )

        return {
            "claimed_student_id": claimed_student_id,
            "decision": "accept" if accept else "reject",
            "accepted": bool(accept),
            "score_claim": float(score_claim),
            "score_impostor": float(score_impostor),
            "margin": float(margin),
            "best_impostor_id": best_impostor_id,
            "score_threshold": float(self.score_threshold),
            "margin_epsilon": float(self.margin_epsilon),
        }

    def verify(self, audio_path: str | Path, claimed_student_id: str) -> bool:
        result = self.score(audio_path, claimed_student_id)
        return result["accepted"]