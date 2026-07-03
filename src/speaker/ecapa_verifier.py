from pathlib import Path
import json

import numpy as np
import torch
import torchaudio


try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier

try:
    from speechbrain.utils.fetching import LocalStrategy
except ImportError:
    LocalStrategy = None


class ECAPASpeakerVerifier:
    """
    Speaker verification using pretrained ECAPA-TDNN speaker embeddings.

    Model:
    - speechbrain/spkrec-ecapa-voxceleb

    On Windows, SpeechBrain symlink fetching can fail with WinError 1314.
    Therefore this class uses LocalStrategy.COPY when available.
    """

    def __init__(
        self,
        profile_dir: str | Path,
        score_threshold: float = 0.35,
        margin_epsilon: float = 0.05,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
    ):
        self.profile_dir = Path(profile_dir)
        self.profile_dir.mkdir(parents=True, exist_ok=True)

        self.profiles_path = self.profile_dir / "ecapa_profiles.npz"
        self.metadata_path = self.profile_dir / "ecapa_metadata.json"

        if not self.profiles_path.exists():
            raise FileNotFoundError(f"Missing ECAPA profiles: {self.profiles_path}")

        self.score_threshold = score_threshold
        self.margin_epsilon = margin_epsilon
        self.model_source = model_source

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading ECAPA speaker model: {self.model_source}")
        print(f"ECAPA device: {self.device}")

        from_hparams_kwargs = {
            "source": self.model_source,
            "savedir": str(self.profile_dir / "pretrained_ecapa"),
            "run_opts": {"device": self.device},
        }

        if LocalStrategy is not None:
            from_hparams_kwargs["local_strategy"] = LocalStrategy.COPY

        self.classifier = EncoderClassifier.from_hparams(**from_hparams_kwargs)

        self.profiles = self._load_profiles(self.profiles_path)

        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

    @staticmethod
    def _load_profiles(path: Path) -> dict[str, np.ndarray]:
        data = np.load(path)

        profiles = {
            key: data[key].astype(np.float32)
            for key in data.files
        }

        return profiles

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)

        denom = np.linalg.norm(a) * np.linalg.norm(b)

        if denom <= 1e-8:
            return 0.0

        return float(np.dot(a, b) / denom)

    def list_students(self) -> list[str]:
        return sorted(self.profiles.keys())

    def extract_embedding(self, audio_path: str | Path) -> np.ndarray:
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        signal, sample_rate = torchaudio.load(str(audio_path))

        # Convert to mono.
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)

        # Resample to 16 kHz if needed.
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=16000,
            )
            signal = resampler(signal)

        signal = signal.to(self.device)

        with torch.no_grad():
            embedding = self.classifier.encode_batch(signal)

        embedding = embedding.squeeze().detach().cpu().numpy().astype(np.float32)

        norm = np.linalg.norm(embedding)

        if norm > 1e-8:
            embedding = embedding / norm

        return embedding.astype(np.float32)

    def score(self, audio_path: str | Path, claimed_student_id: str) -> dict:
        if claimed_student_id not in self.profiles:
            return {
                "decision": "reject",
                "accepted": False,
                "reason": "claimed_student_id is not registered",
                "claimed_student_id": claimed_student_id,
                "score_claim": None,
                "score_impostor": None,
                "margin": None,
                "best_impostor_id": None,
                "score_threshold": self.score_threshold,
                "margin_epsilon": self.margin_epsilon,
            }

        embedding = self.extract_embedding(audio_path)

        score_claim = self._cosine_similarity(
            embedding,
            self.profiles[claimed_student_id],
        )

        impostor_scores = []

        for student_id, profile in self.profiles.items():
            if student_id == claimed_student_id:
                continue

            score = self._cosine_similarity(embedding, profile)
            impostor_scores.append((student_id, score))

        if impostor_scores:
            best_impostor_id, score_impostor = max(
                impostor_scores,
                key=lambda x: x[1],
            )
        else:
            best_impostor_id = None
            score_impostor = -1.0

        margin = score_claim - score_impostor

        accepted = (
            score_claim >= self.score_threshold
            and margin >= self.margin_epsilon
        )

        return {
            "decision": "accept" if accepted else "reject",
            "accepted": bool(accepted),
            "reason": "accepted" if accepted else "speaker verification failed",
            "claimed_student_id": claimed_student_id,
            "score_claim": float(score_claim),
            "score_impostor": float(score_impostor),
            "margin": float(margin),
            "best_impostor_id": best_impostor_id,
            "score_threshold": float(self.score_threshold),
            "margin_epsilon": float(self.margin_epsilon),
        }