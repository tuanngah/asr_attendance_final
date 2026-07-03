from pathlib import Path

import librosa
import numpy as np


class MFCCExtractor:
    """
    Extracts fixed-length MFCC statistical features from a WAV audio file.

    Feature structure:
    - Silence trimming
    - RMS normalization
    - MFCC
    - Delta MFCC
    - Delta-delta MFCC
    - Mean and standard deviation over time

    Output dimension:
    n_mfcc * 3 * 2
    Example: n_mfcc=20 -> 120-dimensional vector
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 20,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        trim_top_db: int = 30,
        target_rms: float = 0.05,
    ):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.trim_top_db = trim_top_db
        self.target_rms = target_rms

    @property
    def feature_dim(self) -> int:
        return self.n_mfcc * 3 * 2

    def preprocess_waveform(self, y: np.ndarray) -> np.ndarray:
        if y.size == 0:
            return y

        # Remove leading/trailing silence.
        y_trimmed, _ = librosa.effects.trim(y, top_db=self.trim_top_db)

        if y_trimmed.size == 0:
            y_trimmed = y

        # RMS normalization.
        rms = np.sqrt(np.mean(y_trimmed ** 2))

        if rms > 1e-8:
            y_trimmed = y_trimmed * (self.target_rms / rms)

        y_trimmed = np.clip(y_trimmed, -1.0, 1.0)

        return y_trimmed.astype(np.float32)

    def extract(self, audio_path: str | Path) -> np.ndarray:
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)

        if y.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")

        y = self.preprocess_waveform(y)

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )

        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        feature_sequence = np.concatenate([mfcc, delta, delta2], axis=0)

        mean = np.mean(feature_sequence, axis=1)
        std = np.std(feature_sequence, axis=1)

        feature_vector = np.concatenate([mean, std], axis=0)

        return feature_vector.astype(np.float32)