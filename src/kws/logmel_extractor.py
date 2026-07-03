from pathlib import Path

import librosa
import numpy as np


class LogMelExtractor:
    """
    Extracts fixed-length Log-Mel statistical features for utterance-level KWS.

    Feature:
    - Log-Mel spectrogram
    - Mean and standard deviation over time

    Output dimension:
    n_mels * 2
    Example: n_mels=40 -> 80-dimensional vector
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 40,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

    @property
    def feature_dim(self) -> int:
        return self.n_mels * 2

    def extract(self, audio_path: str | Path) -> np.ndarray:
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)

        if y.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            power=2.0,
        )

        logmel = librosa.power_to_db(mel, ref=np.max)

        mean = np.mean(logmel, axis=1)
        std = np.std(logmel, axis=1)

        feature = np.concatenate([mean, std], axis=0)

        return feature.astype(np.float32)