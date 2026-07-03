from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write


class AudioRecorder:
    """
    Microphone recorder for local attendance demo.

    Output format:
    - WAV
    - mono
    - 16 kHz
    - 16-bit PCM
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        device=None,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device

    @staticmethod
    def list_devices():
        return sd.query_devices()

    def record_to_file(
        self,
        output_path: str | Path,
        duration_seconds: float = 4.0,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Recording {duration_seconds:.1f} seconds...")
        print("Please speak now.")

        audio = sd.rec(
            int(duration_seconds * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            device=self.device,
        )

        sd.wait()

        # Convert float32 [-1, 1] to int16 PCM.
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767.0).astype(np.int16)

        write(
            filename=str(output_path),
            rate=self.sample_rate,
            data=audio_int16,
        )

        print(f"Saved recording: {output_path}")

        return output_path