from pathlib import Path

import torch
from transformers import pipeline


class PhoWhisperASR:
    """
    Vietnamese ASR wrapper using PhoWhisper.

    Supported model names:
    - vinai/PhoWhisper-tiny
    - vinai/PhoWhisper-base
    - vinai/PhoWhisper-small
    """

    def __init__(
        self,
        model_name: str = "vinai/PhoWhisper-base",
        device: str | int | None = None,
    ):
        self.model_name = model_name

        if device is None:
            if torch.cuda.is_available():
                self.device = 0
                self.device_name = torch.cuda.get_device_name(0)
                self.torch_dtype = torch.float16
            else:
                self.device = -1
                self.device_name = "cpu"
                self.torch_dtype = torch.float32
        elif isinstance(device, str):
            if device.lower() == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "CUDA was requested but torch.cuda.is_available() is False."
                    )
                self.device = 0
                self.device_name = torch.cuda.get_device_name(0)
                self.torch_dtype = torch.float16
            elif device.lower() == "cpu":
                self.device = -1
                self.device_name = "cpu"
                self.torch_dtype = torch.float32
            else:
                raise ValueError("device must be None, 'cuda', 'cpu', 0, or -1.")
        else:
            self.device = device
            self.device_name = (
                torch.cuda.get_device_name(device)
                if isinstance(device, int) and device >= 0 and torch.cuda.is_available()
                else "cpu"
            )
            self.torch_dtype = torch.float16 if self.device != -1 else torch.float32

        print(f"Loading PhoWhisper model: {self.model_name}")
        print(f"Device: {self.device_name}")
        print(f"Torch dtype: {self.torch_dtype}")

        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=self.model_name,
            device=self.device,
            torch_dtype=self.torch_dtype,
        )

    def transcribe(self, audio_path: str | Path) -> dict:
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        result = self.pipe(str(audio_path))
        text = result.get("text", "")

        return {
            "model_name": self.model_name,
            "device": self.device_name,
            "text": text,
            "audio_path": str(audio_path),
        }