from pathlib import Path
import sys
import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.asr.phowhisper_asr import PhoWhisperASR
from src.kws.text_keyword_detector import TextKeywordDetector


def main():
    parser = argparse.ArgumentParser(
        description="Test PhoWhisper ASR on a single audio file."
    )

    parser.add_argument(
        "--audio",
        required=True,
        help="Path to WAV audio.",
    )

    parser.add_argument(
        "--model",
        default="vinai/PhoWhisper-base",
        help="PhoWhisper model name.",
    )

    args = parser.parse_args()

    audio_path = Path(args.audio)

    if not audio_path.is_absolute():
        audio_path = PROJECT_ROOT / audio_path

    asr = PhoWhisperASR(model_name=args.model)
    keyword_detector = TextKeywordDetector()

    result = asr.transcribe(audio_path)
    keyword = keyword_detector.detect(result["text"])

    print("\n========== PHOWHISPER ASR TEST ==========")
    print(f"Model      : {args.model}")
    print(f"Audio      : {audio_path}")
    print(f"Transcript : {result['text']}")

    print("\n---------- Keyword Detection ----------")
    print(f"Normalized : {keyword['normalized_transcript']}")
    print(f"Keyword    : {keyword['keyword']}")
    print(f"Decision   : {keyword['decision']}")
    print(f"Detected   : {keyword['detected']}")


if __name__ == "__main__":
    main()