from pathlib import Path
import sys
import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.speaker.ecapa_verifier import ECAPASpeakerVerifier


PROFILE_DIR = PROJECT_ROOT / "models" / "speaker_profiles_ecapa"


def find_latest_cli_recording():
    recording_dir = PROJECT_ROOT / "outputs" / "recordings" / "cli_asr"
    wav_files = sorted(recording_dir.glob("*.wav"))

    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in: {recording_dir}")

    return wav_files[-1]


def main():
    parser = argparse.ArgumentParser(
        description="Debug ECAPA speaker verification scores."
    )

    parser.add_argument(
        "--audio",
        default="latest",
        help="Audio path or 'latest'.",
    )

    parser.add_argument(
        "--student-id",
        default="student_001",
        help="Claimed student ID.",
    )

    args = parser.parse_args()

    if args.audio == "latest":
        audio_path = find_latest_cli_recording()
    else:
        audio_path = Path(args.audio)
        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path

    verifier = ECAPASpeakerVerifier(
        profile_dir=PROFILE_DIR,
        score_threshold=0.35,
        margin_epsilon=0.05,
    )

    input_emb = verifier.extract_embedding(audio_path)

    print("\n========== ECAPA LIVE DEBUG ==========")
    print(f"Audio      : {audio_path}")
    print(f"Claimed ID : {args.student_id}")

    print("\n---------- Scores against ECAPA profiles ----------")

    scores = []

    for student_id, profile in verifier.profiles.items():
        score = verifier._cosine_similarity(input_emb, profile)
        scores.append((student_id, score))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    for student_id, score in scores:
        marker = "<-- claimed" if student_id == args.student_id else ""
        print(f"{student_id:12s} score={score: .6f} {marker}")

    print("\n---------- Verifier decision ----------")
    result = verifier.score(audio_path, args.student_id)

    print(f"Decision        : {result['decision']}")
    print(f"Accepted        : {result['accepted']}")
    print(f"Score claim     : {result['score_claim']:.6f}")
    print(f"Score impostor  : {result['score_impostor']:.6f}")
    print(f"Margin          : {result['margin']:.6f}")
    print(f"Best impostor   : {result['best_impostor_id']}")
    print(f"Score threshold : {result['score_threshold']:.6f}")
    print(f"Margin epsilon  : {result['margin_epsilon']:.6f}")


if __name__ == "__main__":
    main()