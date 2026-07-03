from pathlib import Path
import sys
import argparse
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.recorder import AudioRecorder


OUTPUT_ROOT = PROJECT_ROOT / "data" / "live_enrollment"


PHRASES = [
    "Em là {name}, có mặt.",
    "Em xác nhận có mặt trong buổi học hôm nay.",
    "{name} xác nhận có mặt.",
    "Hôm nay em có mặt trong lớp Nhận dạng tiếng nói.",
    "Em là {name}, mã sinh viên {mssv}, có mặt.",
]


STUDENT_INFO = {
    "student_001": ("Nguyen Anh Tuan", "22014593"),
    "student_002": ("Vu Duy Minh Tien", "22014579"),
    "student_003": ("Nguyen Tien Minh", "22010759"),
    "student_004": ("Pham Tuan Anh", "22011107"),
    "student_005": ("Nguyen Thi Lam Nhi", "22010664"),
    "student_006": ("Nguyen Vu Phung Anh", "22010994"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Collect live microphone enrollment samples for a student."
    )

    parser.add_argument(
        "--student-id",
        required=True,
        help="Student ID, e.g., student_001",
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of live enrollment samples to record.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Recording duration per sample.",
    )

    args = parser.parse_args()

    if args.student_id not in STUDENT_INFO:
        raise ValueError(f"Unknown student_id: {args.student_id}")

    full_name, mssv = STUDENT_INFO[args.student_id]

    output_dir = OUTPUT_ROOT / args.student_id
    output_dir.mkdir(parents=True, exist_ok=True)

    recorder = AudioRecorder(
        sample_rate=16000,
        channels=1,
    )

    print("\n========== LIVE ENROLLMENT COLLECTION ==========")
    print(f"Student ID : {args.student_id}")
    print(f"Full name  : {full_name}")
    print(f"MSSV       : {mssv}")
    print(f"Output dir : {output_dir}")
    print(f"Samples    : {args.num_samples}")
    print(f"Duration   : {args.duration} seconds")

    for i in range(args.num_samples):
        phrase_template = PHRASES[i % len(PHRASES)]
        phrase = phrase_template.format(name=full_name, mssv=mssv)

        print("\n----------------------------------------")
        print(f"Sample {i + 1}/{args.num_samples}")
        print("Please say:")
        print(f'"{phrase}"')

        input("Press ENTER to start recording...")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"{args.student_id}_live_enroll_{i + 1:02d}_{timestamp}.wav"

        recorder.record_to_file(
            output_path=output_path,
            duration_seconds=args.duration,
        )

    print("\nLive enrollment collection completed.")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()