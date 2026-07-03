from pathlib import Path
import sys
import csv
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.recorder import AudioRecorder
from src.attendance.attendance_pipeline_asr_ecapa import ASRECAPAAttendancePipeline


SPEAKER_PROFILE_DIR = PROJECT_ROOT / "models" / "speaker_profiles_ecapa"
STUDENTS_CSV = PROJECT_ROOT / "data" / "metadata" / "students.csv"

RECORDING_DIR = PROJECT_ROOT / "outputs" / "recordings" / "cli_asr_ecapa"
ATTENDANCE_LOG = PROJECT_ROOT / "outputs" / "reports" / "interactive_cli_asr_ecapa_attendance_log.csv"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path, row, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def print_students(students):
    print("\n========== STUDENT LIST ==========")

    for row in students:
        print(
            f"{row['student_id']:12s} | "
            f"{row['full_name']:25s} | "
            f"{row['mssv']}"
        )

    print("=" * 36)


def build_log_row(student_id, audio_path, result):
    timestamp = datetime.now().isoformat(timespec="seconds")

    asr = result.get("asr") or {}
    keyword = result.get("keyword") or {}
    sv = result.get("speaker_verification") or {}

    return {
        "timestamp": timestamp,
        "student_id": student_id,
        "accepted": result["accepted"],
        "status": result["status"],
        "reason": result["reason"],
        "audio_path": str(audio_path),
        "asr_model": asr.get("model_name", ""),
        "asr_device": asr.get("device", ""),
        "transcript": asr.get("text", ""),
        "normalized_transcript": keyword.get("normalized_transcript", ""),
        "keyword_decision": keyword.get("decision", ""),
        "keyword_detected": keyword.get("detected", ""),
        "sv_model": "speechbrain/spkrec-ecapa-voxceleb",
        "sv_decision": sv.get("decision", ""),
        "sv_score_claim": sv.get("score_claim", ""),
        "sv_score_impostor": sv.get("score_impostor", ""),
        "sv_margin": sv.get("margin", ""),
        "sv_best_impostor_id": sv.get("best_impostor_id", ""),
        "sv_score_threshold": sv.get("score_threshold", ""),
        "sv_margin_epsilon": sv.get("margin_epsilon", ""),
    }


def print_result(result):
    print("\n========== FINAL ATTENDANCE RESULT ==========")
    print(f"Status   : {result['status']}")
    print(f"Accepted : {result['accepted']}")
    print(f"Reason   : {result['reason']}")

    asr = result.get("asr")
    keyword = result.get("keyword")
    sv = result.get("speaker_verification")

    print("\n---------- PhoWhisper ASR ----------")
    if asr:
        print(f"Model      : {asr.get('model_name')}")
        print(f"Device     : {asr.get('device')}")
        print(f"Transcript : {asr.get('text')}")
    else:
        print("ASR was not executed.")

    print("\n---------- Text Keyword Detector ----------")
    if keyword:
        print(f"Decision   : {keyword['decision']}")
        print(f"Detected   : {keyword['detected']}")
        print(f"Normalized : {keyword['normalized_transcript']}")
    else:
        print("Keyword detector was not executed.")

    print("\n---------- ECAPA Speaker Verification ----------")
    if sv:
        print(f"Decision          : {sv['decision']}")
        print(f"Score claim       : {sv['score_claim']:.6f}")
        print(f"Score impostor    : {sv['score_impostor']:.6f}")
        print(f"Margin            : {sv['margin']:.6f}")
        print(f"Best impostor ID  : {sv['best_impostor_id']}")
        print(f"Score threshold   : {sv['score_threshold']:.6f}")
        print(f"Margin epsilon    : {sv['margin_epsilon']:.6f}")
    else:
        print("Speaker Verification was not executed.")

    print("=" * 43)


def main():
    students = read_csv(STUDENTS_CSV)
    student_ids = {row["student_id"] for row in students}

    print("\nVoice-Based Classroom Attendance System")
    print("Mode: Interactive CLI + Microphone + PhoWhisper + ECAPA")

    print("\nAvailable ASR models:")
    print("- vinai/PhoWhisper-tiny")
    print("- vinai/PhoWhisper-base")
    print("- vinai/PhoWhisper-small")

    model_name = input("\nPhoWhisper model [default=vinai/PhoWhisper-base]: ").strip()

    if model_name == "":
        model_name = "vinai/PhoWhisper-base"

    print("\nLoading final pipeline. This may take a while on first run...")

    pipeline = ASRECAPAAttendancePipeline(
        speaker_profile_dir=SPEAKER_PROFILE_DIR,
        phowhisper_model_name=model_name,
        sv_score_threshold=0.35,
        sv_margin_epsilon=0.05,
    )

    recorder = AudioRecorder(
        sample_rate=16000,
        channels=1,
    )

    log_fieldnames = [
        "timestamp",
        "student_id",
        "accepted",
        "status",
        "reason",
        "audio_path",
        "asr_model",
        "asr_device",
        "transcript",
        "normalized_transcript",
        "keyword_decision",
        "keyword_detected",
        "sv_model",
        "sv_decision",
        "sv_score_claim",
        "sv_score_impostor",
        "sv_margin",
        "sv_best_impostor_id",
        "sv_score_threshold",
        "sv_margin_epsilon",
    ]

    print("\nSystem is ready.")
    print("Type 'q' to quit.")

    while True:
        print_students(students)

        student_id = input("\nEnter student_id: ").strip()

        if student_id.lower() in ["q", "quit", "exit"]:
            break

        if student_id not in student_ids:
            print(f"\nUnknown student_id: {student_id}")
            continue

        duration_text = input("Recording duration seconds [default=5]: ").strip()

        if duration_text == "":
            duration = 5.0
        else:
            try:
                duration = float(duration_text)
            except ValueError:
                print("Invalid duration. Using default 5 seconds.")
                duration = 5.0

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_path = RECORDING_DIR / f"{timestamp}_{student_id}_asr_ecapa_cli.wav"

        print('\nSuggested phrase:')
        print('"Em là [họ tên], có mặt."')
        print('"Em xác nhận có mặt trong buổi học hôm nay."')

        input("\nPress ENTER to start recording...")

        try:
            recorder.record_to_file(
                output_path=audio_path,
                duration_seconds=duration,
            )
        except Exception as exc:
            print("\nRecording failed.")
            print(f"Error: {exc}")
            continue

        print("\nRunning PhoWhisper ASR + ECAPA Speaker Verification...")

        result = pipeline.process(
            audio_path=audio_path,
            claimed_student_id=student_id,
        )

        log_row = build_log_row(student_id, audio_path, result)
        append_csv(ATTENDANCE_LOG, log_row, log_fieldnames)

        print_result(result)

        print(f"\nAttendance log saved to:")
        print(ATTENDANCE_LOG)

        next_action = input("\nContinue? [Enter=yes, q=quit]: ").strip()

        if next_action.lower() in ["q", "quit", "exit"]:
            break

    print("\nSession finished.")
    print(f"Final log: {ATTENDANCE_LOG}")


if __name__ == "__main__":
    main()