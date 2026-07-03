from pathlib import Path
import sys
import csv
from datetime import datetime

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.recorder import AudioRecorder
from src.attendance.attendance_pipeline_asr_ecapa import ASRECAPAAttendancePipeline


SPEAKER_PROFILE_DIR = PROJECT_ROOT / "models" / "speaker_profiles_ecapa"
STUDENTS_CSV = PROJECT_ROOT / "data" / "metadata" / "students.csv"

RECORDING_DIR = PROJECT_ROOT / "outputs" / "recordings" / "streamlit_asr_ecapa"
ATTENDANCE_LOG = PROJECT_ROOT / "outputs" / "reports" / "streamlit_asr_ecapa_attendance_log.csv"


def read_students(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, row: dict, fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


@st.cache_resource(show_spinner=False)
def load_pipeline(model_name: str):
    return ASRECAPAAttendancePipeline(
        speaker_profile_dir=SPEAKER_PROFILE_DIR,
        phowhisper_model_name=model_name,
        sv_score_threshold=0.35,
        sv_margin_epsilon=0.05,
    )


@st.cache_resource(show_spinner=False)
def load_recorder():
    return AudioRecorder(
        sample_rate=16000,
        channels=1,
    )


def format_student_label(student: dict) -> str:
    return f"{student['student_id']} | {student['full_name']} | {student['mssv']}"


def build_log_row(student: dict, audio_path: Path, result: dict) -> dict:
    timestamp = datetime.now().isoformat(timespec="seconds")

    asr = result.get("asr") or {}
    keyword = result.get("keyword") or {}
    sv = result.get("speaker_verification") or {}

    return {
        "timestamp": timestamp,
        "student_id": student["student_id"],
        "full_name": student["full_name"],
        "mssv": student["mssv"],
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


def render_status(result: dict):
    status = result["status"]
    accepted = result["accepted"]

    if accepted:
        st.success(f"PRESENT — Accepted")
    elif status == "MISSING_KEYWORD":
        st.warning("MISSING_KEYWORD — Attendance keyword was not detected")
    elif status == "VOICE_MISMATCH":
        st.error("VOICE_MISMATCH — Voice does not match claimed student")
    elif status == "UNKNOWN_STUDENT":
        st.error("UNKNOWN_STUDENT — Student is not registered")
    else:
        st.error(f"{status} — {result['reason']}")


def render_result(result: dict):
    st.subheader("Attendance Decision")
    render_status(result)

    st.write(f"**Status:** `{result['status']}`")
    st.write(f"**Accepted:** `{result['accepted']}`")
    st.write(f"**Reason:** {result['reason']}")
    st.write(f"**Claimed student:** `{result['claimed_student_id']}`")

    asr = result.get("asr")
    keyword = result.get("keyword")
    sv = result.get("speaker_verification")

    st.divider()

    st.subheader("PhoWhisper ASR")

    if asr:
        st.write(f"**Model:** `{asr.get('model_name')}`")
        st.write(f"**Device:** `{asr.get('device')}`")
        st.write("**Transcript:**")
        st.info(asr.get("text", ""))
    else:
        st.write("ASR was not executed.")

    st.subheader("Text Keyword Detection")

    if keyword:
        st.write(f"**Decision:** `{keyword['decision']}`")
        st.write(f"**Detected:** `{keyword['detected']}`")
        st.write(f"**Normalized transcript:** `{keyword['normalized_transcript']}`")
    else:
        st.write("Keyword detector was not executed.")

    st.subheader("ECAPA Speaker Verification")

    if sv:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Score Claim", f"{sv['score_claim']:.4f}")

        with col2:
            st.metric("Score Impostor", f"{sv['score_impostor']:.4f}")

        with col3:
            st.metric("Margin", f"{sv['margin']:.4f}")

        st.write(f"**Decision:** `{sv['decision']}`")
        st.write(f"**Best impostor ID:** `{sv['best_impostor_id']}`")
        st.write(f"**Score threshold:** `{sv['score_threshold']:.4f}`")
        st.write(f"**Margin epsilon:** `{sv['margin_epsilon']:.4f}`")
    else:
        st.write("Speaker Verification was not executed.")


def render_log_table():
    st.subheader("Attendance Log")

    if not ATTENDANCE_LOG.exists():
        st.info("No attendance log yet.")
        return

    df = pd.read_csv(ATTENDANCE_LOG)

    display_columns = [
        "timestamp",
        "student_id",
        "full_name",
        "accepted",
        "status",
        "transcript",
        "sv_score_claim",
        "sv_margin",
        "sv_best_impostor_id",
    ]

    available_columns = [c for c in display_columns if c in df.columns]

    st.dataframe(
        df[available_columns].sort_values("timestamp", ascending=False),
        use_container_width=True,
    )

    csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    st.download_button(
        label="Download attendance log CSV",
        data=csv_bytes,
        file_name="streamlit_asr_ecapa_attendance_log.csv",
        mime="text/csv",
    )


def main():
    st.set_page_config(
        page_title="Voice Attendance System",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("Voice-Based Classroom Attendance System")
    st.caption("PhoWhisper ASR + ECAPA-TDNN Speaker Verification")

    students = read_students(STUDENTS_CSV)

    if not students:
        st.error("No students found in students.csv")
        return

    st.sidebar.header("Model Settings")

    model_name = st.sidebar.selectbox(
        "PhoWhisper model",
        options=[
            "vinai/PhoWhisper-base",
            "vinai/PhoWhisper-tiny",
            "vinai/PhoWhisper-small",
        ],
        index=0,
    )

    st.sidebar.write("Speaker Verification:")
    st.sidebar.code("speechbrain/spkrec-ecapa-voxceleb")

    with st.spinner("Loading PhoWhisper + ECAPA models..."):
        pipeline = load_pipeline(model_name)

    recorder = load_recorder()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Attendance Input")

        student_labels = [format_student_label(s) for s in students]

        selected_label = st.selectbox(
            "Select student",
            options=student_labels,
        )

        selected_index = student_labels.index(selected_label)
        selected_student = students[selected_index]

        student_id = selected_student["student_id"]
        full_name = selected_student["full_name"]
        mssv = selected_student["mssv"]

        st.write(f"**Student ID:** `{student_id}`")
        st.write(f"**Full name:** {full_name}")
        st.write(f"**MSSV:** `{mssv}`")

        duration = st.slider(
            "Recording duration seconds",
            min_value=3.0,
            max_value=8.0,
            value=5.0,
            step=0.5,
        )

        st.info('Suggested phrase: "Em là [họ tên], có mặt."')

        if st.button("Record and Check Attendance", type="primary"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            audio_path = RECORDING_DIR / f"{timestamp}_{student_id}_streamlit_asr_ecapa.wav"

            with st.spinner("Recording. Please speak now..."):
                recorder.record_to_file(
                    output_path=audio_path,
                    duration_seconds=duration,
                )

            st.session_state["last_audio_path"] = str(audio_path)

            with st.spinner("Running PhoWhisper ASR + ECAPA Speaker Verification..."):
                result = pipeline.process(
                    audio_path=audio_path,
                    claimed_student_id=student_id,
                )

            st.session_state["last_result"] = result

            fieldnames = [
                "timestamp",
                "student_id",
                "full_name",
                "mssv",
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

            log_row = build_log_row(
                student=selected_student,
                audio_path=audio_path,
                result=result,
            )

            append_csv(
                path=ATTENDANCE_LOG,
                row=log_row,
                fieldnames=fieldnames,
            )

            st.success("Processing completed.")

        if "last_audio_path" in st.session_state:
            st.subheader("Last Recorded Audio")
            st.audio(st.session_state["last_audio_path"])

    with col_right:
        if "last_result" in st.session_state:
            render_result(st.session_state["last_result"])
        else:
            st.info("No result yet. Select a student, record audio, and run attendance check.")

    st.divider()

    render_log_table()


if __name__ == "__main__":
    main()