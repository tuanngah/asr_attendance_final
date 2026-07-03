from pathlib import Path

from src.kws.keyword_detector import KeywordDetector
from src.speaker.verifier import SpeakerVerifier


class AttendancePipeline:
    """
    Final attendance decision pipeline.

    Input:
    - audio_path
    - claimed_student_id

    Processing:
    1. Keyword Spotting checks whether the audio contains the attendance phrase.
    2. Speaker Verification checks whether the voice matches the claimed identity.
    3. The final decision is produced.

    Final statuses:
    - PRESENT
    - MISSING_KEYWORD
    - VOICE_MISMATCH
    - UNKNOWN_STUDENT
    - ERROR
    """

    STATUS_PRESENT = "PRESENT"
    STATUS_MISSING_KEYWORD = "MISSING_KEYWORD"
    STATUS_VOICE_MISMATCH = "VOICE_MISMATCH"
    STATUS_UNKNOWN_STUDENT = "UNKNOWN_STUDENT"
    STATUS_ERROR = "ERROR"

    def __init__(
        self,
        kws_model_dir: str | Path,
        speaker_profile_dir: str | Path,
    ):
        self.keyword_detector = KeywordDetector(kws_model_dir)
        self.speaker_verifier = SpeakerVerifier(speaker_profile_dir)

    def list_students(self) -> list[str]:
        return self.speaker_verifier.list_students()

    def process(
        self,
        audio_path: str | Path,
        claimed_student_id: str,
    ) -> dict:
        audio_path = Path(audio_path)

        if claimed_student_id not in self.speaker_verifier.list_students():
            return {
                "status": self.STATUS_UNKNOWN_STUDENT,
                "accepted": False,
                "claimed_student_id": claimed_student_id,
                "audio_path": str(audio_path),
                "reason": "claimed_student_id is not registered",
                "kws": None,
                "speaker_verification": None,
            }

        try:
            kws_result = self.keyword_detector.score(audio_path)

            if not kws_result["detected"]:
                return {
                    "status": self.STATUS_MISSING_KEYWORD,
                    "accepted": False,
                    "claimed_student_id": claimed_student_id,
                    "audio_path": str(audio_path),
                    "reason": "attendance keyword was not detected",
                    "kws": kws_result,
                    "speaker_verification": None,
                }

            sv_result = self.speaker_verifier.score(audio_path, claimed_student_id)

            if not sv_result["accepted"]:
                return {
                    "status": self.STATUS_VOICE_MISMATCH,
                    "accepted": False,
                    "claimed_student_id": claimed_student_id,
                    "audio_path": str(audio_path),
                    "reason": "voice does not match the claimed identity",
                    "kws": kws_result,
                    "speaker_verification": sv_result,
                }

            return {
                "status": self.STATUS_PRESENT,
                "accepted": True,
                "claimed_student_id": claimed_student_id,
                "audio_path": str(audio_path),
                "reason": "keyword detected and speaker verified",
                "kws": kws_result,
                "speaker_verification": sv_result,
            }

        except Exception as exc:
            return {
                "status": self.STATUS_ERROR,
                "accepted": False,
                "claimed_student_id": claimed_student_id,
                "audio_path": str(audio_path),
                "reason": str(exc),
                "kws": None,
                "speaker_verification": None,
            }