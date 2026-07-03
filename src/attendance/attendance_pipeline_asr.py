from pathlib import Path

from src.asr.phowhisper_asr import PhoWhisperASR
from src.kws.text_keyword_detector import TextKeywordDetector
from src.speaker.verifier import SpeakerVerifier


class ASRAttendancePipeline:
    """
    Final attendance pipeline using:

    Audio
    -> PhoWhisper ASR
    -> text keyword detection
    -> Speaker Verification
    -> attendance decision

    Status:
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
        speaker_profile_dir: str | Path,
        phowhisper_model_name: str = "vinai/PhoWhisper-base",
        asr_device: int | None = None,
    ):
        self.asr = PhoWhisperASR(
            model_name=phowhisper_model_name,
            device=asr_device,
        )

        self.keyword_detector = TextKeywordDetector()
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
                "asr": None,
                "keyword": None,
                "speaker_verification": None,
            }

        try:
            asr_result = self.asr.transcribe(audio_path)
            keyword_result = self.keyword_detector.detect(asr_result["text"])

            if not keyword_result["detected"]:
                return {
                    "status": self.STATUS_MISSING_KEYWORD,
                    "accepted": False,
                    "claimed_student_id": claimed_student_id,
                    "audio_path": str(audio_path),
                    "reason": "attendance keyword was not detected in ASR transcript",
                    "asr": asr_result,
                    "keyword": keyword_result,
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
                    "asr": asr_result,
                    "keyword": keyword_result,
                    "speaker_verification": sv_result,
                }

            return {
                "status": self.STATUS_PRESENT,
                "accepted": True,
                "claimed_student_id": claimed_student_id,
                "audio_path": str(audio_path),
                "reason": "keyword detected from ASR transcript and speaker verified",
                "asr": asr_result,
                "keyword": keyword_result,
                "speaker_verification": sv_result,
            }

        except Exception as exc:
            return {
                "status": self.STATUS_ERROR,
                "accepted": False,
                "claimed_student_id": claimed_student_id,
                "audio_path": str(audio_path),
                "reason": str(exc),
                "asr": None,
                "keyword": None,
                "speaker_verification": None,
            }