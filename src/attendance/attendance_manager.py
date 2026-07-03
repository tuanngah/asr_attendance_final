from pathlib import Path
import csv
from datetime import datetime


class AttendanceManager:
    """
    Stores attendance records for a class/session.

    A student can be marked PRESENT only once.
    Later attempts are logged as ALREADY_PRESENT.
    """

    def __init__(self, output_csv: str | Path):
        self.output_csv = Path(output_csv)
        self.records = {}
        self.attempts = []

    def mark(self, student_id: str, pipeline_result: dict) -> dict:
        timestamp = datetime.now().isoformat(timespec="seconds")

        if pipeline_result["accepted"]:
            if student_id in self.records:
                final_status = "ALREADY_PRESENT"
                accepted = True
            else:
                final_status = "PRESENT"
                accepted = True
                self.records[student_id] = {
                    "student_id": student_id,
                    "timestamp": timestamp,
                    "status": final_status,
                }
        else:
            final_status = pipeline_result["status"]
            accepted = False

        attempt = {
            "timestamp": timestamp,
            "student_id": student_id,
            "accepted": accepted,
            "status": final_status,
            "reason": pipeline_result.get("reason", ""),
            "audio_path": pipeline_result.get("audio_path", ""),
            "keyword_probability": self._safe_nested(
                pipeline_result,
                ["kws", "keyword_probability"],
            ),
            "keyword_threshold": self._safe_nested(
                pipeline_result,
                ["kws", "keyword_threshold"],
            ),
            "sv_score_claim": self._safe_nested(
                pipeline_result,
                ["speaker_verification", "score_claim"],
            ),
            "sv_score_impostor": self._safe_nested(
                pipeline_result,
                ["speaker_verification", "score_impostor"],
            ),
            "sv_margin": self._safe_nested(
                pipeline_result,
                ["speaker_verification", "margin"],
            ),
            "sv_best_impostor_id": self._safe_nested(
                pipeline_result,
                ["speaker_verification", "best_impostor_id"],
            ),
        }

        self.attempts.append(attempt)

        return attempt

    def save(self) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "timestamp",
            "student_id",
            "accepted",
            "status",
            "reason",
            "audio_path",
            "keyword_probability",
            "keyword_threshold",
            "sv_score_claim",
            "sv_score_impostor",
            "sv_margin",
            "sv_best_impostor_id",
        ]

        with self.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.attempts)

    @staticmethod
    def _safe_nested(data: dict, keys: list[str]):
        current = data

        for key in keys:
            if current is None:
                return ""
            if key not in current:
                return ""
            current = current[key]

        return current