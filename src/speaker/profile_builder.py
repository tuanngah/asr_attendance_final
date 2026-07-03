from pathlib import Path
import csv
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.speaker.mfcc_extractor import MFCCExtractor


class SpeakerProfileBuilder:
    """
    Builds speaker profiles from enrollment recordings.

    In the current final system, we use attendance-only enrollment:
    - source == attendance_extra
    - category == attendance
    - split == enrollment

    Each speaker profile is the centroid of standardized MFCC feature vectors.
    """

    def __init__(
        self,
        project_root: str | Path,
        sample_rate: int = 16000,
        n_mfcc: int = 20,
        score_threshold: float = 0.40,
        margin_epsilon: float = 0.10,
    ):
        self.project_root = Path(project_root)
        self.extractor = MFCCExtractor(sample_rate=sample_rate, n_mfcc=n_mfcc)

        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.score_threshold = score_threshold
        self.margin_epsilon = margin_epsilon

    def read_manifest(self, manifest_path: str | Path) -> list[dict]:
        manifest_path = Path(manifest_path)

        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def filter_attendance_only_enrollment(self, rows: list[dict]) -> list[dict]:
        return [
            row for row in rows
            if row.get("split") == "enrollment"
            and row.get("source") == "attendance_extra"
            and row.get("category") == "attendance"
        ]

    def extract_features(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        features = []
        labels = []
        recording_ids = []

        for row in rows:
            processed_path = self.project_root / row["processed_path"]

            feature = self.extractor.extract(processed_path)

            features.append(feature)
            labels.append(row["student_id"])
            recording_ids.append(row["recording_id"])

        return np.vstack(features), np.array(labels), recording_ids

    def build_profiles(
        self,
        features_scaled: np.ndarray,
        labels: np.ndarray,
    ) -> dict[str, np.ndarray]:
        profiles = {}

        for student_id in sorted(set(labels)):
            student_features = features_scaled[labels == student_id]
            profile = np.mean(student_features, axis=0)
            profiles[student_id] = profile.astype(np.float32)

        return profiles

    def build_from_manifest(self, manifest_path: str | Path) -> dict:
        rows = self.read_manifest(manifest_path)
        enrollment_rows = self.filter_attendance_only_enrollment(rows)

        if not enrollment_rows:
            raise ValueError("No attendance-only enrollment rows found.")

        features, labels, recording_ids = self.extract_features(enrollment_rows)

        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        profiles = self.build_profiles(features_scaled, labels)

        enrollment_count_by_student = {
            student_id: int(np.sum(labels == student_id))
            for student_id in sorted(set(labels))
        }

        return {
            "profiles": profiles,
            "scaler": scaler,
            "enrollment_rows": enrollment_rows,
            "recording_ids": recording_ids,
            "enrollment_count_by_student": enrollment_count_by_student,
        }

    def save(self, build_result: dict, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        profiles = build_result["profiles"]
        scaler = build_result["scaler"]

        profiles_path = output_dir / "mfcc_attendance_only_profiles.npz"
        scaler_path = output_dir / "mfcc_attendance_only_scaler_params.npz"
        metadata_path = output_dir / "mfcc_attendance_only_metadata.json"

        np.savez(profiles_path, **profiles)

        np.savez(
            scaler_path,
            mean=scaler.mean_,
            scale=scaler.scale_,
            var=scaler.var_,
        )

        metadata = {
            "model": "MFCC + attendance-only enrollment + StandardScaler + centroid profile + cosine similarity",
            "sample_rate": self.sample_rate,
            "n_mfcc": self.n_mfcc,
            "feature_dim": self.extractor.feature_dim,
            "score_threshold": self.score_threshold,
            "margin_epsilon": self.margin_epsilon,
            "student_ids": sorted(profiles.keys()),
            "num_students": len(profiles),
            "num_enrollment_files": len(build_result["enrollment_rows"]),
            "enrollment_count_by_student": build_result["enrollment_count_by_student"],
            "decision_rule": "accept if score_claim >= score_threshold and margin >= margin_epsilon",
        }

        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

        print(f"Saved profiles : {profiles_path}")
        print(f"Saved scaler   : {scaler_path}")
        print(f"Saved metadata : {metadata_path}")