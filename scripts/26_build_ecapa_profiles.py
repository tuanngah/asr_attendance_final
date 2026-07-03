from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.speaker.ecapa_verifier import ECAPASpeakerVerifier


ENROLLMENT_MANIFEST = PROJECT_ROOT / "data" / "metadata" / "enrollment_manifest.csv"
LIVE_ROOT = PROJECT_ROOT / "data" / "live_enrollment"

OUTPUT_DIR = PROJECT_ROOT / "models" / "speaker_profiles_ecapa"
OUTPUT_PROFILES = OUTPUT_DIR / "ecapa_profiles.npz"
OUTPUT_METADATA = OUTPUT_DIR / "ecapa_metadata.json"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_dataset_enrollment_files():
    rows = read_csv(ENROLLMENT_MANIFEST)

    files_by_student = {}

    for row in rows:
        student_id = row["student_id"]
        audio_path = PROJECT_ROOT / row["processed_path"]

        files_by_student.setdefault(student_id, []).append(audio_path)

    return files_by_student


def get_live_enrollment_files():
    files_by_student = {}

    if not LIVE_ROOT.exists():
        return files_by_student

    for student_dir in sorted(LIVE_ROOT.iterdir()):
        if not student_dir.is_dir():
            continue

        student_id = student_dir.name
        wav_files = sorted(student_dir.glob("*.wav"))

        if wav_files:
            files_by_student[student_id] = wav_files

    return files_by_student


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== BUILD ECAPA SPEAKER PROFILES ==========")

    dataset_files = get_dataset_enrollment_files()
    live_files = get_live_enrollment_files()

    all_student_ids = sorted(set(dataset_files.keys()) | set(live_files.keys()))

    if not all_student_ids:
        raise ValueError("No enrollment files found.")

    # Temporary verifier object for embedding extraction only.
    # It needs a dummy profile file to initialize, so create one if missing.
    if not OUTPUT_PROFILES.exists():
        np.savez(OUTPUT_PROFILES, dummy=np.zeros(192, dtype=np.float32))

    extractor = ECAPASpeakerVerifier(
        profile_dir=OUTPUT_DIR,
        score_threshold=0.35,
        margin_epsilon=0.05,
    )

    profiles = {}
    metadata = {
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "device": extractor.device,
        "students": {},
        "profile_rule": "prefer live_enrollment if available; otherwise use dataset enrollment_manifest",
    }

    for student_id in all_student_ids:
        if student_id in live_files:
            audio_files = live_files[student_id]
            source = "live_enrollment"
        else:
            audio_files = dataset_files[student_id]
            source = "dataset_enrollment"

        print(f"\nStudent: {student_id}")
        print(f"Source : {source}")
        print(f"Files  : {len(audio_files)}")

        embeddings = []

        for audio_path in audio_files:
            print(f"- {audio_path.name}")
            emb = extractor.extract_embedding(audio_path)
            embeddings.append(emb)

        profile = np.mean(np.vstack(embeddings), axis=0).astype(np.float32)

        norm = np.linalg.norm(profile)

        if norm > 1e-8:
            profile = profile / norm

        profiles[student_id] = profile.astype(np.float32)

        metadata["students"][student_id] = {
            "source": source,
            "num_files": len(audio_files),
            "files": [str(p) for p in audio_files],
        }

    # Remove dummy profile if present.
    if "dummy" in profiles:
        del profiles["dummy"]

    np.savez(OUTPUT_PROFILES, **profiles)

    with OUTPUT_METADATA.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\nSaved ECAPA profiles:")
    print(OUTPUT_PROFILES)
    print("\nSaved metadata:")
    print(OUTPUT_METADATA)

    print("\nSummary:")
    for student_id, info in metadata["students"].items():
        print(
            f"{student_id:12s} | "
            f"{info['source']:18s} | "
            f"{info['num_files']} files"
        )


if __name__ == "__main__":
    main()