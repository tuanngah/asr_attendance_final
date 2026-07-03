# Voice-Based Classroom Attendance System

This project implements a voice-based classroom attendance system using Vietnamese automatic speech recognition and speaker verification.

Final pipeline:

```text
Audio input
→ PhoWhisper ASR
→ Text keyword detection: "có mặt"
→ ECAPA-TDNN speaker verification
→ Attendance decision
```

---

## 1. Main Features

* Record attendance audio from microphone
* Transcribe Vietnamese speech using PhoWhisper
* Detect the attendance keyword phrase: "có mặt"
* Verify the claimed student identity using ECAPA-TDNN speaker embeddings
* Return attendance status:

  * `PRESENT`
  * `MISSING_KEYWORD`
  * `VOICE_MISMATCH`
  * `UNKNOWN_STUDENT`
  * `ERROR`
* Save attendance logs to CSV

---

## 2. Final Models

### 2.1 ASR / Keyword Spotting

The final system uses PhoWhisper for Vietnamese speech recognition.

```text
Model: vinai/PhoWhisper-base
Task: Vietnamese automatic speech recognition
Keyword detection: transcript normalization + text matching
Target keyword: "có mặt"
```

The original Log-Mel Logistic Regression KWS model is kept as a baseline experiment, but it is not used in the final live demo pipeline.

---

### 2.2 Speaker Verification

The final system uses a pretrained ECAPA-TDNN speaker embedding model.

```text
Model: speechbrain/spkrec-ecapa-voxceleb
Method: speaker embedding + cosine similarity
```

Decision rule:

```text
Accept if:
score_claim >= 0.35
and
margin >= 0.05
```

where:

```text
score_claim = cosine(input_voice, claimed_student_profile)
score_impostor = max cosine(input_voice, other_student_profiles)
margin = score_claim - score_impostor
```

The original MFCC centroid speaker verification model is kept as a baseline experiment, but it is not used in the final live demo pipeline.

---

## 3. Final Attendance Pipeline

```text
Audio input
→ PhoWhisper ASR
→ Transcript
→ Text keyword detector
→ ECAPA speaker verification
→ Attendance decision
```

Decision logic:

```text
If keyword "có mặt" is not detected:
    status = MISSING_KEYWORD

Else if speaker verification fails:
    status = VOICE_MISMATCH

Else:
    status = PRESENT
```

---

## 4. Project Structure

```text
asr_attendance/
├── app_streamlit_asr_ecapa.py
├── README.md
├── requirements.txt
├── run_app.bat
├── run_cli.bat
│
├── data/
│   ├── metadata/
│   ├── processed/
│   ├── raw/
│   └── live_enrollment/
│
├── models/
│   ├── speaker_profiles_ecapa/
│   ├── speaker_profiles/
│   └── kws/
│
├── outputs/
│   ├── recordings/
│   └── reports/
│
├── scripts/
│   ├── 23_collect_live_enrollment.py
│   ├── 26_build_ecapa_profiles.py
│   ├── 27_debug_ecapa_live_scores.py
│   └── 28_interactive_attendance_cli_asr_ecapa.py
│
└── src/
    ├── asr/
    ├── audio/
    ├── attendance/
    ├── kws/
    └── speaker/
```

---

## 5. Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install PyTorch with CUDA support:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Install other dependencies:

```powershell
pip install -r requirements.txt
```

Check GPU availability:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected output if GPU is available:

```text
True
NVIDIA GeForce RTX 3050 Laptop GPU
```

---

## 6. Build ECAPA Speaker Profiles

If ECAPA speaker profiles are not available, build them with:

```powershell
python .\scripts\26_build_ecapa_profiles.py
```

The output files are saved to:

```text
models/speaker_profiles_ecapa/ecapa_profiles.npz
models/speaker_profiles_ecapa/ecapa_metadata.json
```

For the current demo, `student_001` uses live microphone enrollment samples.

---

## 7. Live Enrollment

For stable live microphone speaker verification, each student should provide several live enrollment samples.

Example:

```powershell
python .\scripts\23_collect_live_enrollment.py `
    --student-id student_001 `
    --num-samples 8 `
    --duration 5
```

After collecting live enrollment data, rebuild ECAPA profiles:

```powershell
python .\scripts\26_build_ecapa_profiles.py
```

For full-class live deployment, every student should complete live enrollment using the same microphone environment.

---

## 8. Run Streamlit App

Run the final Streamlit app:

```powershell
streamlit run .\app_streamlit_asr_ecapa.py
```

Or double-click:

```text
run_app.bat
```

The app will open at:

```text
http://localhost:8501
```

---

## 9. Run CLI Demo

Run the final command-line demo:

```powershell
python .\scripts\28_interactive_attendance_cli_asr_ecapa.py
```

Or double-click:

```text
run_cli.bat
```

---

## 10. Demo Scenarios

### 10.1 Correct Identity

```text
Claimed ID: student_001
Speaker: student_001
Phrase: "Em là Nguyen Anh Tuan, có mặt."
Expected result: PRESENT
```

### 10.2 Wrong Identity

```text
Claimed ID: student_002
Speaker: student_001
Phrase: "Em là Nguyen Anh Tuan, có mặt."
Expected result: VOICE_MISMATCH
```

### 10.3 Missing Keyword

```text
Claimed ID: student_001
Speaker: student_001
Phrase: "Em đang kiểm tra microphone."
Expected result: MISSING_KEYWORD
```

---

## 11. Example Live Test Result

Correct identity test:

```text
Status: PRESENT
Accepted: True
Transcript: em là nguyễn anh tuấn có mặt.
Score claim: 0.782793
Score impostor: 0.275968
Margin: 0.506825
Decision: accept
```

Wrong identity test:

```text
Claimed ID: student_002
Speaker: student_001
Status: VOICE_MISMATCH
Best impostor ID: student_001
Decision: reject
```

---

## 12. Notes

The project includes both baseline and final models.

Baseline experiments:

```text
Keyword Spotting baseline:
Log-Mel statistical features + Logistic Regression

Speaker Verification baseline:
MFCC + speaker centroid + cosine similarity
```

Final live demo pipeline:

```text
PhoWhisper-base + ECAPA-TDNN
```

The final system demonstrates that voice-based attendance requires both:

```text
1. The correct attendance phrase
2. The correct speaker identity
```

Therefore, a student is marked present only when the phrase contains "có mặt" and the voice matches the claimed student profile.
