# Experimental Results

This document summarizes the main experimental results of the voice-based classroom attendance system.

Final system:

```text
Audio input
→ PhoWhisper ASR
→ Text keyword detection
→ ECAPA-TDNN speaker verification
→ Attendance decision
```

---

## 1. Dataset Summary

The project uses two main audio sources:

```text
1. Midterm ASR dataset
2. Additional attendance speech dataset
```

The additional attendance dataset contains Vietnamese attendance phrases such as:

```text
"Em là [Họ tên], có mặt."
"Em xác nhận có mặt trong buổi học hôm nay."
"[Họ tên] xác nhận có mặt."
```

The system was later extended with live microphone enrollment samples for the final live demo.

---

## 2. Initial Keyword Spotting Baseline

The first keyword spotting baseline used:

```text
Log-Mel statistical features
+ StandardScaler
+ Logistic Regression
```

The goal was to classify whether an audio segment contains the attendance keyword phrase `"có mặt"`.

### Result

The baseline worked on prepared audio files, but it was not robust enough for live Vietnamese microphone input.

Main issues:

```text
1. It did not truly understand Vietnamese words.
2. It classified the whole audio segment acoustically.
3. It was sensitive to microphone, noise, and speaking style.
4. It produced false positives and false negatives under domain mismatch.
```

### Conclusion

The Log-Mel Logistic Regression KWS model was kept as a baseline, but it was not selected for the final live system.

---

## 3. Final Keyword Detection Using PhoWhisper

The final system uses PhoWhisper ASR instead of the Log-Mel KWS classifier.

```text
Model: vinai/PhoWhisper-base
Task: Vietnamese automatic speech recognition
Keyword detection: transcript normalization + text matching
Target keyword: "có mặt"
```

### Example Result

Input speech:

```text
"Em là Nguyễn Anh Tuấn, có mặt."
```

PhoWhisper transcript:

```text
em là nguyễn anh tuấn có mặt.
```

Normalized transcript:

```text
em la nguyen anh tuan co mat
```

Keyword decision:

```text
keyword_present
```

### Conclusion

PhoWhisper significantly improved the Vietnamese keyword detection stage because the system now checks the actual recognized text instead of relying only on acoustic statistics.

---

## 4. Initial Speaker Verification Baseline

The first speaker verification baseline used:

```text
MFCC features
+ StandardScaler
+ speaker centroid profile
+ cosine similarity
```

Decision rule:

```text
Accept if:
score_claim >= threshold
and
margin >= epsilon
```

where:

```text
score_claim = similarity(input_voice, claimed_student_profile)
score_impostor = maximum similarity(input_voice, other_student_profiles)
margin = score_claim - score_impostor
```

### File-Based Result

The MFCC baseline worked reasonably on prepared audio files.

However, when tested with live microphone input, it became unstable.

### Live Microphone Problem

Example live microphone result for `student_001` before replacing MFCC:

```text
Claimed student: student_001
Speaker: student_001

Status: VOICE_MISMATCH
Score claim: -0.088386
Score impostor: 0.446092
Margin: -0.534478
Best impostor ID: student_003
```

Even after live enrollment, MFCC features were not consistent enough for reliable live speaker verification.

### Conclusion

The MFCC speaker verification method was kept as a baseline, but it was not selected for the final live system.

---

## 5. Final Speaker Verification Using ECAPA-TDNN

The final system uses ECAPA-TDNN speaker embeddings.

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
score_claim = cosine(input_embedding, claimed_student_profile)
score_impostor = maximum cosine(input_embedding, other_student_profiles)
margin = score_claim - score_impostor
```

### ECAPA Debug Result

For live microphone audio from `student_001`:

```text
student_001  score = 0.778775
student_002  score = 0.310641
student_004  score = 0.272454
student_006  score = 0.202484
student_003  score = 0.190649
student_005  score = 0.179310
```

Verifier decision:

```text
Decision: accept
Accepted: True
Score claim: 0.778775
Score impostor: 0.310641
Margin: 0.468135
Best impostor ID: student_002
Score threshold: 0.350000
Margin epsilon: 0.050000
```

### Conclusion

ECAPA-TDNN produced a much more reliable live speaker verification result than the MFCC baseline.

---

## 6. Final Live Demo Results

The final live demo uses:

```text
PhoWhisper-base
+ text keyword detector
+ ECAPA-TDNN speaker verification
```

---

### 6.1 Correct Identity Test

Test condition:

```text
Claimed student ID: student_001
Speaker: student_001
Phrase: "Em là Nguyen Anh Tuan, có mặt."
```

System output:

```text
Status: PRESENT
Accepted: True
Reason: keyword detected from ASR transcript and speaker verified by ECAPA
```

PhoWhisper ASR:

```text
Transcript: em là nguyễn anh tuấn có mặt.
Normalized: em la nguyen anh tuan co mat
Keyword decision: keyword_present
```

ECAPA speaker verification:

```text
Decision: accept
Score claim: 0.782793
Score impostor: 0.275968
Margin: 0.506825
Best impostor ID: student_004
Score threshold: 0.350000
Margin epsilon: 0.050000
```

Conclusion:

```text
The system correctly accepted the genuine attendance attempt.
```

---

### 6.2 Wrong Identity Test 1

Test condition:

```text
Claimed student ID: student_002
Speaker: student_001
Phrase: "Em là Vu Duy Minh Tien, có mặt."
```

System output:

```text
Status: VOICE_MISMATCH
Accepted: False
Reason: voice does not match the claimed identity
```

PhoWhisper ASR:

```text
Transcript: em là vũ thị minh tiến có mặt.
Normalized: em la vu thi minh tien co mat
Keyword decision: keyword_present
```

ECAPA speaker verification:

```text
Decision: reject
Score claim: 0.437396
Score impostor: 0.720598
Margin: -0.283202
Best impostor ID: student_001
Score threshold: 0.350000
Margin epsilon: 0.050000
```

Conclusion:

```text
Although the attendance keyword was detected, the voice matched student_001 more strongly than student_002. Therefore, the system correctly rejected the attempt.
```

---

### 6.3 Wrong Identity Test 2

Test condition:

```text
Claimed student ID: student_003
Speaker: student_001
Phrase: "Em xác nhận có mặt trong buổi học hôm nay."
```

System output:

```text
Status: VOICE_MISMATCH
Accepted: False
Reason: voice does not match the claimed identity
```

PhoWhisper ASR:

```text
Transcript: em xác nhận có mặt trong buổi học hôm nay.
Normalized: em xac nhan co mat trong buoi hoc hom nay
Keyword decision: keyword_present
```

ECAPA speaker verification:

```text
Decision: reject
Score claim: 0.302829
Score impostor: 0.821941
Margin: -0.519112
Best impostor ID: student_001
Score threshold: 0.350000
Margin epsilon: 0.050000
```

Conclusion:

```text
The system correctly rejected the wrong identity claim.
```

---

## 7. Final System Assessment

The final system successfully demonstrates the intended attendance logic:

```text
A student is marked present only when:
1. The attendance keyword "có mặt" is detected.
2. The speaker voice matches the claimed student identity.
```

Final result summary:

```text
Correct identity + correct keyword
→ PRESENT

Correct keyword + wrong speaker identity
→ VOICE_MISMATCH

Missing keyword
→ MISSING_KEYWORD
```

---

## 8. Limitations

The current live microphone validation was mainly performed with `student_001`.

For full-class deployment, each student should perform a short live enrollment stage using the same microphone setup.

Current enrollment condition:

```text
student_001: live microphone enrollment
student_002: dataset enrollment
student_003: dataset enrollment
student_004: dataset enrollment
student_005: dataset enrollment
student_006: dataset enrollment
```

Recommended full deployment condition:

```text
student_001: live microphone enrollment
student_002: live microphone enrollment
student_003: live microphone enrollment
student_004: live microphone enrollment
student_005: live microphone enrollment
student_006: live microphone enrollment
```

---

## 9. Conclusion

The final prototype is suitable for demonstrating a voice-based classroom attendance system.

The final selected architecture is:

```text
PhoWhisper-base ASR
+ text-based keyword detection
+ ECAPA-TDNN speaker verification
```

Compared with the initial baselines, the final architecture is more robust for Vietnamese live microphone input.

The system can be extended to the full class by collecting live enrollment samples for every student.
