# GestureType v3
Real-time two-way sign aid for STEM vocabulary.
- Camera: live hand landmarks (MediaPipe) drawn on the video; recognized signs appear as captions underneath.
- Voice to Sign: speak, and each word is shown on a sign stage at adjustable speed (replays your recorded sign, otherwise fingerspells).
- Teach, Spell and Quiz tabs. Needs internet for speech recognition.
Files to upload to GitHub (flat): index.html, icon.png, icon-round.png, package.json, capacitor.config.json, train_gesturetype.py, README.md
Then create the file .github/workflows/build-apk.yml and paste the contents of build-apk.yml. Run Actions > Build APK, download GestureType-apk.
