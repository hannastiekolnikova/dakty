# Dakty

**A playful trainer for the Ukrainian fingerspelling alphabet**, using a webcam and Google MediaPipe.

There is no ready-made model for Ukrainian fingerspelling, so Dakty learns from a native signer: you teach it each letter with a few seconds of examples, then it can quiz you.

![Dakty screen](selftest.png)

## How it works
1. MediaPipe finds 21 points on your hand in every camera frame.
2. The points are normalised: the wrist becomes the centre, the size of the hand doesn't matter, and a left hand is mirrored to look like a right one.
3. A k-nearest-neighbours classifier compares the hand with the examples you recorded. If the hand is far from everything it knows, it says "?" instead of guessing.

## Modes
- **1 · Play:** show the letter on the card and hold it until the ring fills. Points grow with your streak.
- **2 · Train:** pick a letter with ← →, show it, press SPACE to record 20 examples. 10+ examples per letter is enough to start. Letters with movement can be skipped.
- **3 · Free:** show any letter you taught and Dakty names it.

## Run
```
pip install mediapipe opencv-python pillow numpy
python trainer.py
```
The hand model `models/hand_landmarker.task` comes from Google MediaPipe (Apache 2.0).
Your examples are saved in `data/samples.json` and never leave your computer.

Made by [Hanna Stiekolnikova](https://hannastiekolnikova.github.io).
