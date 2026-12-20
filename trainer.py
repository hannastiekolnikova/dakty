"""
Dakty: a playful trainer for the Ukrainian fingerspelling alphabet (дактильна абетка).

The camera finds your hand (Google MediaPipe gives 21 points per hand).
There is no ready-made model for this alphabet, so Dakty learns from a native
signer: in TRAIN mode you show each letter a few times, and it remembers.
In PLAY mode it asks for letters and gives points when it recognises them.

    python trainer.py              start with the webcam
    python trainer.py --selftest   draw one screen without a camera (for checking)

Keys:  1 play   2 train   3 free     Q / Esc quit
TRAIN: ← → choose a letter   SPACE record samples   BACKSPACE delete this letter's samples
PLAY:  S skip a letter

Made by Hanna Stiekolnikova.
"""
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "hand_landmarker.task")
DATA = os.path.join(HERE, "data", "samples.json")
BEST = os.path.join(HERE, "data", "best.json")

LETTERS = list("АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ")
# bright, playful colours (all text pairs checked for contrast on the dark background)
BG, PANEL = (27, 19, 64), (40, 30, 92)
YELLOW, PINK, MINT, WHITE, SOFT = (255, 210, 63), (255, 93, 143), (61, 220, 151), (255, 255, 255), (190, 182, 230)
W, H = 1280, 720
CAM_W, CAM_H = 720, 540
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def font(size, bold=True):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        try:
            return ImageFont.truetype(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", name), size)
        except OSError:
            pass
    return ImageFont.load_default()


F_HUGE, F_BIG, F_MID, F_SMALL = font(190), font(44), font(26), font(19, bold=False)


# ---------- 1. Turning a hand into numbers ----------

def features(points, handedness):
    """21 points (x, y, z) -> 63 numbers that don't depend on where the hand is,
    how big it looks, or which hand it is."""
    p = np.array(points, dtype=np.float32)
    p -= p[0]                                   # the wrist becomes (0, 0, 0)
    if handedness == "Left":                    # mirror a left hand so both hands look alike
        p[:, 0] *= -1
    scale = np.linalg.norm(p[:, :2], axis=1).max() or 1
    return (p / scale).flatten()


class Brain:
    """k nearest neighbours: a new hand gets the letter of the most similar saved hands."""

    def __init__(self):
        self.samples = {}                       # letter -> list of feature lists
        if os.path.exists(DATA):
            with open(DATA, encoding="utf-8") as f:
                self.samples = json.load(f)

    def save(self):
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        with open(DATA, "w", encoding="utf-8") as f:
            json.dump(self.samples, f)

    def add(self, letter, feat):
        self.samples.setdefault(letter, []).append([round(float(v), 4) for v in feat])

    def count(self, letter):
        return len(self.samples.get(letter, []))

    def trained(self):
        return [l for l in LETTERS if self.count(l) >= 10]

    def predict(self, feat, k=7):
        X, y = [], []
        for letter, rows in self.samples.items():
            X += rows; y += [letter] * len(rows)
        if len(X) < k:
            return None, 0.0
        d = np.linalg.norm(np.array(X) - feat, axis=1)
        idx = np.argsort(d)[:k]
        votes = {}
        for i in idx:
            votes[y[i]] = votes.get(y[i], 0) + 1
        best = max(votes, key=votes.get)
        conf = votes[best] / k
        if d[idx[0]] > 0.6:                     # far from everything it knows: not sure
            conf *= 0.5
        return best, conf


# ---------- 2. Drawing the screen ----------

def draw_screen(cam, state):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # camera with rounded corners and the hand skeleton
    if cam is not None:
        c = Image.fromarray(cv2.cvtColor(cv2.resize(cam, (CAM_W, CAM_H)), cv2.COLOR_BGR2RGB))
        mask = Image.new("L", (CAM_W, CAM_H), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, CAM_W, CAM_H], radius=28, fill=255)
        img.paste(c, (40, 90), mask)
    else:
        d.rounded_rectangle([40, 90, 40 + CAM_W, 90 + CAM_H], radius=28, fill=PANEL)
        d.text((40 + CAM_W // 2, 90 + CAM_H // 2), "камера не знайдена", font=F_MID, fill=SOFT, anchor="mm")
    if state.get("points"):
        pts = [(40 + x * CAM_W, 90 + y * CAM_H) for x, y, _ in state["points"]]
        for a, b in CONNECTIONS:
            d.line([pts[a], pts[b]], fill=WHITE, width=3)
        for x, y in pts:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=MINT)
    # header
    d.text((40, 30), "Dakty", font=F_BIG, fill=YELLOW, anchor="lm")
    for i, (key, name) in enumerate([("1", "Гра"), ("2", "Навчання"), ("3", "Вільно")]):
        on = state["mode"] == ["play", "train", "free"][i]
        x = 250 + i * 190
        d.rounded_rectangle([x, 12, x + 175, 50], radius=19, fill=YELLOW if on else PANEL)
        d.text((x + 88, 31), f"{key} · {name}", font=F_SMALL, fill=BG if on else WHITE, anchor="mm")
    # right panel
    px = 800
    d.rounded_rectangle([px, 90, W - 40, 90 + CAM_H], radius=28, fill=PANEL)
    if state["mode"] == "play":
        target = state.get("target")
        d.text((px + 30, 125), "Покажи літеру", font=F_MID, fill=SOFT, anchor="lm")
        if target:
            card = PINK if state.get("flash", 0) > 0 else YELLOW
            d.rounded_rectangle([px + 30, 160, W - 70, 420], radius=24, fill=card)
            d.text(((px + W - 40) // 2, 290), target, font=F_HUGE, fill=BG, anchor="mm")
            # hold ring: fills while the right letter is held
            hold = state.get("hold", 0.0)
            cx, cy, r = px + 70, 470, 26
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(80, 66, 150), width=7)
            if hold > 0:
                d.arc([cx - r, cy - r, cx + r, cy + r], -90, -90 + 360 * hold, fill=MINT, width=7)
            d.text((cx + 45, cy), "тримай жест", font=F_SMALL, fill=SOFT, anchor="lm")
        else:
            d.text((px + 30, 250), "Спочатку навчи мене\nхоча б 2 літери (режим 2)", font=F_MID, fill=WHITE)
        d.text((px + 30, 545), f"{state['score']}", font=F_BIG, fill=YELLOW, anchor="lm")
        d.text((px + 30, 585), "очки", font=F_SMALL, fill=SOFT, anchor="lm")
        d.text((px + 180, 545), f"x{state['streak']}", font=F_BIG, fill=PINK, anchor="lm")
        d.text((px + 180, 585), "серія", font=F_SMALL, fill=SOFT, anchor="lm")
        d.text((px + 330, 545), f"{state['best']}", font=F_BIG, fill=MINT, anchor="lm")
        d.text((px + 330, 585), "рекорд", font=F_SMALL, fill=SOFT, anchor="lm")
    elif state["mode"] == "train":
        letter = state["letter"]
        n = state["brain"].count(letter)
        d.text((px + 30, 125), "Навчи мене літері", font=F_MID, fill=SOFT, anchor="lm")
        d.rounded_rectangle([px + 30, 160, W - 70, 420], radius=24, fill=MINT if n >= 10 else YELLOW)
        d.text(((px + W - 40) // 2, 290), letter, font=F_HUGE, fill=BG, anchor="mm")
        d.text((px + 30, 460), f"зразків: {n}   (потрібно 10+)", font=F_MID, fill=WHITE, anchor="lm")
        if state.get("recording", 0) > 0:
            d.text((px + 30, 505), "● запис...", font=F_MID, fill=PINK, anchor="lm")
        trained = state["brain"].trained()
        d.text((px + 30, 560), "вивчено: " + (" ".join(trained) if trained else "—"), font=F_SMALL, fill=SOFT)
    else:
        guess, conf = state.get("guess", (None, 0))
        d.text((px + 30, 125), "Я бачу", font=F_MID, fill=SOFT, anchor="lm")
        d.rounded_rectangle([px + 30, 160, W - 70, 420], radius=24, fill=YELLOW if guess and conf >= 0.6 else (80, 66, 150))
        d.text(((px + W - 40) // 2, 290), guess if guess and conf >= 0.6 else "?", font=F_HUGE, fill=BG, anchor="mm")
        d.text((px + 30, 460), f"впевненість: {int(conf * 100)}%", font=F_MID, fill=WHITE, anchor="lm")
    # footer hints
    hints = {"play": "S — пропустити     Q — вихід",
             "train": "← → обрати літеру     ПРОБІЛ — записати     BACKSPACE — стерти     Q — вихід",
             "free": "Показуй будь-які вивчені літери     Q — вихід"}[state["mode"]]
    d.text((40, 675), hints, font=F_SMALL, fill=SOFT, anchor="lm")
    if state.get("flash", 0) > 0 and state["mode"] == "play":   # confetti on a correct answer
        rnd = random.Random(state["score"])
        for _ in range(40):
            x, y = rnd.randint(px, W - 40), rnd.randint(90, 630)
            d.rectangle([x, y, x + 10, y + 6], fill=rnd.choice([YELLOW, PINK, MINT, WHITE]))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ---------- 3. The main loop ----------

def new_target(brain, old=None):
    pool = [l for l in brain.trained() if l != old] or brain.trained()
    return random.choice(pool) if len(brain.trained()) >= 2 else None


def main():
    brain = Brain()
    best = 0
    if os.path.exists(BEST):
        best = json.load(open(BEST)).get("best", 0)
    state = {"mode": "train" if len(brain.trained()) < 2 else "play", "letter": LETTERS[0], "brain": brain,
             "score": 0, "streak": 0, "best": best, "hold": 0.0, "flash": 0}
    state["target"] = new_target(brain)

    if "--selftest" in sys.argv:              # draw a screen without a camera and stop
        rnd = np.random.default_rng(1)
        state.update(mode="play", target="Ж", score=12, streak=3, hold=0.6,
                     points=[(0.45 + 0.1 * math.cos(i), 0.5 + 0.2 * math.sin(i), 0) for i in range(21)])
        cv2.imwrite(os.path.join(HERE, "selftest.png"), draw_screen(rnd.integers(40, 90, (CAM_H, CAM_W, 3), dtype=np.uint8), state))
        print("saved selftest.png")
        return

    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    import mediapipe as mp
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_hands=1))

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Dakty", cv2.WINDOW_AUTOSIZE)
    t0, last = time.time(), time.time()
    while True:
        ok, frame = cap.read()
        frame = cv2.flip(frame, 1) if ok else None    # mirror, like a selfie camera
        now = time.time(); dt = now - last; last = now
        state["points"], feat = None, None
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((now - t0) * 1000))
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                state["points"] = [(p.x, p.y, p.z) for p in lm]
                # MediaPipe expects a mirrored (selfie) image, so its left/right label is already right
                feat = features(state["points"], res.handedness[0][0].category_name)

        if state["mode"] == "train" and state.get("recording", 0) > 0:
            if feat is not None:
                brain.add(state["letter"], feat); state["recording"] -= 1
                if state["recording"] == 0:
                    brain.save()
        guess, conf = brain.predict(feat) if feat is not None else (None, 0.0)
        state["guess"] = (guess, conf)
        if state["mode"] == "play" and state.get("target"):
            if guess == state["target"] and conf >= 0.6:
                state["hold"] = min(1.0, state["hold"] + dt / 0.6)
            else:
                state["hold"] = max(0.0, state["hold"] - dt / 0.4)
            if state["hold"] >= 1.0:
                state["streak"] += 1
                state["score"] += 10 * state["streak"]
                state["best"] = max(state["best"], state["score"])
                json.dump({"best": state["best"]}, open(BEST, "w"))
                state["flash"], state["hold"] = 0.5, 0.0
                state["target"] = new_target(brain, state["target"])
        state["flash"] = max(0, state.get("flash", 0) - dt)

        cv2.imshow("Dakty", draw_screen(frame, state))
        key = cv2.waitKeyEx(1)
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty("Dakty", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("1"), ord("2"), ord("3")):
            state["mode"] = ["play", "train", "free"][key - ord("1")]
            if state["mode"] == "play":
                state["target"] = new_target(brain); state["score"] = state["streak"] = 0
        elif state["mode"] == "train":
            i = LETTERS.index(state["letter"])
            if key in (2424832, 81):                   # left arrow
                state["letter"] = LETTERS[(i - 1) % len(LETTERS)]
            elif key in (2555904, 83):                 # right arrow
                state["letter"] = LETTERS[(i + 1) % len(LETTERS)]
            elif key == 32:                            # space: record 20 frames of this letter
                state["recording"] = 20
            elif key == 8:                             # backspace
                brain.samples.pop(state["letter"], None); brain.save()
        elif state["mode"] == "play" and key in (ord("s"), ord("S")):
            state["streak"] = 0; state["target"] = new_target(brain, state["target"])
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
