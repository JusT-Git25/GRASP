import argparse
from collections import deque
import cv2
import numpy as np
from Src.skinDetect import SkinDetector
from bgsub import FrozenBackground
from gesture import GestureClassifier
from Src.hand_utils import (
    elliptical_kernel,
    grow_from_seed,
    clean_hand_mask,
    largest_contour,
    find_fingertips,
)

# ---------------- parameters ----------------
SEED_DILATE  = 5        # how far motion reaches to claim a skin blob
MIN_SEED_PX  = 30       # motion pixels a skin blob needs to count as the hand
SKIN_CLOSE   = 3
JOIN_K       = 7
MASK_KEEP    = 0.6      # temporal averaging: higher = steadier but laggier
MIN_AREA     = 600
HOLD_FRAMES  = 5        # keep the last contour this many frames after losing the hand

SMOOTH_SIGMA = 3
MIN_REACH    = 1.5
PROMINENCE   = 0.4

K_SEED = elliptical_kernel(SEED_DILATE)
K_SKIN = elliptical_kernel(SKIN_CLOSE)
K_JOIN = elliptical_kernel(JOIN_K)


class HandPipeline:
    """Stateful hand segmentation, fingertip detection, and gesture classification pipeline."""

    def __init__(self, use_bgsub: bool = True):
        self.use_bgsub = use_bgsub
        self.detector = SkinDetector(rebuild_interval=10, coverage=0.08)
        self.background = FrozenBackground(alpha=0.01, diff_thresh=20, protect_k=31)
        self.classifier = GestureClassifier(stable_frames=3)

        self.hand_prev = None
        self.acc = None
        self.last = None
        self.miss = 0
        self.counts = deque(maxlen=7)

    def reset_background(self, frame=None):
        blurred = cv2.GaussianBlur(frame, (5, 5), 0) if frame is not None else None
        self.background.reset(blurred)
        self.hand_prev = None
        self.last = None
        self.miss = 0
        self.counts.clear()
        self.classifier.reset()
        self.detector.freeze(False)
        if self.acc is not None:
            self.acc[:] = 0

    def step(self, frame: np.ndarray):
        """Process one BGR frame and return (annotated_frame, debug_masks, gesture_state)."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame must be a non-empty BGR image.")
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        if self.acc is None:
            self.acc = np.zeros(frame.shape[:2], np.float32)

        skin, _ = self.detector.process(blurred)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, K_SKIN)

        if self.use_bgsub:
            motion, protected = self.background.apply(blurred, self.hand_prev)
            seed = cv2.dilate(motion, K_SEED)
            seed = cv2.bitwise_or(seed, protected)
            grown = grow_from_seed(skin, seed, MIN_SEED_PX)
        else:
            seed = skin
            grown = skin

        self.acc = MASK_KEEP * self.acc + (1 - MASK_KEEP) * (grown > 0)
        hand_mask = clean_hand_mask((self.acc > 0.5).astype(np.uint8) * 255, join_kernel=K_JOIN)

        contour = largest_contour(hand_mask, min_area=MIN_AREA)
        if contour is not None:
            tips, center, radius = find_fingertips(
                contour, hand_mask,
                smooth_sigma=SMOOTH_SIGMA,
                min_reach=MIN_REACH,
                prominence=PROMINENCE,
                min_distance=max(5, len(contour) // 20),
            )
            self.last = (contour, tips, center, radius)
            self.miss = 0
            self.hand_prev = hand_mask
            self.detector.freeze(True)
        else:
            self.miss += 1
            if self.miss > HOLD_FRAMES:
                self.last = None
                self.hand_prev = None
                self.detector.freeze(False)

        out = frame.copy()
        if contour is not None:
            self.counts.append(len(tips))
            state = self.classifier.update(contour, tips, center, frame.shape)
        else:
            self.counts.append(0)
            state = self.classifier.update(None, None, None, frame.shape)

        if self.last is not None:
            draw_contour, draw_tips, draw_center, draw_radius = self.last
            cv2.drawContours(out, [draw_contour], -1, (0, 255, 0), 2)
            cv2.circle(out, draw_center, int(draw_radius), (255, 255, 0), 1)
            for x, y in draw_tips:
                cv2.circle(out, (int(x), int(y)), 6, (0, 0, 255), -1)

        median_fingers = int(np.median(self.counts)) if self.counts else 0
        label = f"fingers: {median_fingers} | {state.gesture}"
        if state.swipe:
            label += f" | swipe: {state.swipe}"
        cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        return out, {"skin": skin, "seed": seed, "hand_mask": hand_mask}, state


def run_image(image_path: str, show_gui: bool = True):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    pipeline = HandPipeline(use_bgsub=False)
    # Run several passes so temporal averaging & debounce settle on a static image
    for _ in range(5):
        out, masks, state = pipeline.step(frame)

    print(f"{image_path}: gesture={state.gesture}, fingers={state.finger_count}, pointer={state.pointer}")
    if show_gui:
        cv2.imshow("frame", out)
        cv2.imshow("skin", masks["skin"])
        cv2.imshow("hand_mask", masks["hand_mask"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

    pipeline = HandPipeline(use_bgsub=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        out, masks, _ = pipeline.step(frame)

        cv2.imshow("frame", out)
        cv2.imshow("skin", masks["skin"])
        cv2.imshow("seed", masks["seed"])
        cv2.imshow("hand_mask", masks["hand_mask"])

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            pipeline.reset_background(frame)

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="CV hand & gesture interaction pipeline")
    parser.add_argument("--image", help="Run offline on a single image instead of webcam")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV display windows")
    args = parser.parse_args()

    if args.image:
        run_image(args.image, show_gui=not args.no_gui)
    else:
        run_webcam()


if __name__ == "__main__":
    main()
