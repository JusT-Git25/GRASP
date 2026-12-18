import cv2
import numpy as np
from collections import deque
from skinDetect import SkinDetector
from hand_utils import (
    elliptical_kernel,
    clean_hand_mask,
    largest_contour,
    find_fingertips,
)

# ---------------- parameters ----------------
SEED_DILATE = 3
SKIN_CLOSE = 3
JOIN_K = 5
MIN_AREA = 600    # ignore blobs smaller than this

SMOOTH_SIGMA = 3     # smoothing of the distance signal
MIN_REACH = 1.5      # a tip must be this many palm radii from the palm center
PROMINENCE = 0.4     # and stick out this many palm radii above its valleys

K_SEED = elliptical_kernel(SEED_DILATE)
K_SKIN = elliptical_kernel(SKIN_CLOSE)
K_JOIN = elliptical_kernel(JOIN_K)


# ---------------- main loop ----------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # V4L2 manual mode

    detector = SkinDetector(rebuild_interval=10, coverage=0.08)
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=5, detectShadows=False)
    recent_counts = deque(maxlen=7)             # median of last 7 frames

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)

        # two cues: skin color (shape) and motion (which blob is the hand)
        skin, _ = detector.process(blurred)
        motion = back_sub.apply(blurred, learningRate=-1)
        seed = cv2.dilate(cv2.medianBlur(motion, 5), K_SEED)

        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, K_SKIN)
        combined = cv2.bitwise_and(skin, seed)
        hand_mask = clean_hand_mask(combined, join_kernel=K_JOIN, blur_k=3)

        # find the hand and its fingertips
        out = frame.copy()
        contour = largest_contour(hand_mask, min_area=MIN_AREA)
        if contour is not None:
            tips, center, radius = find_fingertips(
                contour, hand_mask,
                smooth_sigma=SMOOTH_SIGMA,
                min_reach=MIN_REACH,
                prominence=PROMINENCE,
            )
            recent_counts.append(len(tips))

            cv2.drawContours(out, [contour], -1, (0, 255, 0), 2)
            cv2.circle(out, center, int(radius), (255, 255, 0), 1)   # palm circle
            for x, y in tips:
                cv2.circle(out, (int(x), int(y)), 6, (0, 0, 255), -1)
        else:
            recent_counts.append(0)

        cv2.putText(out, f"fingers: {int(np.median(recent_counts))}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("frame", out)
        cv2.imshow("skin", skin)
        cv2.imshow("seed (motion)", seed)
        cv2.imshow("hand_mask", hand_mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()