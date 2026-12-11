
import cv2

from Src.hand_landmark import MediaPipeHandTracker


def draw_hand(frame, hand):
    """Draw hand landmarks and connections."""

    height, width = frame.shape[:2]

    # Convert normalized coordinates to pixel coordinates.
    points = [
        (int(x * width), int(y * height))
        for x, y, _ in hand.points
    ]

    # MediaPipe hand connections.
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    # Draw connections.
    for start, end in connections:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw landmarks.
    for i, point in enumerate(points):

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )

        cv2.circle(
            frame,
            point,
            2,
            (255, 255, 255),
            -1
        )

    # Display information.
    cv2.putText(
        frame,
        f"Hand: {hand.handedness}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {hand.score:.2f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Draw bounding box.
    x, y, w, h = hand.bbox(pad=0.02)

    x1 = max(0, int(x * width))
    y1 = max(0, int(y * height))
    x2 = min(width - 1, int((x + w) * width))
    y2 = min(height - 1, int((y + h) * height))

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    return frame


def main():

    tracker = MediaPipeHandTracker()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    try:

        tracker.prepare()

        print("Hand tracking started. Press Q to exit.")

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Failed to capture frame.")
                break

            # Mirror webcam feed.
            frame = cv2.flip(frame, 1)

            # Process frame.
            hand = tracker.process(frame)

            if hand is not None:

                frame = draw_hand(frame, hand)

            else:

                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("MediaPipe Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"Error: {e}")

    finally:

        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
