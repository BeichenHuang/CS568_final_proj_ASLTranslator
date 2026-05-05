import cv2
import csv
import os
import time

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
except AttributeError:
    try:
        from mediapipe.python.solutions import drawing_utils as mp_draw
        from mediapipe.python.solutions import hands as mp_hands
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            'The installed mediapipe package does not include the legacy Hands API. '
            'Reinstall it with: python -m pip uninstall -y mediapipe && '
            'python -m pip install mediapipe==0.10.14'
        ) from exc

SAVE_PATH    = './data/keypoints.csv'
SAMPLE_RATE  = 3  
RIGHT_HAND_LABELS = set('ABCDEFGHIKLMNOPQRSTUVWXY4')
LEFT_HAND_KEY_MAP = {
    ord(' '): ' ',
    8: 'DELETE',
    10: 'ENTER',
    13: 'ENTER',
    127: 'DELETE',
}
BOTH_HAND_KEY_MAP = {ord('0'): '0'}

hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

HEADER = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ('x', 'y', 'z')]

def normalize(landmarks):
    wrist = landmarks[0]
    base  = landmarks[9]
    scale = ((base.x - wrist.x)**2 + (base.y - wrist.y)**2) ** 0.5
    scale = scale if scale > 1e-6 else 1.0
    row = []
    for lm in landmarks:
        row.extend([(lm.x - wrist.x) / scale, (lm.y - wrist.y) / scale, lm.z / scale])
    return row

def display_label(label):
    return 'SPACE' if label == ' ' else label

def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    file_exists = os.path.exists(SAVE_PATH)
    csvfile = open(SAVE_PATH, 'a', newline='')
    writer  = csv.writer(csvfile)
    if not file_exists:
        writer.writerow(HEADER)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('[Error] Can not open Webcam')
        return

    print("Loading initial weights.")
    for _ in range(10):
        cap.read()
        time.sleep(0.01)

    print('[Sampling Stating..]')
    print(' - Press (A-Y, 4) to sample right-hand signs')
    print(' - Press Space to sample left-hand SPACE')
    print(' - Press Backspace/Delete to sample left-hand DELETE')
    print(' - Press Enter/Return to sample left-hand ENTER')
    print(' - Press 0 to sample hidden two-hand LOVE label')
    print(' - Press Esc to stop sampling')

    counts = {}
    frame_count = 0
    active_label = None
    active_hand = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb)
        
        is_saving = False
        selected_lms = None
        selected_hand = None
        detected_hands = {}
        if results.multi_hand_landmarks:
            handedness_list = results.multi_handedness or []
            for i, lms in enumerate(results.multi_hand_landmarks):
                hand_label = None
                if i < len(handedness_list):
                    hand_label = handedness_list[i].classification[0].label
                if hand_label:
                    detected_hands[hand_label] = lms
                mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)

                if hand_label:
                    xs = [lm.x * w for lm in lms.landmark]
                    ys = [lm.y * h for lm in lms.landmark]
                    cv2.putText(frame, hand_label, (int(min(xs)), int(min(ys)) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                if active_hand and hand_label == active_hand:
                    selected_lms = lms
                    selected_hand = hand_label

            if active_hand == 'Both' and {'Left', 'Right'} <= set(detected_hands):
                selected_lms = detected_hands['Right']
                selected_hand = 'Both'

            if active_label and selected_lms and frame_count % SAMPLE_RATE == 0:
                row = normalize(selected_lms.landmark)
                writer.writerow([active_label] + row)
                counts[active_label] = counts.get(active_label, 0) + 1
                is_saving = True

        frame_count += 1
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            active_label = None
            active_hand = None
        elif key in BOTH_HAND_KEY_MAP:
            active_label = BOTH_HAND_KEY_MAP[key]
            active_hand = 'Both'
        elif key in LEFT_HAND_KEY_MAP:
            active_label = LEFT_HAND_KEY_MAP[key]
            active_hand = 'Left'
        elif 0 <= key <= 127:
            label = chr(key).upper()
            if label in RIGHT_HAND_LABELS:
                active_label = label
                active_hand = 'Right'

        if active_label:
            hand_status = selected_hand or f'waiting for {active_hand}'
            status = f'RECORDING: {display_label(active_label)} ({hand_status})'
        else:
            status = 'IDLE (Press a key to start)'
        color  = (0, 255, 0) if is_saving else (0, 165, 255)
        
        cv2.putText(frame, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4)
        cv2.putText(frame, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.putText(frame, f'Total samples: {sum(counts.values())}', (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        y_offset = 30
        for ch in sorted(counts.keys()):
            cv2.putText(frame, f'{display_label(ch)}: {counts[ch]}', (w - 140, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_offset += 20

        cv2.imshow('MediaPipe Collector', frame)

    csvfile.close()
    cap.release()
    cv2.destroyAllWindows()
    for _ in range(5): cv2.waitKey(1)
    hands.close()
    print('\n[Done] Data saved to:', SAVE_PATH)

if __name__ == '__main__':
    main()
