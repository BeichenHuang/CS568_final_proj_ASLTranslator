import csv
import json
import os
import pickle
import re
import shutil
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

LEGACY_DATA_PATH = Path('./data/keypoints.csv')
LEGACY_MODEL_PATH = Path('./checkpoint/svm_keypoints.pkl')
DATA_ROOT = Path('./data')
CHECKPOINT_ROOT = Path('./checkpoint')
OLD_PROFILE_ROOT = Path('./profiles')
CONF_THRESHOLD = 0.6
STABLE_FRAMES = 30
SAMPLE_RATE = 3
ACTION_LABELS = {'DELETE', 'ENTER'}
LOVE_LABEL = '0'
LOVE_TEXT = 'Love u Joy 💗'
RIGHT_HAND_LABELS = set('ABCDEFGHIKLMNOPQRSTUVWXY4')
LEFT_HAND_LABELS = {' ', 'DELETE', 'ENTER'}
LABEL_HANDS = {label: 'Right' for label in RIGHT_HAND_LABELS}
LABEL_HANDS.update({label: 'Left' for label in LEFT_HAND_LABELS})
COLLECT_LABELS = list('ABCDEFGHIKLMNOPQRSTUVWXY') + ['4', ' ', 'DELETE', 'ENTER']
HOST = '127.0.0.1'
PORT = 8000
HEADER = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ('x', 'y', 'z')]


def normalize(landmarks):
    wrist = landmarks[0]
    base = landmarks[9]
    scale = ((base.x - wrist.x) ** 2 + (base.y - wrist.y) ** 2) ** 0.5
    scale = scale if scale > 1e-6 else 1.0
    row = []
    for lm in landmarks:
        row.extend([(lm.x - wrist.x) / scale, (lm.y - wrist.y) / scale, lm.z / scale])
    return row


def display_prediction(char):
    if char == LOVE_LABEL:
        return LOVE_TEXT
    return 'SPACE' if char == ' ' else str(char)


def safe_profile_name(name):
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', (name or '').strip())
    name = name.strip('_')
    return name or 'default'


def train_model(data_path, model_path):
    df = pd.read_csv(data_path)
    if df.empty or 'label' not in df.columns:
        raise ValueError('No training data found')

    X = df.drop('label', axis=1).values.astype(np.float32)
    y = df['label'].values
    classes = sorted(set(y), key=lambda item: display_prediction(item))
    if len(classes) < 2:
        raise ValueError('Need at least 2 labels before training')

    counts = df['label'].value_counts()
    can_split = len(df) >= 10 and counts.min() >= 2
    scaler = StandardScaler()

    if can_split:
        test_size = max(len(classes), int(len(df) * 0.2))
        test_size = min(test_size, len(df) - len(classes))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    else:
        X_train, y_train = X, y
        X_train = scaler.fit_transform(X_train)
        X_test = y_test = None

    clf = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    clf.fit(X_train, y_train)

    accuracy = None
    if X_test is not None:
        y_pred = clf.predict(X_test)
        accuracy = float(accuracy_score(y_test, y_pred))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump({'clf': clf, 'scaler': scaler}, f)

    return {
        'samples': int(len(df)),
        'classes': [display_prediction(ch) for ch in classes],
        'accuracy': accuracy,
    }


class SignLanguageDemo:
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError('Can not open camera')

        self.lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.mode = 'translate'
        self.profile_name = 'default'
        self.clf = None
        self.scaler = None
        self.current_word = ''
        self.word_history = []
        self.messages = []
        self.last_char = None
        self.stable_count = 0
        self.space_done = False
        self.action_done = False
        self.prediction = '?'
        self.confidence = 0.0
        self.status = 'Waiting for hand'
        self.collect_label = None
        self.collect_hand = None
        self.collect_counts = {}
        self.frame_count = 0
        self.training = False
        self.training_status = 'Idle'
        self.training_result = None
        self.started_at = time.time()

        self._ensure_default_profile()
        self.set_profile('default')

        for _ in range(15):
            self.cap.read()
            time.sleep(0.01)

    def _ensure_default_profile(self):
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
        if not LEGACY_DATA_PATH.exists():
            self._ensure_csv(LEGACY_DATA_PATH)
        self._migrate_old_profiles()

    def _migrate_old_profiles(self):
        if not OLD_PROFILE_ROOT.exists():
            return
        for profile_dir in OLD_PROFILE_ROOT.iterdir():
            if not profile_dir.is_dir():
                continue
            name = safe_profile_name(profile_dir.name)
            if name == 'default':
                continue
            old_data = profile_dir / 'keypoints.csv'
            old_model = profile_dir / 'svm_keypoints.pkl'
            new_data = DATA_ROOT / f'{name}_keypoints.csv'
            new_model = CHECKPOINT_ROOT / f'{name}_svm_keypoints.pkl'
            if old_data.exists() and not new_data.exists():
                shutil.copy2(old_data, new_data)
            if old_model.exists() and not new_model.exists():
                shutil.copy2(old_model, new_model)

    def _data_path(self):
        if self.profile_name == 'default':
            return LEGACY_DATA_PATH
        return DATA_ROOT / f'{self.profile_name}_keypoints.csv'

    def _model_path(self):
        if self.profile_name == 'default':
            return LEGACY_MODEL_PATH
        return CHECKPOINT_ROOT / f'{self.profile_name}_svm_keypoints.pkl'

    def profiles(self):
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
        names = {'default'}
        for path in DATA_ROOT.glob('*_keypoints.csv'):
            if path.name != 'keypoints.csv':
                names.add(path.name[:-len('_keypoints.csv')])
        for path in CHECKPOINT_ROOT.glob('*_svm_keypoints.pkl'):
            if path.name != 'svm_keypoints.pkl':
                names.add(path.name[:-len('_svm_keypoints.pkl')])
        return sorted(names)

    def _ensure_csv(self, data_path):
        data_path.parent.mkdir(parents=True, exist_ok=True)
        if not data_path.exists():
            with open(data_path, 'w', newline='') as csvfile:
                csv.writer(csvfile).writerow(HEADER)

    def _reset_text_locked(self):
        self.current_word = ''
        self.word_history = []
        self.messages = []
        self.last_char = None
        self.stable_count = 0
        self.space_done = False
        self.action_done = False
        self.prediction = '?'
        self.confidence = 0.0

    def set_profile(self, name):
        name = safe_profile_name(name)
        data_path = LEGACY_DATA_PATH if name == 'default' else DATA_ROOT / f'{name}_keypoints.csv'
        self._ensure_csv(data_path)
        with self.lock:
            self.profile_name = name
            self.mode = 'translate'
            self.collect_label = None
            self.collect_hand = None
            self._reset_text_locked()
            self.collect_counts = self._read_counts(data_path)
            self.training_status = 'Idle'
            self.training_result = None
        self._load_model()
        return name

    def _read_counts(self, data_path):
        if not data_path.exists():
            return {}
        counts = {}
        with open(data_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row.get('label')
                if label is not None:
                    counts[label] = counts.get(label, 0) + 1
        return counts

    def _load_model(self):
        model_path = self._model_path()
        with self.model_lock:
            if not model_path.exists():
                self.clf = None
                self.scaler = None
                with self.lock:
                    self.status = 'No model for this profile'
                return False
            with open(model_path, 'rb') as f:
                bundle = pickle.load(f)
            self.clf = bundle['clf']
            self.scaler = bundle['scaler']
        with self.lock:
            self.status = f'Model loaded for {self.profile_name}'
        return True

    def set_mode(self, mode):
        mode = 'collect' if mode == 'collect' else 'translate'
        with self.lock:
            self.mode = mode
            self.collect_label = None
            self.collect_hand = None
            self.stable_count = 0
            self.status = 'Collect mode' if mode == 'collect' else 'Translate mode'

    def start_collection(self, label):
        label = ' ' if label == 'SPACE' else label
        if label not in LABEL_HANDS:
            raise ValueError('Unknown label')
        with self.lock:
            self.mode = 'collect'
            self.collect_label = label
            self.collect_hand = LABEL_HANDS[label]
            self.status = f'Collecting {display_prediction(label)} with {self.collect_hand} hand'

    def stop_collection(self, train=True):
        with self.lock:
            self.collect_label = None
            self.collect_hand = None
            self.status = 'Collection stopped'
        if train:
            self.train_async()

    def train_async(self):
        with self.lock:
            if self.training:
                return
            self.training = True
            self.training_status = 'Training...'
            self.training_result = None
            profile_name = self.profile_name
            data_path = self._data_path()
            model_path = self._model_path()

        def run():
            try:
                result = train_model(data_path, model_path)
                with self.lock:
                    still_active = self.profile_name == profile_name
                    self.training_result = result
                    acc_text = ''
                    if result['accuracy'] is not None:
                        acc_text = f" | acc {result['accuracy']:.1%}"
                    self.training_status = f"Trained {result['samples']} samples{acc_text}"
                    self.collect_counts = self._read_counts(data_path)
                if still_active:
                    self._load_model()
            except Exception as exc:
                with self.lock:
                    self.training_status = f'Training failed: {exc}'
            finally:
                with self.lock:
                    self.training = False

        threading.Thread(target=run, daemon=True).start()

    def backspace(self):
        with self.lock:
            self._backspace_locked()

    def clear_text(self):
        with self.lock:
            self.current_word = ''
            self.word_history = []
            self.messages = []
            self.last_char = None
            self.stable_count = 0
            self.space_done = False
            self.action_done = False

    def submit_text(self):
        with self.lock:
            sentence = self._submit_text_locked()
        if sentence:
            self.speak(sentence)

    def _backspace_locked(self, reset_detection=True):
        if self.current_word:
            self.current_word = self.current_word[:-1]
        elif self.word_history:
            self.current_word = self.word_history.pop()[:-1]
        if reset_detection:
            self.last_char = None
            self.stable_count = 0
            self.space_done = False
            self.action_done = False

    def _submit_text_locked(self, reset_detection=True):
        sentence_parts = self.word_history + ([self.current_word] if self.current_word else [])
        sentence = ' '.join(sentence_parts).strip()
        if sentence:
            self.messages.append(sentence)
        self.current_word = ''
        self.word_history = []
        if reset_detection:
            self.last_char = None
            self.stable_count = 0
            self.space_done = False
            self.action_done = False
        return sentence

    def speak(self, sentence):
        if not shutil.which('say'):
            return

        def run_speech():
            try:
                subprocess.run(['say', sentence], check=False)
            except OSError:
                pass

        threading.Thread(target=run_speech, daemon=True).start()

    def snapshot(self):
        with self.lock:
            words = self.word_history.copy()
            current_word = self.current_word
            messages = self.messages.copy()
            prediction = self.prediction
            confidence = self.confidence
            stable_count = self.stable_count
            status = self.status
            mode = self.mode
            profile_name = self.profile_name
            collect_label = self.collect_label
            collect_hand = self.collect_hand
            collect_counts = self.collect_counts.copy()
            training = self.training
            training_status = self.training_status
            training_result = self.training_result

        with self.model_lock:
            has_model = self.clf is not None and self.scaler is not None
            classes = [display_prediction(ch) for ch in self.clf.classes_] if self.clf is not None else []

        sentence_parts = words + ([current_word] if current_word else [])
        return {
            'profile': profile_name,
            'profiles': self.profiles(),
            'mode': mode,
            'hasModel': has_model,
            'currentWord': current_word,
            'history': words,
            'messages': messages,
            'sentence': ' '.join(sentence_parts),
            'prediction': display_prediction(prediction),
            'confidence': round(confidence, 3),
            'stableFrames': stable_count,
            'stableTarget': STABLE_FRAMES,
            'status': status,
            'classes': classes,
            'collectLabel': display_prediction(collect_label) if collect_label else None,
            'collectHand': collect_hand,
            'collectCounts': {
                display_prediction(k): v
                for k, v in collect_counts.items()
                if k != LOVE_LABEL
            },
            'training': training,
            'trainingStatus': training_status,
            'trainingResult': training_result,
        }

    def _handle_prediction(self, char, conf):
        sentence_to_speak = ''
        with self.lock:
            self.prediction = char
            self.confidence = float(conf)

            if char == ' ':
                self.action_done = False
                if not self.space_done and self.current_word:
                    self.word_history.append(self.current_word)
                    self.current_word = ''
                    self.last_char = None
                    self.stable_count = 0
                self.space_done = True
                self.status = 'Space detected'
            elif char in ACTION_LABELS:
                self.space_done = False
                self.status = f'Hold {char}'
                if char == self.last_char:
                    self.stable_count += 1
                    if self.stable_count >= STABLE_FRAMES and not self.action_done:
                        if char == 'DELETE':
                            self._backspace_locked(reset_detection=False)
                            self.status = 'Deleted character'
                        elif char == 'ENTER':
                            sentence_to_speak = self._submit_text_locked(reset_detection=False)
                            self.status = 'Sent text' if sentence_to_speak else 'Nothing to send'
                        self.action_done = True
                else:
                    self.last_char = char
                    self.stable_count = 0
                    self.action_done = False
            elif char == LOVE_LABEL:
                self.space_done = False
                self.status = f'Hold {LOVE_TEXT}'
                if char == self.last_char:
                    self.stable_count += 1
                    if self.stable_count >= STABLE_FRAMES and not self.action_done:
                        self.messages.append(LOVE_TEXT)
                        self.current_word = ''
                        self.word_history = []
                        self.status = LOVE_TEXT
                        sentence_to_speak = LOVE_TEXT
                        self.action_done = True
                else:
                    self.last_char = char
                    self.stable_count = 0
                    self.action_done = False
            elif char != '?':
                self.space_done = False
                self.action_done = False
                self.status = f'Hold {char}'
                if char == self.last_char:
                    self.stable_count += 1
                    if self.stable_count == STABLE_FRAMES:
                        self.current_word += char
                        self.status = f'Added {char}'
                else:
                    self.last_char = char
                    self.stable_count = 0
            else:
                self.space_done = False
                self.action_done = False
                self.stable_count = 0
                self.status = 'Low confidence'
        if sentence_to_speak:
            self.speak(sentence_to_speak)

    def _reset_hand_state(self):
        with self.lock:
            self.stable_count = 0
            self.space_done = False
            self.action_done = False
            self.prediction = '?'
            self.confidence = 0.0
            if self.mode == 'collect' and self.collect_label:
                self.status = f'Waiting for {self.collect_hand} hand'
            elif self.mode == 'translate':
                self.status = 'Waiting for hand'

    def _append_sample(self, label, landmarks):
        data_path = self._data_path()
        data_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = data_path.exists()
        with open(data_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(HEADER)
            writer.writerow([label] + normalize(landmarks))
        with self.lock:
            self.collect_counts[label] = self.collect_counts.get(label, 0) + 1

    def _process_collect(self, frame, results, w, h):
        is_saving = False
        with self.lock:
            collect_label = self.collect_label
            collect_hand = self.collect_hand

        selected_lms = None
        selected_hand = None
        handedness_list = results.multi_handedness or []
        for i, lms in enumerate(results.multi_hand_landmarks):
            hand_label = None
            if i < len(handedness_list):
                hand_label = handedness_list[i].classification[0].label
            mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)

            xs = [lm.x * w for lm in lms.landmark]
            ys = [lm.y * h for lm in lms.landmark]
            if hand_label:
                cv2.putText(frame, hand_label, (int(min(xs)), max(24, int(min(ys)) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            if collect_hand and hand_label == collect_hand:
                selected_lms = lms
                selected_hand = hand_label

        if collect_label and selected_lms and self.frame_count % SAMPLE_RATE == 0:
            self._append_sample(collect_label, selected_lms.landmark)
            is_saving = True

        with self.lock:
            if collect_label:
                seen = selected_hand or f'waiting for {collect_hand}'
                self.status = f'Collecting {display_prediction(collect_label)} ({seen})'
            else:
                self.status = 'Pick a label to collect'
        return is_saving

    def _process_translate(self, frame, results, w, h):
        with self.model_lock:
            clf = self.clf
            scaler = self.scaler
        if clf is None or scaler is None:
            with self.lock:
                self.status = 'Train or select a profile model first'
            for lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)
            return

        best = None
        love_candidate = None
        for lms in results.multi_hand_landmarks:
            row = normalize(lms.landmark)
            x_input = scaler.transform([row])
            probs = clf.predict_proba(x_input)[0]
            idx = probs.argmax()
            conf = probs[idx]
            predicted = clf.classes_[idx] if conf >= CONF_THRESHOLD else '?'
            if predicted == LOVE_LABEL and len(results.multi_hand_landmarks) >= 2:
                candidate = {'lms': lms, 'conf': conf, 'char': predicted}
                if love_candidate is None or conf > love_candidate['conf']:
                    love_candidate = candidate
            if best is None or conf > best['conf']:
                best = {
                    'lms': lms,
                    'conf': conf,
                    'char': predicted,
                }

        if love_candidate is not None:
            best = love_candidate

        lms = best['lms']
        conf = best['conf']
        char = best['char']
        self._handle_prediction(char, conf)

        xs = [lm.x * w for lm in lms.landmark]
        ys = [lm.y * h for lm in lms.landmark]
        x1, y1 = max(0, int(min(xs)) - 22), max(0, int(min(ys)) - 22)
        x2, y2 = min(w, int(max(xs)) + 22), min(h, int(max(ys)) + 22)

        color = (56, 214, 132) if conf >= CONF_THRESHOLD else (54, 111, 240)
        if char == ' ':
            color = (255, 190, 72)
        elif char in ACTION_LABELS:
            color = (168, 85, 247)
        elif char == LOVE_LABEL:
            color = (236, 72, 153)

        for detected_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, detected_lms, mp_hands.HAND_CONNECTIONS)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f'{display_prediction(char)}  {conf:.0%}'
        cv2.putText(frame, label, (x1, max(34, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (8, 12, 20), 5)
        cv2.putText(frame, label, (x1, max(34, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2)

    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.frame_count += 1

        try:
            results = self.hands.process(rgb)
            if not results.multi_hand_landmarks:
                self._reset_hand_state()
                return self._draw_panel(frame)

            with self.lock:
                mode = self.mode

            if mode == 'collect':
                self._process_collect(frame, results, w, h)
            else:
                self._process_translate(frame, results, w, h)
        except Exception:
            with self.lock:
                self.status = 'Inference error'
            cv2.putText(frame, 'Inference Error', (24, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return self._draw_panel(frame)

    def _draw_panel(self, frame):
        state = self.snapshot()
        current = state['currentWord'] or '...'
        progress = min(1.0, state['stableFrames'] / max(1, state['stableTarget']))

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 112), (10, 14, 22), -1)
        cv2.putText(frame, f"Profile: {state['profile']} | Mode: {state['mode']}", (22, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        if state['mode'] == 'collect' and state['collectLabel']:
            recording = f"Recording: {state['collectLabel']} ({state['collectHand']} hand)"
        elif state['mode'] == 'collect':
            recording = 'Recording: press a key'
        else:
            recording = f"Word: {current}_"
        cv2.putText(frame, recording, (22, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        if state['mode'] == 'translate':
            cv2.rectangle(frame, (22, 76), (222, 84), (45, 53, 67), -1)
            cv2.rectangle(frame, (22, 76), (22 + int(200 * progress), 84), (56, 214, 132), -1)
        return frame

    def frames(self):
        while True:
            with self.frame_lock:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.03)
                    continue

                frame = self.process_frame(frame)
            ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
            )

    def close(self):
        self.cap.release()
        self.hands.close()


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sign Reader</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #111827;
      --muted: #667085;
      --line: #d9e1ea;
      --panel: #ffffff;
      --soft: #f3f7fb;
      --green: #18a76d;
      --blue: #2563eb;
      --purple: #7c3aed;
      --amber: #d18616;
      --danger: #dc2626;
      --shadow: 0 18px 48px rgba(25, 39, 61, 0.14);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(24, 167, 109, 0.07)),
        #f8fafc;
    }

    .app {
      width: min(1500px, 100%);
      min-height: 100vh;
      margin: 0 auto;
      padding: 24px;
      display: grid;
      grid-template-rows: auto 1fr;
      gap: 16px;
    }

    header {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) auto;
      gap: 16px;
      align-items: end;
    }

    h1 {
      margin: 0;
      font-size: clamp(28px, 4vw, 46px);
      line-height: 1;
      letter-spacing: 0;
    }

    .subtitle {
      margin: 8px 0 0;
      color: var(--muted);
      font-size: 15px;
    }

    .profile-bar {
      display: grid;
      grid-template-columns: 170px 150px auto auto;
      gap: 8px;
      align-items: center;
    }

    select,
    input {
      height: 38px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--ink);
      padding: 0 10px;
      font: inherit;
      min-width: 0;
    }

    main {
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(390px, 0.75fr);
      gap: 16px;
      min-height: 0;
    }

    .video-shell,
    .side {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .video-shell {
      display: grid;
      grid-template-rows: auto 1fr;
      min-height: 520px;
    }

    .toolbar,
    .panel-head {
      min-height: 56px;
      padding: 12px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }

    .toolbar strong,
    .panel-head h2 {
      font-size: 15px;
      margin: 0;
    }

    .metric,
    .muted {
      color: var(--muted);
      font-size: 13px;
    }

    .video-frame {
      min-height: 0;
      background: #0b1220;
    }

    .video-frame img {
      width: 100%;
      height: 100%;
      min-height: 440px;
      object-fit: cover;
      display: block;
    }

    .side {
      display: grid;
      grid-template-rows: auto auto 1fr auto;
      min-height: 520px;
    }

    .mode-tabs,
    .actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    button {
      height: 38px;
      min-width: 38px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--ink);
      font: inherit;
      cursor: pointer;
    }

    button:hover { border-color: #aab7c6; background: var(--soft); }
    button.active { border-color: var(--blue); background: #eaf1ff; color: #1749a6; }
    button.primary { border-color: var(--blue); background: var(--blue); color: #fff; }
    button.danger { border-color: #fecaca; color: var(--danger); }

    .status {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 9px 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: #344054;
      min-width: 260px;
    }

    .dot {
      width: 10px;
      height: 10px;
      border-radius: 999px;
      background: var(--green);
      box-shadow: 0 0 0 5px rgba(24, 167, 109, 0.14);
      flex: none;
    }

    .prediction,
    .collect-panel {
      padding: 14px;
      display: grid;
      gap: 12px;
      border-bottom: 1px solid var(--line);
      background: #fbfdff;
    }

    .prediction {
      grid-template-columns: 1fr 1fr;
    }

    .tile {
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
    }

    .label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }

    .value {
      font-size: 24px;
      font-weight: 760;
      line-height: 1.1;
    }

    .content {
      padding: 16px;
      display: grid;
      gap: 14px;
      min-height: 0;
    }

    .chat-log {
      min-height: 180px;
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--soft);
      overflow: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .empty-chat {
      margin: auto;
      color: var(--muted);
      font-size: 14px;
      text-align: center;
    }

    .message {
      max-width: 86%;
      align-self: flex-end;
      padding: 12px 14px;
      border-radius: 8px 8px 2px 8px;
      background: #2563eb;
      color: #fff;
      line-height: 1.35;
      overflow-wrap: anywhere;
      box-shadow: 0 10px 24px rgba(37, 99, 235, 0.18);
    }

    .composer,
    .counts {
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      display: grid;
      gap: 10px;
    }

    .draft-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
    }

    .draft {
      min-height: 58px;
      font-size: clamp(24px, 3vw, 34px);
      line-height: 1.18;
      overflow-wrap: anywhere;
    }

    .cursor {
      color: var(--blue);
      animation: blink 1s steps(2, start) infinite;
    }

    @keyframes blink { 50% { opacity: 0; } }

    .word-row,
    .count-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      min-height: 32px;
    }

    .chip {
      padding: 7px 10px;
      border-radius: 8px;
      background: #e7f7ef;
      color: #09623f;
      font-weight: 650;
      font-size: 13px;
    }

    .count-chip {
      padding: 6px 8px;
      border-radius: 8px;
      background: #f1f5f9;
      color: #334155;
      font-size: 12px;
      font-weight: 650;
    }

    .footer {
      padding: 14px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
      display: flex;
      justify-content: space-between;
      gap: 12px;
    }

    .bar {
      width: 150px;
      height: 8px;
      border-radius: 999px;
      background: #dce5ee;
      overflow: hidden;
      align-self: center;
      flex: none;
    }

    .bar span {
      display: block;
      width: 0%;
      height: 100%;
      background: var(--green);
      transition: width 120ms linear;
    }

    @media (max-width: 1080px) {
      .app { padding: 16px; }
      header { grid-template-columns: 1fr; align-items: start; }
      .profile-bar { grid-template-columns: 1fr 1fr; }
      main { grid-template-columns: 1fr; }
      .video-frame img { min-height: 330px; }
    }

    @media (max-width: 560px) {
      .prediction { grid-template-columns: 1fr; }
      .profile-bar { grid-template-columns: 1fr; }
      .footer { flex-direction: column; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div>
        <h1>Sign Reader</h1>
        <p class="subtitle">Select a profile, collect personal sign data, train, then translate with that profile model.</p>
      </div>
      <div class="profile-bar">
        <select id="profileSelect" aria-label="Profile"></select>
        <button id="useProfile" class="primary">Use Profile</button>
        <input id="newProfile" placeholder="New profile name" aria-label="New profile name">
        <button id="createProfile">Create</button>
      </div>
    </header>

    <main>
      <section class="video-shell" aria-label="Video input">
        <div class="toolbar">
          <strong>Video Input</strong>
          <div class="mode-tabs">
            <button id="translateMode" class="active">Translate</button>
            <button id="collectMode">Collect Data</button>
          </div>
          <span class="metric" id="stableText">0 / 30 frames</span>
        </div>
        <div class="video-frame">
          <img src="/video_feed" alt="Camera video stream">
        </div>
      </section>

      <section class="side" aria-label="Controls and output">
        <div class="panel-head">
          <h2 id="panelTitle">Conversation</h2>
          <div class="actions">
            <button id="submit" title="Send current text" aria-label="Send current text">↵</button>
            <button id="backspace" title="Delete previous character" aria-label="Delete previous character">⌫</button>
            <button id="clear" title="Clear conversation" aria-label="Clear conversation">×</button>
          </div>
        </div>

        <div class="prediction">
          <div class="tile">
            <span class="label">Current Sign</span>
            <span class="value" id="prediction">?</span>
          </div>
          <div class="tile">
            <span class="label">Confidence</span>
            <span class="value" id="confidence">0%</span>
          </div>
        </div>

        <div class="collect-panel" id="collectPanel">
          <div class="status"><span class="dot"></span><span id="status">Loading camera</span></div>
          <div class="muted" id="modelStatus">Model status</div>
          <div class="tile" id="collectInputTile">
            <span class="label">Collect Input</span>
            <span class="value" id="collectInput">Press a key</span>
          </div>
          <div class="counts" id="collectCountsPanel">
            <span class="label">Collected Data</span>
            <div class="count-row" id="counts"></div>
          </div>
          <div class="actions">
            <button id="stopCollect" class="danger">Stop + Train</button>
            <button id="trainNow">Train Current Profile</button>
          </div>
        </div>

        <div class="content">
          <div class="chat-log" id="messages">
            <div class="empty-chat">Press Enter to send the current text.</div>
          </div>
          <div class="composer">
            <span class="draft-label">Current Text</span>
            <div class="draft" id="sentence"><span class="cursor">_</span></div>
          </div>
          <div class="word-row" id="history"></div>
        </div>

        <div class="footer">
          <span id="footerText">Collect mode records from the keyboard: letters and 4 use right hand; Space, Enter, and Delete use left hand.</span>
          <div class="bar" aria-hidden="true"><span id="progress"></span></div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    let currentMode = 'translate';
    let lastProfilesKey = '';

    async function post(path, body = null) {
      const options = { method: 'POST' };
      if (body) {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(body);
      }
      await fetch(path, options);
      await refresh();
    }

    function renderWords(words) {
      $('history').innerHTML = '';
      words.slice(-10).forEach((word) => {
        const chip = document.createElement('span');
        chip.className = 'chip';
        chip.textContent = word;
        $('history').appendChild(chip);
      });
    }

    function renderMessages(messages) {
      $('messages').innerHTML = '';
      if (!messages.length) {
        const empty = document.createElement('div');
        empty.className = 'empty-chat';
        empty.textContent = 'Press Enter to send the current text.';
        $('messages').appendChild(empty);
        return;
      }

      messages.forEach((text) => {
        const bubble = document.createElement('div');
        bubble.className = 'message';
        bubble.textContent = text;
        $('messages').appendChild(bubble);
      });
      $('messages').scrollTop = $('messages').scrollHeight;
    }

    function renderProfiles(state) {
      const profilesKey = (state.profiles || []).join('\n');
      if (document.activeElement === $('profileSelect') && profilesKey === lastProfilesKey) return;
      if (profilesKey === lastProfilesKey && $('profileSelect').value === state.profile) return;
      $('profileSelect').innerHTML = '';
      (state.profiles || []).forEach((profile) => {
        const option = document.createElement('option');
        option.value = profile;
        option.textContent = profile;
        if (profile === state.profile) option.selected = true;
        $('profileSelect').appendChild(option);
      });
      lastProfilesKey = profilesKey;
    }

    function renderCounts(counts) {
      $('counts').innerHTML = '';
      Object.entries(counts || {}).sort(([a], [b]) => a.localeCompare(b)).forEach(([label, count]) => {
        const chip = document.createElement('span');
        chip.className = 'count-chip';
        chip.textContent = `${label}: ${count}`;
        $('counts').appendChild(chip);
      });
      if (!$('counts').children.length) {
        const empty = document.createElement('span');
        empty.className = 'muted';
        empty.textContent = 'No samples yet.';
        $('counts').appendChild(empty);
      }
    }

    async function refresh() {
      const res = await fetch('/api/state', { cache: 'no-store' });
      const state = await res.json();
      const sentence = state.sentence || '';
      currentMode = state.mode || 'translate';
      renderProfiles(state);
      $('sentence').innerHTML = '';
      $('sentence').append(document.createTextNode(sentence));
      const cursor = document.createElement('span');
      cursor.className = 'cursor';
      cursor.textContent = '_';
      $('sentence').appendChild(cursor);
      $('prediction').textContent = state.prediction || '?';
      $('confidence').textContent = Math.round((state.confidence || 0) * 100) + '%';
      $('status').textContent = state.status || 'Ready';
      $('stableText').textContent = `${state.stableFrames} / ${state.stableTarget} frames`;
      $('progress').style.width = `${Math.min(100, state.stableFrames / state.stableTarget * 100)}%`;
      $('modelStatus').textContent = `${state.profile} | ${state.hasModel ? 'model ready' : 'no model'} | ${state.trainingStatus}`;
      $('collectInput').textContent = state.collectLabel
        ? `${state.collectLabel} (${state.collectHand} hand)`
        : 'Press a key';
      $('translateMode').classList.toggle('active', state.mode === 'translate');
      $('collectMode').classList.toggle('active', state.mode === 'collect');
      $('panelTitle').textContent = state.mode === 'collect' ? 'Collect Data' : 'Conversation';
      $('collectInputTile').style.display = state.mode === 'collect' ? 'block' : 'none';
      $('collectCountsPanel').style.display = state.mode === 'collect' ? 'grid' : 'none';
      $('stopCollect').disabled = state.training;
      $('trainNow').disabled = state.training;
      renderCounts(state.collectCounts || {});
      renderWords(state.history || []);
      renderMessages(state.messages || []);
    }

    $('submit').addEventListener('click', () => post('/api/submit'));
    $('backspace').addEventListener('click', () => post('/api/backspace'));
    $('clear').addEventListener('click', () => post('/api/clear'));
    $('translateMode').addEventListener('click', () => post('/api/mode', { mode: 'translate' }));
    $('collectMode').addEventListener('click', () => post('/api/mode', { mode: 'collect' }));
    $('stopCollect').addEventListener('click', () => post('/api/collect/stop'));
    $('trainNow').addEventListener('click', () => post('/api/train'));
    $('useProfile').addEventListener('click', () => post('/api/profile', { name: $('profileSelect').value }));
    $('createProfile').addEventListener('click', () => {
      const name = $('newProfile').value.trim();
      if (name) {
        lastProfilesKey = '';
        post('/api/profile', { name });
        $('newProfile').value = '';
      }
    });

    function collectLabelFromKey(event) {
      if (event.key === ' ') return 'SPACE';
      if (event.key === 'Enter') return 'ENTER';
      if (event.key === 'Backspace' || event.key === 'Delete') return 'DELETE';
      if (event.key && event.key.length === 1) {
        const label = event.key.toUpperCase();
        if ('ABCDEFGHIKLMNOPQRSTUVWXY4'.includes(label)) return label;
      }
      return null;
    }

    window.addEventListener('keydown', (event) => {
      if (event.target.tagName === 'INPUT') return;
      if (currentMode === 'collect') {
        const label = collectLabelFromKey(event);
        if (label) {
          event.preventDefault();
          post('/api/collect/start', { label });
        }
        return;
      }
      if (event.key === 'Backspace' || event.key === 'Delete') {
        event.preventDefault();
        post('/api/backspace');
      } else if (event.key === 'Enter') {
        event.preventDefault();
        post('/api/submit');
      }
    });

    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
'''


class DemoRequestHandler(BaseHTTPRequestHandler):
    demo = None

    def log_message(self, format, *args):
        return

    def _send_bytes(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        length = int(self.headers.get('Content-Length', '0') or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode('utf-8') or '{}')

    def _send_json(self, payload, status=HTTPStatus.OK):
        self._send_bytes(json.dumps(payload).encode('utf-8'), 'application/json; charset=utf-8', status)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            self._send_bytes(HTML.encode('utf-8'), 'text/html; charset=utf-8')
        elif path == '/api/state':
            self._send_json(self.demo.snapshot())
        elif path == '/video_feed':
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                for frame in self.demo.frames():
                    self.wfile.write(frame)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send_bytes(b'Not found', 'text/plain; charset=utf-8', HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._json_body()
            if path == '/api/backspace':
                self.demo.backspace()
            elif path == '/api/submit':
                self.demo.submit_text()
            elif path == '/api/clear':
                self.demo.clear_text()
            elif path == '/api/profile':
                self.demo.set_profile(body.get('name', 'default'))
            elif path == '/api/mode':
                self.demo.set_mode(body.get('mode', 'translate'))
            elif path == '/api/collect/start':
                self.demo.start_collection(body.get('label'))
            elif path == '/api/collect/stop':
                self.demo.stop_collection(train=True)
            elif path == '/api/train':
                self.demo.train_async()
            else:
                self._send_bytes(b'Not found', 'text/plain; charset=utf-8', HTTPStatus.NOT_FOUND)
                return
            self._send_json({'ok': True})
        except Exception as exc:
            self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)


def main():
    try:
        demo = SignLanguageDemo()
    except Exception as exc:
        print(f'[Error] {exc}')
        return

    DemoRequestHandler.demo = demo
    server = ThreadingHTTPServer((HOST, PORT), DemoRequestHandler)
    state = demo.snapshot()
    print(f"[Profile] {state['profile']} | model: {state['hasModel']}")
    print(f'[Demo v2] Open http://{HOST}:{PORT} in your browser')
    print('[Demo v2] Press Ctrl+C here to quit')

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        demo.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
