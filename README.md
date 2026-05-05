# Sign Reader

Real-time sign-language gesture recognition using OpenCV, MediaPipe Hands, and an SVM classifier.

The app supports multiple user profiles. Each user can collect their own hand-keypoint dataset, train their own model, and then translate signs through the browser UI.

## Features

- Webcam-based hand tracking with MediaPipe.
- Static ASL-style letter recognition for `A-Y`, excluding dynamic `J` and `Z`.
- Right-hand letters and `4`.
- Left-hand control signs:
  - `SPACE`: commits the current word.
  - `DELETE`: deletes the previous character.
  - `ENTER`: sends the current text.
- User profiles with separate datasets and models.
- Built-in data collection from the demo page.
- Automatic training after collection.
- Optional standalone collector script.

## Project Structure

```text
.
├── collect.py                  # Standalone data collector
├── demo_v2.py                  # Browser demo, profile manager, collector, trainer
├── train_v2.py                 # Legacy/default model trainer
├── requirements.txt
├── data/
│   ├── keypoints.csv           # Default profile dataset
│   ├── alice_keypoints.csv     # Example user dataset
│   └── <user>_keypoints.csv    # Per-user datasets
└── checkpoint/
    ├── svm_keypoints.pkl       # Default profile model
    └── <user>_svm_keypoints.pkl# Per-user models
```

## Installation

Use Python 3.9-3.11 if possible. MediaPipe can be sensitive to Python version.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If MediaPipe installs without the legacy Hands API, reinstall the pinned version:

```bash
python -m pip uninstall -y mediapipe
python -m pip install mediapipe==0.10.14
```

## Quick Start

Run the browser app:

```bash
python3 demo_v2.py
```

Open:

```text
http://127.0.0.1:8000
```

Allow camera access if your browser asks for it.

## User Profiles

The profile selector is at the top of the demo page.

To create a new user:

1. Type a profile name, for example `alice`.
2. Click `Create`.
3. The app creates:

```text
data/alice_keypoints.csv
checkpoint/alice_svm_keypoints.pkl
```

The model file is created after training. The CSV file is created immediately.

The `default` profile uses:

```text
data/keypoints.csv
checkpoint/svm_keypoints.pkl
```

## Collect Data In The Demo

1. Select a user profile.
2. Click `Collect Data`.
3. Press a keyboard key for the sign you want to record.
4. Hold the matching hand gesture in front of the webcam.
5. The video overlay shows the active recording label.
6. Click `Stop + Train` when finished.

The app automatically trains the current profile model after you stop collecting.

### Collection Keys

| Keyboard key | Saved label | Hand |
|---|---|---|
| `A-Y` | `A-Y` | Right |
| `4` | `4` | Right |
| `Space` | space label | Left |
| `Backspace` / `Delete` | `DELETE` | Left |
| `Enter` / `Return` | `ENTER` | Left |

`J` and `Z` are not included because they are dynamic signs.

During collection, the page shows how many samples each visible label has for the current profile.

## Translate Mode

1. Select a user profile with a trained model.
2. Click `Translate`.
3. Hold a sign steady.

The app waits for `30` stable frames before adding a normal letter. This helps reduce accidental input.

Behavior:

- Letter signs append letters to the current word.
- Left-hand `SPACE` commits the current word.
- Left-hand `DELETE` removes the previous character.
- Left-hand `ENTER` sends the current text and reads it aloud on macOS using `say`.

## Training

### Recommended: Train From The Demo

In the browser app:

1. Collect data.
2. Click `Stop + Train`, or click `Train Current Profile`.
3. The app trains and hot-loads the model for the active profile.

### Legacy Default Training

To train only the default profile from `data/keypoints.csv`:

```bash
python3 train_v2.py
```

This writes:

```text
checkpoint/svm_keypoints.pkl
```

## Standalone Collection

You can still use `collect.py` to collect into the default dataset:

```bash
python3 collect.py
```

It saves to:

```text
data/keypoints.csv
```

Standalone collector keys:

| Keyboard key | Saved label | Hand |
|---|---|---|
| `A-Y` | `A-Y` | Right |
| `4` | `4` | Right |
| `Space` | space label | Left |
| `Backspace` / `Delete` | `DELETE` | Left |
| `Enter` / `Return` | `ENTER` | Left |
| `Esc` | stop current recording | N/A |

`collect.py` samples every 3 frames.

## Data Guidelines

For a first usable model, collect roughly:

```text
200-300 samples per sign
```

For signs that get confused often, collect more:

```text
500-800 samples
```

Try to vary:

- hand position
- distance from camera
- slight wrist angle
- lighting
- natural finger variation

Keep the same hand convention: right hand for letters, left hand for control signs.

## Troubleshooting

### `ModuleNotFoundError: No module named 'cv2'`

Install dependencies in the Python environment you use to run the app:

```bash
pip install -r requirements.txt
```

### Camera Does Not Open

Check that:

- another app is not using the webcam
- your terminal/browser has camera permission
- OpenCV can access camera index `0`

### New Profile Does Not Appear

Profiles are discovered from:

```text
data/<user>_keypoints.csv
checkpoint/<user>_svm_keypoints.pkl
```

Creating a profile should create the CSV immediately. If it does not, restart `demo_v2.py` and check the terminal for errors.

### Model Does Not Recognize New Data

After collecting new data, train the current profile:

```text
Stop + Train
```

or:

```text
Train Current Profile
```

Then switch back to `Translate`.
