# Gesture Sense

## 📘 [Start here: Setup Guide (PDF)](Setup_Guide.pdf)

New to this project? The guide shows how to run it on your laptop, step by step. Download it to use the tick boxes.

Live American Sign Language (ASL) fingerspelling recognition in the browser. The app reads hand signs from a webcam, predicts the letter with a CNN, and builds the letters into a caption. The app's interface is titled "SignSpeak".

## Features

- Live webcam feed with the predicted letter and its confidence
- 27 classes: the letters A to Z, plus "love"
- Caption with Space, Backspace and Clear controls
- Replay mode that uses dataset photos when no camera is available
- Automatic reconnection if the camera is lost

## Built with

Python, TensorFlow/Keras, MediaPipe, OpenCV, Flask, HTML/CSS/JavaScript

## Setup

Requires Windows and Python 3.11 (newer versions such as 3.13 will not work). In the project folder, run:

```
py -3.11 -m venv %USERPROFILE%\asl_venv
%USERPROFILE%\asl_venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python app.py
```

Then open http://127.0.0.1:5000

| Option | What it does |
| --- | --- |
| `--camera 1` | Use a different camera |
| `--images` | Replay dataset photos instead of using a camera |
| `--letters ABC` | With `--images`, replay only these letters |

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Flask server and camera thread |
| `asl_inference.py` | Hand detection, prediction and smoothing |
| `templates/index.html` | Web interface |
| `asl_realphoto_cnn.h5` | Trained CNN model |
| `realphoto_labels.json` | Class labels |
| `CNN_test.ipynb` | Model training |
| `Test_CNN.ipynb` | Model evaluation |

## Dataset

The American Hand Signs Dataset is not included because of its size. Replay mode and the notebooks expect the images here:

```
American Hand Signs Dataset/American Hand Signs Dataset/Data/<LETTER>/
```

## Known limitations

- J and Z involve movement in ASL, but the model classifies single images.
- The Practice and Calibrate tabs are unfinished: scoring and calibration still need server support.
