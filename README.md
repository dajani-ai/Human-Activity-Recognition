# Human Activity Recognition (HAR) Using Smartphone Sensor Data

## Project Overview
This project focuses on recognizing human daily activities, such as walking, walking upstairs, walking downstairs, sitting, standing, and lying down using motion sensor data (tri-axial accelerometer and gyroscope) from smartphones. 

By framing this as an IoT machine learning task, the system aims to analyze human motion patterns without requiring specialized wearable hardware. The data is processed in fixed 2.56-second sliding windows (128 samples per window at 50 Hz, optimized for FFT feature extraction) and classified using linear and kernel-based machine learning models. 

## Objectives & Research Question

### Objective
To build, evaluate, and compare candidate machine learning models under a strict validation scheme, and ultimately deploy the optimal model with an interactive web user interface.

### Research Question
Does a Support Vector Machine (SVM) achieve a significantly higher macro-F1 score than regularized logistic regression when classifying six daily activities from smartphone sensor features, and which activities are most often confused?

## Dataset & Preprocessing

* **Dataset:** [UCI Human Activity Recognition Using Smartphones Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
* **Samples:** 10,299 instances from 30 volunteers (aged 19–48) wearing a waist-mounted Samsung Galaxy S II.
* **Features:** 561 time- and frequency-domain features extracted from 3-axis linear acceleration and 3-axis angular velocity signals.

## Evaluation Metrics
Models are evaluated using:
* **Primary Metric:** Macro-averaged F1 score.
* **Secondary Metrics:** Overall Accuracy, Precision, Recall.

## How to run

Folder layout (important, the scripts look for the CSV in the same folder you run them from, so keep it inside `phase2/`):

```
ML_project/
├── .gitignore
└── phase2/
    ├── human_activity_recognition.csv
    ├── preparation.py              # load and split the data
    ├── phase2-notebook.ipynb       # train the models, save ridge_model.pkl
    ├── ridge_model.pkl             # saved Ridge model (created by the notebook)
    ├── stream.py                   # send test rows one by one into live_streamed.csv
    ├── predict_stream.py           # load ridge_model.pkl, predict each new row
    ├── ML_Phase2.docx              # Phase 2 report
    └── README_phase2.md
```

Install once: `pip install pandas scikit-learn matplotlib joblib` (scikit-learn must be 1.8 or newer).

1. Open `phase2-notebook.ipynb` (inside `phase2/`) and run all cells from top to bottom.
   The last cell saves the Ridge model as `ridge_model.pkl`.
2. Live stream: open two terminals in `phase2/`.
   * Terminal 1: `python stream.py` (sends one row every 1.28 s, so the full replay of 2,947 rows takes about 63 minutes)
   * Terminal 2: `python predict_stream.py` (predicts every new row and shows the running accuracy)
3. To test faster, change `DELAY = 1.28` at the top of `stream.py` to a smaller number, for example `0.1`, before you start it.
4. `live_streamed.csv` is created by the stream script and is ignored by Git.
