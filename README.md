# Recognizing Daily Activities from Smartphone Sensor Data (HAR)

An end-to-end Machine Learning and simulated IoT streaming pipeline that classifies six human daily activities (**Walking**, **Walking Upstairs**, **Walking Downstairs**, **Sitting**, **Standing**, and **Laying**) from smartphone inertial sensor features, evaluated strictly on unseen subjects.

## Table of Contents

* [Project Overview](#project-overview)

* [Research Question & Methodology](#research-question--methodology)

* [Dataset & Preprocessing](#dataset--preprocessing)

* [Model Architecture & Experimental Results](#model-architecture--experimental-results)

* [Real-Time Stream Simulation Architecture](#real-time-stream-simulation-architecture)

* [Repository Structure](#repository-structure)

* [Installation & Usage](#installation--usage)

* [Roadmap (Phases 3 & 4)](#roadmap-phases-3--4)

* [Team & Course Information](#team--course-information)

* [References](#references)

## Project Overview

Modern smartphones contain built-in tri-axial accelerometers and gyroscopes capable of capturing subtle human motion patterns without requiring dedicated wearable hardware. Framing Human Activity Recognition (HAR) as an IoT machine learning problem, this project:

1. **Trains and benchmarks regularized multi-class classifiers** on 561 engineered time- and frequency-domain sensor features.

2. **Prevents subject data leakage** by grouping all cross-validation folds and train/test splits strictly by volunteer ID so models are always evaluated on unseen individuals.

3. **Simulates a real-time IoT sensor pipeline** using a producer-consumer script pair that replays sliding sensor windows every `1.28 s` (50% overlap on `2.56 s` windows) and performs live inference with running accuracy tracking.

## Research Question & Methodology

> **Research Question:** Under volunteer-grouped 5-fold cross-validation, does a Support Vector Machine (SVM) achieve a higher macro-F1 score than regularized logistic regression when classifying six daily activities from smartphone sensor features, and which activities are most often confused?

* **Task:** Multi-class classification across 6 daily activities.

* **Validation Protocol:** 5-fold cross-validation grouped by volunteer (`GroupKFold` / subject-disjoint splits) on the training set (21 volunteers), followed by a single final evaluation on a held-out test set (9 unseen volunteers).

* **Primary Metric:** Macro-averaged F1 score (giving equal weight to all six activity classes).

* **Secondary Metrics:** Overall Accuracy, Macro Precision, Macro Recall, and Confusion Matrix analysis.

## Dataset & Preprocessing

* **Source:** [UCI Human Activity Recognition Using Smartphones Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (CC BY 4.0)

* **Collection Setup:** 30 volunteers (aged 19–48) wearing a waist-mounted Samsung Galaxy S II recording tri-axial linear acceleration and angular velocity at **50 Hz**.

* **Windowing & Features:** **10,299 windows** (`2.56 s` each, 128 readings per window with 50% overlap), yielding **561 time- and frequency-domain features** and **3,366 model weights** (`561 features × 6 classes`).

* **Data Split:**

  * **Training Set:** 7,352 rows (21 volunteers)

  * **Test Set:** 2,947 rows (9 unseen volunteers)

  * **Class Distribution:** Balanced across all 6 classes, ranging from 1,406 instances (`WALKING_DOWNSTAIRS`) to 1,944 instances (`LAYING`).

* **Preprocessing Pipeline:**

  * Verified zero missing values, zero duplicate rows, and strict volunteer isolation between train and test splits.

  * Applied `StandardScaler` inside a `scikit-learn` `Pipeline` so feature scaling parameters are fitted exclusively on training folds, preventing data leakage.

## Model Architecture & Experimental Results

We evaluated an unregularized Logistic Regression baseline ($C = 1000$) against Ridge ($L_2$) and Lasso ($L_1$) regularized models using the `saga` solver (`tol=0.01`, `max_iter=2000`, `random_state=42`) across penalty strengths $C \in \{0.01, 0.1, 1\}$.

### 1. 5-Fold Volunteer-Grouped Cross-Validation (Training Set)

| Model | Penalty ($C$) | CV Macro-F1 (Mean $\pm$ Std) | Zero Weights (out of 3,366) | 
| ----- | ----- | ----- | ----- | 
| **Baseline** (almost no penalty) | `1000` | $0.916 \pm 0.038$ | 0 | 
| **Ridge (**$L_2$**)** | `0.01` | $0.922 \pm 0.047$ | 0 | 
| **Ridge (**$L_2$**)** | `0.1` | $0.924 \pm 0.045$ | 0 | 
| **Ridge (**$L_2$**)** | `1` | $0.924 \pm 0.045$ | 0 | 
| **Lasso (**$L_1$**)** | `0.01` | $0.903 \pm 0.057$ | 3,051 (90.6%) | 
| **Lasso (**$L_1$**)** | `0.1` | $0.922 \pm 0.050$ | 1,511 (44.9%) | 
| **Lasso (**$L_1$**)** | `1` | $0.923 \pm 0.046$ | 23 (0.7%) | 

### 2. Held-Out Test Set Performance (9 Unseen Volunteers, Best $C = 1$)

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | 
| ----- | ----- | ----- | ----- | ----- | 
| **Baseline** | **94.57%** | **0.9468** | **0.9439** | **0.9446** | 
| **Ridge (**$L_2$**)** | 94.37% | 0.9458 | 0.9424 | 0.9435 | 
| **Lasso (**$L_1$**)** | 94.40% | 0.9460 | 0.9427 | 0.9438 | 

### Key Findings & Error Analysis

* **Generalization:** All three linear models achieve \~94.4%–94.6% test accuracy on unseen subjects without overfitting.

* **Model Sparsity (**$L_1$ **vs.** $L_2$**):** At $C = 0.1$, Lasso eliminates **44.9% of model weights** (1,511 of 3,366) while maintaining a `0.922` CV macro-F1—offering substantial feature compression with negligible accuracy loss.

* **Primary Confusion Pairs:**

  * **Static Postures:** `SITTING` and `STANDING` account for the largest share of errors (54 sitting windows predicted as standing; 32 standing windows predicted as sitting) due to similar gravity orientation vectors.

  * **Dynamic Locomotion:** Minor overlap occurs between `WALKING`, `WALKING_UPSTAIRS` (23 misclassified as walking), and `WALKING_DOWNSTAIRS` (25 misclassified as walking upstairs).

  * **Laying:** Recognized nearly perfectly ($F_1 \approx 0.99$) due to distinct phone axis gravity orientation.

## Real-Time Stream Simulation Architecture

To mimic live smartphone telemetry, the project implements a two-process file-based streaming pipeline:

```
[human_activity_recognition.csv]
               │
               ▼  (1 row every 1.28 s)
         [stream.py] ──► writes to ──► [live_streamed.csv] (git-ignored)
                                                │
                                                ▼  (polls every 0.5 s)
         [ridge_model.pkl] ─────────► [predict_stream.py] ──► Live Activity & Running Accuracy

```

1. **`stream.py` (Producer):** Replays the 2,947 unseen test windows one row at a time into `live_streamed.csv` at `1.28 s` intervals (matching the 50% overlap rate of `2.56 s` sensor windows).

2. **`predict_stream.py` (Consumer):** Loads the serialized `ridge_model.pkl` pipeline, polls `live_streamed.csv` every `0.5 s`, strips ground-truth labels prior to inference, predicts each incoming activity, and logs real-time running accuracy.

## Repository Structure

> **Note:** Scripts expect data and model files in the same working directory where they are executed.

```
ML_project/
├── .gitignore                        # Excludes live_streamed.csv, *.pkl, cache, and scratch files
├── README.md                         # Project documentation, methodology, and results
├── human_activity_recognition.csv    # Full UCI HAR dataset (10,299 rows × 561 features)
├── preparation.py                    # Data loading, quality checks, and volunteer-disjoint split
├── phase2-notebook.ipynb             # EDA, grouped CV, Ridge/Lasso tuning, confusion matrix, model export
├── stream.py                         # Live sensor stream simulator (producer)
├── predict_stream.py                 # Real-time activity inference script (consumer)
├── EDA.ipynb                         # Exploratory data analysis notebook

```

## Installation & Usage

### 1. Install Dependencies

Ensure Python 3.10+ is installed, then install the required packages (`scikit-learn >= 1.8`):

```
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib

```

### 2. Train Models & Export `ridge_model.pkl`

1. Open `phase2-notebook.ipynb` in Jupyter Notebook or VS Code.

2. Run all cells from top to bottom to execute EDA, 5-fold volunteer-grouped cross-validation, and test evaluation.

3. The final cell exports the trained Ridge pipeline to `ridge_model.pkl`.

### 3. Run the Live Streaming Simulation

Open **two separate terminals** in the directory containing `stream.py`, `predict_stream.py`, `human_activity_recognition.csv`, and `ridge_model.pkl`:

* **Terminal 1 (Start Sensor Stream):**

  ```
  python stream.py
  
  ```

  *(Replays all 2,947 test windows at `1.28 s` per row, taking \~63 minutes for a full real-time run. To run a fast test, lower `DELAY = 1.28` at the top of `stream.py` to `0.1`.)*

* **Terminal 2 (Start Live Predictor):**

  ```
  python predict_stream.py
  
  ```

  *(Continuously predicts incoming windows and prints live predictions alongside cumulative accuracy.)*

## Roadmap (Phases 3 & 4)

* **Phase 3 (Feature Engineering & Tree Ensembles):**

  * Plot learning curves and evaluate **Random Forest** and **Gradient Boosting** models tuned via `GridSearchCV` inside leak-free pipelines.

  * Engineer additional domain features from raw inertial signals and run sensor noise robustness tests.

* **Phase 4 (SVM Comparison & Interactive Web App):**

  * Train and benchmark non-linear **Support Vector Machines (SVM)** to complete the primary research comparison against regularized linear models (targeting the \~96% literature benchmark).

  * Deploy an interactive **Streamlit** or **Gradio** dashboard connected to the live streaming pipeline.

## References

1. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, *"A Public Domain Dataset for Human Activity Recognition Using Smartphones,"* European Symposium on Artificial Neural Networks (ESANN), 2013. [UCI Dataset Link](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

2. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, *"Human Activity Recognition Using Smartphones,"* UCI Machine Learning Repository, 2013. `DOI: 10.24432/C54S4K`

3. J. Rabbi, M. T. H. Fuad, and M. A. Awal, *"Human Activity Analysis and Recognition from Smartphones using Machine Learning Techniques,"* `arXiv:2103.16490`, 2021.

4. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.