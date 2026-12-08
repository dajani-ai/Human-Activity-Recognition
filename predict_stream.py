import os
import time

import joblib
import pandas as pd

STREAM_FILE = "live_streamed.csv"
MODEL_FILE = "ridge_model.pkl"
META_COLS = ["subject_id", "activity_id", "activity", "dataset_split"]
TOTAL_ROWS = 2947  # number of test rows in the dataset

model = joblib.load(MODEL_FILE)
seen = 0      # rows we've already predicted
correct = 0   # how many we got right

print("Waiting for stream...")

while seen < TOTAL_ROWS:
    if os.path.exists(STREAM_FILE) and os.path.getsize(STREAM_FILE) > 0:
        new_rows = pd.read_csv(STREAM_FILE).iloc[seen:]   # only the unseen rows

        if len(new_rows) > 0:
            preds = model.predict(new_rows.drop(columns=META_COLS))

            for pred, actual in zip(preds, new_rows["activity"]):
                seen += 1
                correct += (pred == actual)
                status = "OK" if pred == actual else "MISS"
                print(f"[{seen}/{TOTAL_ROWS}] Pred: {pred} | Actual: {actual} "
                      f"({status}) | Acc: {correct / seen:.1%}")

    time.sleep(0.5)

print("Done.")
