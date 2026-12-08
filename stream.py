import time
from preparation import load_data


STREAM_PATH = "live_streamed.csv"
DELAY = 1.28


def stream_data(df, path=STREAM_PATH, delay=DELAY):

    #Append test rows one by one to simulate a live sensor stream
    test = df[df["dataset_split"] == "test"]
    test.head(0).to_csv(path, index=False)

    for i in range(len(test)):
        row = test.iloc[[i]]
        row.to_csv(path, mode="a", header=False, index=False)
        print(f"Sent row {i + 1}/{len(test)}")
        time.sleep(delay)


df = load_data()
stream_data(df)