import pandas as pd


DATA_PATH = "human_activity_recognition.csv"
META_COLS = ["subject_id", "activity_id", "activity", "dataset_split"]

def load_data(path = DATA_PATH) :
    "load the data set"
    return pd.read_csv(path)


def split_data(df):
    "split data into train , test data"
    train = df[df["dataset_split"] == "train"]
    test = df[df["dataset_split"] == "test"]

    X_train = train.drop(columns = META_COLS)
    y_train = train['activity']
    groups_train = train["subject_id"]

    X_test = test.drop(columns=META_COLS)
    y_test = test["activity"]

    return X_train, y_train, groups_train, X_test, y_test