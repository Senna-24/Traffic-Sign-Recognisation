import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_CSV = os.path.join(BASE_DIR, "dataset", "label.csv")

def load_label_map():
    df = pd.read_csv(LABEL_CSV)

    # Auto-detect sign-name column
    if "SignName" in df.columns:
        name_col = "SignName"
    elif "Name" in df.columns:
        name_col = "Name"
    elif "Sign" in df.columns:
        name_col = "Sign"
    else:
        raise ValueError("No valid sign-name column found in label.csv")

    # ClassId (0–42) → Sign Name
    label_map = dict(zip(df["ClassId"], df[name_col]))

    return label_map
