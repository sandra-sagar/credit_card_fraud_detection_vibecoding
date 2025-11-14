import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str)
    print(f"Loaded data with shape: {df.shape}")
    return df


if __name__ == "__main__":
    data = load_raw("data/raw/creditcard.csv")
    print(data.head())
