import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_load import load_raw


def prepare_features(df):
    clean_df = df.dropna()
    y = clean_df["Class"].copy()
    X = clean_df.drop(columns=["Class"])
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    return X_scaled, y


if __name__ == "__main__":
    data = load_raw("data/raw/creditcard.csv")
    X_scaled, y = prepare_features(data)
    print(X_scaled.shape, y.shape)
