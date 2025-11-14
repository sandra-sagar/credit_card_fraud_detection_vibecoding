import argparse
import os
import joblib
from sklearn.model_selection import train_test_split

from data_load import load_raw
from preprocess import prepare_features
from models.isolation_forest import train_isolation_forest, save_model


def run_training(model_name="iforest"):
    print("Loading data...")
    df = load_raw("data/raw/creditcard.csv")
    
    print("Preparing features...")
    X, y = prepare_features(df)
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    if model_name == "iforest":
        print("Training Isolation Forest...")
        model = train_isolation_forest(X_train)
        
        os.makedirs("artifacts", exist_ok=True)
        save_model(model, "artifacts/iforest.joblib")
        print("Training complete. Model saved to artifacts/iforest.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="iforest", help="Model name to train")
    args = parser.parse_args()
    
    run_training(args.model)

