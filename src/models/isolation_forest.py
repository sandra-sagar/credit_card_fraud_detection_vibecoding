import joblib
from sklearn.ensemble import IsolationForest


def train_isolation_forest(X_train):
    model = IsolationForest(n_estimators=100, contamination='auto')
    model.fit(X_train)
    return model


def predict_scores(model, X_test):
    scores = model.score_samples(X_test)
    return -scores


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)

