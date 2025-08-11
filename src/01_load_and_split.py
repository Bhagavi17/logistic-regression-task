# src/01_load_and_split.py
import os, argparse, joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_dataset(csv_path=None):
    if csv_path:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(csv_path + " not found")
        df = pd.read_csv(csv_path)
        if 'diagnosis' in df.columns:
            y = df['diagnosis'].map({'M':1,'B':0}).values
            X = df.drop(columns=['id','diagnosis'], errors='ignore').values
            feature_names = [c for c in df.columns if c not in ('id','diagnosis')]
        else:
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            feature_names = list(df.columns[:-1])
    else:
        ds = load_breast_cancer()
        X, y = ds.data, ds.target
        feature_names = list(ds.feature_names)
    return X, y, feature_names

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default=None)
    parser.add_argument('--output', type=str, default='artifacts/processed_data.pkl')
    args = parser.parse_args()

    X, y, feature_names = load_dataset(args.csv)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    joblib.dump({'X_train': X_train_scaled, 'X_test': X_test_scaled, 'y_train': y_train, 'y_test': y_test, 'feature_names': feature_names, 'scaler': scaler}, args.output)
    print('Saved processed data to', args.output)

if __name__ == '__main__':
    main()
