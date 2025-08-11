# src/02_train_logistic_regression.py
import argparse, os, joblib
from sklearn.linear_model import LogisticRegression

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed', type=str, default='artifacts/processed_data.pkl')
    parser.add_argument('--model-out', type=str, default='artifacts/logistic_model.joblib')
    args = parser.parse_args()

    data = joblib.load(args.processed)
    X_train = data['X_train']; y_train = data['y_train']
    model = LogisticRegression(max_iter=1000, solver='liblinear')
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(args.model_out) or '.', exist_ok=True)
    joblib.dump(model, args.model_out)
    print('Saved model to', args.model_out)

if __name__ == '__main__':
    main()
