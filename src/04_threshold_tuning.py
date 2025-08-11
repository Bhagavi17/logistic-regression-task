# src/04_threshold_tuning.py
import joblib, os, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

def main():
    processed = 'artifacts/processed_data.pkl'
    model_path = 'artifacts/logistic_model.joblib'
    outpath = 'outputs/precision_recall_thresholds.png'
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    data = joblib.load(processed); model = joblib.load(model_path)
    X_test = data['X_test']; y_test = data['y_test']
    y_prob = model.predict_proba(X_test)[:,1]
    thresholds = np.linspace(0,1,101)
    precisions=[]; recalls=[]; f1s=[]
    for t in thresholds:
        preds=(y_prob>=t).astype(int)
        precisions.append(precision_score(y_test, preds, zero_division=0))
        recalls.append(recall_score(y_test, preds, zero_division=0))
        f1s.append(f1_score(y_test, preds, zero_division=0))
    best_idx = int(np.nanargmax(f1s)); best_t = thresholds[best_idx]
    plt.figure(); plt.plot(thresholds, precisions, label='Precision'); plt.plot(thresholds, recalls, label='Recall'); plt.plot(thresholds, f1s, label='F1')
    plt.axvline(best_t, linestyle='--'); plt.xlabel('Threshold'); plt.ylabel('Score'); plt.legend(); plt.title('Precision/Recall/F1 vs Threshold'); plt.tight_layout(); plt.savefig(outpath); plt.close()
    print('Saved threshold tuning plot to', outpath, 'best threshold', best_t)

if __name__ == '__main__':
    main()
