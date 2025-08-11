# src/03_evaluate_model.py
import argparse, os, joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, classification_report

def plot_confusion_matrix(cm, labels, outpath):
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment='center',
                     color='white' if cm[i, j] > thresh else 'black')
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(outpath); plt.close()

def plot_roc(y_test, y_prob, outpath):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.figure(); plt.plot(fpr, tpr); plt.plot([0,1],[0,1], linestyle='--')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'ROC curve (AUC = {auc:.4f})'); plt.tight_layout(); plt.savefig(outpath); plt.close()
    return auc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed', type=str, default='artifacts/processed_data.pkl')
    parser.add_argument('--model', type=str, default='artifacts/logistic_model.joblib')
    parser.add_argument('--outdir', type=str, default='outputs')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    data = joblib.load(args.processed); model = joblib.load(args.model)
    X_test = data['X_test']; y_test = data['y_test']
    y_prob = model.predict_proba(X_test)[:,1]; y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred)
    plot_confusion_matrix(cm, labels=['neg','pos'], outpath=os.path.join(args.outdir, 'confusion_matrix.png'))
    plot_roc(y_test, y_prob, outpath=os.path.join(args.outdir, 'roc_curve.png'))
    with open(os.path.join(args.outdir, 'classification_report.txt'), 'w') as f:
        f.write(f'Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1-score: {f1:.4f}\nROC-AUC: {auc:.4f}\n\n')
        f.write(report)
    print('Evaluation outputs saved to', args.outdir)

if __name__ == '__main__':
    main()
