from sklearn import metrics
import numpy as np

def auc(y_true, yhat):
    if y_true.shape[1] > 1:  # multilabel
        auc_score = metrics.roc_auc_score(y_true, yhat, average=None)
        return auc_score.tolist()
    else:  # binary
        auc_score = metrics.roc_auc_score(y_true, yhat)
        return [auc_score]

def recall(y_true, yhat, threshold=0.5):
    if y_true.shape[1] > 1:  # multilabel
        sensitivity = metrics.recall_score(y_true, yhat >= threshold, average=None)
        specificity = metrics.recall_score(~(y_true).astype(np.bool), yhat < threshold, average=None)
        support = np.sum(y_true, axis=0).astype(int)
        return sensitivity.tolist(), specificity.tolist(), support.tolist()
    else:
        sensitivity = metrics.recall_score(y_true, yhat >= threshold)
        specificity = metrics.recall_score(~(y_true).astype(np.bool), yhat < threshold)
        support = np.sum(y_true)
        return [sensitivity], [specificity], [support]

def report_all(auc_score, sensitivity, specificity, support, labels, out_f=None):
    stats = zip(labels, auc_score, sensitivity, specificity, support)
    if out_f is None:
        for label, score, sens, spec, supp in stats:
            print(f"{label}\t{score:>0.2f}\t{sens:>0.2f}\t{spec:>0.2f}\t{supp}")
        print("Macro AUC: {:0.3f}".format(np.mean(auc_score)))
    else:
        out_f.write("label\tauc\tsens\tspec\tsupport\n")
        for label, score, sens, spec, supp in stats:
            out_f.write(f"{label}\t{score:>0.4f}\t{sens:>0.4f}\t{spec:>0.4f}\t{supp}\n")

