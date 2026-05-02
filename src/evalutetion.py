from sklearn.metrics import accuracy_score ,classification_report,confusion_matrix,ConfusionMatrixDisplay,precision_recall_curve, roc_curve, auc,precision_score, recall_score
import matplotlib.pyplot as plt
import numpy as np

def evalution(y_test,y_pred):
    acc =accuracy_score(y_test,y_pred)
    cm =confusion_matrix(y_test,y_pred)
    report =classification_report(y_test,y_pred)

    return acc ,cm ,report


def evalution(y_test,y_pred):
    acc =accuracy_score(y_test,y_pred)
    cm =confusion_matrix(y_test,y_pred)
    report =classification_report(y_test,y_pred)

    return acc ,cm ,report









#plotting

def plot_probability_distribution(y_test, y_probs):
    

    plt.hist(y_probs[y_test == 0], bins=50, alpha=0.6, label="Non-Fraud")
    plt.hist(y_probs[y_test == 1], bins=50, alpha=0.6, label="Fraud")

    plt.xlabel("Predicted Probability")
    plt.ylabel("Frequency")
    plt.title("Probability Distribution (Fraud vs Non-Fraud)")
    plt.legend()

    plt.savefig("outputs/plots/prob_distribution.png")
    plt.close()


def plot_precision_recall_tradeoff(y_test, y_probs):
    

    thresholds = np.linspace(0.1, 0.9, 50)
    precision = []
    recall = []

    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        precision.append(precision_score(y_test, y_pred))
        recall.append(recall_score(y_test, y_pred))

    plt.scatter(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision vs Recall Tradeoff")

    plt.savefig("outputs/plots/precision_vs_recall.png")
    plt.close()



def plot_model_comparison():
    

    models = ["Logistic", "Boosting", "Hybrid AND", "Hybrid OR"]
    recall = [0.86, 0.68, 0.68, 0.86]
    precision = [0.14, 0.87, 0.88, 0.15]

    x = range(len(models))

    plt.bar(x, recall, label="Recall")
    plt.bar(x, precision, bottom=recall, label="Precision")

    plt.xticks(x, models)
    plt.ylabel("Score")
    plt.title("Model Comparison")

    plt.legend()
    plt.savefig("outputs/plots/model_comparison.png")
    plt.close()    