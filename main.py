import pandas as pd
import numpy as np
from src.preprocessing import preprocess_data
from sklearn.model_selection import train_test_split
from src.train import model_train_LogicticR,model_train_bosting
from src.evalutetion import evalution ,plot_probability_distribution,plot_precision_recall_tradeoff,plot_model_comparison
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import joblib


def main():
    #'/kagglehub/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023/versions/1')
    
    df = pd.read_csv('data/creditcard.csv')  
    print(df.head())
    X ,y = preprocess_data(df)
    print(X.head())

    #data_split
    X_train,X_test,y_train,y_test = train_test_split(X,y, train_size=0.2,random_state=42,stratify=y,)
    

    
    #LogisticR
    Lr_model = model_train_LogicticR(X_train, y_train)

    lr_threshoald=0.85 
    y_proba = Lr_model.predict_proba(X_test)[:,1]

    lg_y_pred = (y_proba>=lr_threshoald).astype(int)
    
    
    #boosting
    Gb_model = model_train_bosting(X_train,y_train)
    y_probs = Gb_model.predict_proba(X_test)[:, 1]
    gb_thresholds = 0.5

    gb_y_pred = (y_probs >= gb_thresholds).astype(int)
    

    #hyperd model LogisticR ans Gboosting
    final_pred = np.logical_and(lg_y_pred, gb_y_pred).astype(int)

    print(f"\nlogical_AND_relation:")
    acc ,cm,report=evalution(y_test,final_pred)
    print("Accuracy:", acc)
    print("\nconfusion metrix\n", cm)
    print("\nreport:\n", report)
        
    final_pred = np.logical_or(lg_y_pred, gb_y_pred).astype(int)    
    print(f"\nlogical_OR_relation:")
    acc ,cm,report=evalution(y_test,final_pred)
    print("Accuracy:", acc)
    print("\nconfusion metrix\n", cm)
    print("\nreport:\n", report)
    
    
    #save models 
    joblib.dump(Lr_model, "models/logistic_model.pkl")
    joblib.dump(Gb_model, "models/boosting_model.pkl")
   
    #thresholds
    config = {
    "lr_threshold": 0.85,
    "gb_threshold": 0.5
    }

    joblib.dump(config, "models/config.pkl")
    
    #ploting
    plot_probability_distribution(y_test, y_probs)
    plot_precision_recall_tradeoff(y_test, y_probs)
    plot_model_comparison()




    







if __name__ == '__main__':
    main()   