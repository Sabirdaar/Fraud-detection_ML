from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
import pandas as pd
#LOGISTICREGRESSTION

def model_train_LogicticR(X_train,y_train):

   model = LogisticRegression(max_iter=1000,class_weight="balanced")
   model.fit(X_train,y_train)
   
   return model



def model_train_bosting(X_train,y_train):
   
   model =GradientBoostingClassifier(
      n_estimators=100,
      max_depth=3,
      learning_rate=0.1,
      random_state=42

   )

   model.fit(X_train,y_train)
   
   return model