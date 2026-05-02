from sklearn.preprocessing import StandardScaler
import joblib
def preprocess_data(df):
    # Separate features & target
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Scale only Amount and Time
    scaler = StandardScaler()
    X[["Amount", "Time"]] = scaler.fit_transform(X[["Amount", "Time"]])
     #scaler
    joblib.dump(scaler, "models/scaler.pkl")
    return X, y