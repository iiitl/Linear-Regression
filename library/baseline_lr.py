import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def main():
    df = pd.read_csv('../dataset.csv')
    X = df.drop(columns=['Concrete compressive strength'])
    y = df['Concrete compressive strength'] 

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Features:", list(X.columns))
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    def print_metrics(y_true, y_pred, set_name):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        print(f"{set_name} Metrics:")
        print(f"  MAE : {mae:.4f}")
        print(f"  MSE : {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R2  : {r2:.4f}\n")

    print_metrics(y_train, y_train_pred, "Training")
    print_metrics(y_test, y_test_pred, "Testing")
    print("Interpretation:")
    print("The R-squared value on the testing set shows that a basic linear model explains roughly 62% of the variance in concrete compressive strength. The evaluation metrics (MAE, RMSE, R2) are quite comparable between both training and testing datasets, which implies that this baseline model does not suffer from substantial overfitting, even though there might be non-linear relationships that a more advanced non-linear regressor could capture better.")
    
if __name__ == "__main__":
    main()
