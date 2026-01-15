# Electricity Price Forecasting using Linear Regression (Real Dataset)

# Step 1: Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Step 2: Load real-time electricity price dataset
df = pd.read_csv("price.csv")

# Step 3: Create a numerical 'Day' column from the DataFrame index
df["Day"] = df.index + 1 # Assuming each row represents a sequential day

# Step 4: Define input (X) and output (y)
X = df[["Day"]]      # Feature
y = df["RTP"]      # Target (assuming RTP is the electricity price to forecast)

# Step 5: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Make predictions
y_pred = model.predict(X_test)

# Step 8: Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)

# Step 9: Predict future electricity price
future_day = np.array([[X["Day"].max() + 1]])
future_price = model.predict(future_day)

print("Predicted Electricity Price for Next Day:", future_price[0])

# Step 10: Visualization
plt.scatter(X, y, label="Actual Prices")
plt.plot(X, model.predict(X), label="Regression Line")
plt.xlabel("Day")
plt.ylabel("Electricity Price (RTP)") # Updated label
plt.title("Electricity Price Forecasting using Linear Regression")
plt.legend()
plt.show()
