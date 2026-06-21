import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data=pd.read_csv("data2.csv")
print(data.head())


# Colums Names
print(data.columns)


# Checking the null values
print(data.isnull().sum())


# # Filling null values
# data["Area"]= data["Area"].fillna(data["Area"].mean())
# data["Bedrooms"]= data["Bedrooms"].fillna(data["Bedrooms"].mean())
# data["Bathrooms"]= data["Bathrooms"].fillna(data["Bathrooms"].mean())
# data["Price"]= data["Price"].fillna(data["Price"].mean())


# Droping the null values
data=data.dropna()




numeric_data=data.select_dtypes(include=['int64', 'float64'])

sns.heatmap(numeric_data.corr(), annot=True)
plt.show()

sns.scatterplot(x='Area', y='Price', data=data)
plt.show()



X = data[['Area', 'Bedrooms', 'Bathrooms']]
y = data['Price']



X_train, X_test, y_train, y_test= train_test_split(X,y, test_size=0.2, random_state=42)

model=LinearRegression()
model.fit(X_train, y_train )


y_pred=model.predict(X_test)


# Accuracy Evaluation

mse=mean_squared_error(y_test, y_pred)
r2=r2_score(y_test, y_pred)

print("Mean Squared Error : ", mse)
print("R2 Score : ", r2)


# Predict new house
area=int(input("Enter the Area of House :"))
bedroom=int(input("Enter the number of Bedrooms you want :"))
bathroom=int(input("Enter the number of Bathrooms :"))

new_house = np.array([[area,bedroom,bathroom]])
predicted_price=model.predict(new_house)
print("Predicted House Price :", predicted_price[0])    


# Database connection
conn= sqlite3.connect("house_price.db")
data.to_sql("house_data", conn, if_exists="replace", index=False)
conn.close()



import joblib
joblib.dump(model, "new_pred.pkl")
print(" Model saved successfully!")