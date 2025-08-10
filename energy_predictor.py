import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score,mean_squared_error
import math
import joblib
mydata = pd.read_csv("train_energy_data.csv")
le = LabelEncoder()
mydata["Building_Type_encoded"] = le.fit_transform(mydata[["Building_Type"]])
mydata["Day_of_Week_encoded"] = le.fit_transform(mydata[["Day_of_Week"]])
x_train = mydata[["Building_Type_encoded","Square_Footage","Number_of_Occupants","Appliances_Used","Average_Temperature","Day_of_Week_encoded"]]
y_train = mydata[["Energy_Consumption"]]
testing_data = pd.read_csv("test_energy_data.csv")
testing_data["Building_Type_encoded"] = le.fit_transform(testing_data[["Building_Type"]])
testing_data["Day_of_Week_encoded"] = le.fit_transform(testing_data[["Day_of_Week"]])
x_test = testing_data[["Building_Type_encoded","Square_Footage","Number_of_Occupants","Appliances_Used","Average_Temperature","Day_of_Week_encoded"]]
y_test = testing_data[["Energy_Consumption"]]
print(x_train)
print(x_test)
model = lm.LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
MSE = mean_squared_error(y_pred,y_test)
RMSE =math.sqrt(mean_squared_error(y_pred,y_test))
R2 = r2_score(y_pred,y_test)
print("MSE:",MSE)
print("RMSE:",RMSE)
print("R2 score:",R2)
joblib.dump(model,"energy_model.pkl")
print("training is complete and model has been created")