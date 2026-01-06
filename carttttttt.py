"""# Decision Tree

### Import the modules

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.datasets import load_iris, load_diabetes
import matplotlib.pyplot as plt

### Sample Dataset

sample_data = {
    'Weather': ['Sunny', 'Sunny', 'Cloudy', 'Rain', 'Rain', 'Rain', 'Cloudy', 'Sunny', 'Sunny', 'Rainy', 'Sunny', 'Cloudy', 'Cloudy', 'Rainy'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'Decision': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
data = pd.DataFrame(sample_data)
print(data)

# Create the two variables for Decision Tree

#Preprocess the data by encoding string values to float

weather = LabelEncoder()
humidity = LabelEncoder()
temperature = LabelEncoder()
wind = LabelEncoder()
decision = LabelEncoder()

data['Weather'] = weather.fit_transform(data['Weather'])
data['Humidity'] = humidity.fit_transform(data['Humidity'])
data['Temperature'] = temperature.fit_transform(data['Temperature'])
data['Wind'] = wind.fit_transform(data['Wind'])
data['Decision'] = decision.fit_transform(data['Decision'])

X = data[['Weather', 'Humidity', 'Temperature', 'Wind']]
Y = data['Decision']

### Split the Dataset

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=37)

### Train Decision Tree using CART

model = DecisionTreeClassifier(criterion='gini', random_state=0)
model.fit(X_train, y_train)

### Visualize the Tree

plt.figure(figsize=(10,10))
plot_tree(model, feature_names=list(X.columns), class_names=model.classes_.astype(str), filled=True)
plt.show()

### Predict Test Data

y_pred = model.predict(X_test)

weather_test = weather.inverse_transform(X_test['Weather'])
humidity_test = humidity.inverse_transform(X_test['Humidity'])
temperature_test = temperature.inverse_transform(X_test['Temperature'])
wind_test = wind.inverse_transform(X_test['Wind'])
decision_pred = decision.inverse_transform(y_pred)

prediction_data = {
    'Weather': [],
    'Humidity': [],
    'Temperature': [],
    'Wind': [],
    'Decision': []
}

for i in range(len(wind_test)):
    prediction_data['Weather'].append(weather_test[i])
    prediction_data['Humidity'].append(humidity_test[i])
    prediction_data['Temperature'].append(temperature_test[i])
    prediction_data['Wind'].append(wind_test[i])
    prediction_data['Decision'].append(decision_pred[i])

pred = pd.DataFrame(prediction_data)
print(pred)

# Evaluate the Model

accuracy = accuracy_score(y_test, y_pred)
"""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,mean_squared_error
import matplotlib.pyplot as plt

sampleData={
    "Weather":['Sunny','Sunny','Cloudy','Rain','Rain','Rain','Cloudy','Sunny','Sunny','Rainy','Sunny','Cloudy','Cloudy','Rainy'],
    'Humidity': ['High','High','High','High','Normal','Normal','Normal','High','Normal','Normal','Normal','High','Normal','High'],
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Cool','Mild','Cool','Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'Decision': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

data=pd.DataFrame(sampleData)
print(data)

weather=LabelEncoder()
humidity=LabelEncoder()
temperature=LabelEncoder()
wind=LabelEncoder()
decision=LabelEncoder()

data["Weather"]=weather.fit_transform(data["Weather"])
data["Humidity"]=humidity.fit_transform(data["Humidity"])
data['Temperature'] = temperature.fit_transform(data['Temperature'])
data["Wind"]=wind.fit_transform(data["Wind"])
data["Decision"]=decision.fit_transform(data["Decision"])

X=data[["Weather","Humidity","Temperature","Wind"]]
Y=data["Decision"]

x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=37)

model=DecisionTreeClassifier(criterion="gini",random_state=0)
model.fit(x_train,y_train)

plt.figure(figsize=(10,10))
plot_tree(model,feature_names=list(X.columns),class_names=model.classes_.astype(str),filled=True)
plt.show()

weather_input = "Sunny"
humidity_input = "High"
temperature_input = "Cool"
wind_input = "Strong"

test_point = [[
    weather.transform([weather_input])[0],
    humidity.transform([humidity_input])[0],
    temperature.transform([temperature_input])[0],
    wind.transform([wind_input])[0]
]]

y_predict=model.predict(test_point)
decision_pred=decision.inverse_transform(y_predict)[0]

print("\nGiven Input:")
print(f" Weather: {weather_input}, Humidity: {humidity_input}, Temperature: {temperature_input}, Wind: {wind_input}")
print("\nPredicted Decision:", decision_pred)

y_test_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_test_pred)
print(f"Accuracy: {accuracy}")

