import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from mpl_toolkits.mplot3d import Axes3D

# load the dataset from csv file
df=pd.read_csv("Admission_data.csv")
print("\nDataset\n",df)

X=df[["Exam1","Exam2"]]
y=df["Admitted"]

#train and test the model
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)

y_predict=model.predict(x_test)

#evalution
acc=accuracy_score(y_test,y_predict)
print("\nAccuracy: ",acc)
print("\nConfusion matrix:\n ",confusion_matrix(y_test,y_predict))
print("\nClassification report: \n",classification_report(y_test,y_predict))

new_score=[[76,56]]
pred=model.predict(new_score)
print("\nAdmitted Prdication(1=Admiited,0=Not Admitted):",pred[0])

#visualize confusion matrix
sns.heatmap(confusion_matrix(y_test,y_predict),annot=True,fmt="d",cmap="Blues")
plt.title("Cofusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


#model.fit(X,y)
x_range=np.linspace(X['Exam1'].min(),X['Exam1'].max(),50)
y_range=np.linspace(X['Exam2'].min(),X['Exam2'].max(),50)
xx,yy=np.meshgrid(x_range,y_range)
grid=np.c_[xx.ravel(),yy.ravel()]
probs=model.predict_proba(grid)[:, 1].reshape(xx.shape)

# Create 3D plot
fig=plt.figure(figsize=(10,7))
ax=fig.add_subplot(111,projection='3d')

# Plot surface (predicted probability)
ax.plot_surface(xx, yy, probs, cmap='coolwarm', alpha=0.6)

# Plot actual data points
ax.scatter(X['Exam1'],X['Exam2'],y,c=y,cmap='bwr',edgecolor='k')

# Labels and title
ax.set_xlabel('Exam1 Score')
ax.set_ylabel('Exam2 Score')
ax.set_zlabel('Probability of Admission')
ax.set_title('3D Logistic Regression Surface')

plt.tight_layout()
plt.show()

