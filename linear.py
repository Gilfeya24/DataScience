"""import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df=pd.read_csv("studentScores.csv")
print(df)
x=df[['Hours']]
y=df['Scores']
xt,xtest,yt,ytest=train_test_split(x,y,test_size=0.2,random_state=0)
model=LinearRegression()
model.fit(xt,yt)
yp=model.predict(xtest)
plt.scatter(xtest,ytest,color="red",label="actual")
plt.plot(xtest,yp,color="green",label="prdicted")
plt.title("lr")
plt.xlabel("hours")
plt.ylabel("scores")
plt.legend()
plt.show()"""

"""from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score,mean_squared_error

df=sns.load_dataset('titanic')

print(df.head())
df=df[["age","fare"]].dropna()
print(df.head())

x=df[["age"]]
y=df["fare"]
xt,xtest,yt,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(xt,yt)
yp=model.predict(xtest)

r2=r2_score(ytest,yp)
print(r2)
print(mean_squared_error(ytest,yp))
print(model.intercept_)
print(model.coef_[0])

plt.scatter(xtest,ytest,color="green",label="actual")
plt.plot(xtest,yp,color="blue",label="predicted")
plt.legend()
plt.show()"""

"""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
#from mpl_toolkits.mplot3d import Axes3D

df=pd.read_csv("Admission_data.csv")
print(df)
x=df[["Exam1",'Exam2']]
y=df["Admitted"]
xt,xtest,yt,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(xt,yt)
yp=model.predict(xtest)
print(accuracy_score(ytest,yp))
print(confusion_matrix(ytest,yp))
print(classification_report(ytest,yp))

sns.heatmap(confusion_matrix(ytest,yp),annot=True,fmt="d",cmap="Blues")
plt.show()



xrange=np.linspace(x["Exam1"].min(),x["Exam2"].max(),50)
yrange=np.linspace(x["Exam2"].min(),x["Exam2"].max(),50)
xx,yy=np.meshgrid(xrange,yrange)
grid=np.c_[xx.ravel(),yy.ravel()]
probs=model.predict_proba(grid)[:,-1].reshape(xx.shape)

fig=plt.figure(figsize=(10,7))
ax=fig.add_subplot(111,projection="3d")

ax.plot_surface(xx,yy,probs,cmap="coolwarm",alpha=0.6)
ax.scatter(x["Exam1"],x["Exam2"],y,c=y)
plt.tight_layout()
plt.show()"""





"""import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import numpy as np
import pandas as pd

df=pd.read_csv("Admission_data.csv")
x=df[["Exam1"]]
y=df["Admitted"]
xt,xtest,yt,ytest=train_test_split(x,y,test_size=0.2,random_state=0)
model=LogisticRegression()
model.fit(x,y)
yp=model.predict(x)

x_test_vals=np.linspace(x.min(),x.max(),300).reshape(-1,1)
probs=model.predict_proba(x_test_vals)[:,0]

plt.scatter(x,y,color="blue")
plt.plot(x_test_vals,probs)
plt.show()"""

"""import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
import numpy as np
import pandas as pd

data = { 
    'Size': [2126, 2459, 1860, 2294, 2130, 2095, 2724, 2044, 2638, 1121, 1466, 2238, 1330, 
2482, 1087, 2396, 2123, 1871, 2687, 1130, 2685, 2332, 1769, 1343, 2515, 2437, 1805, 
1385, 2215, 1955], 
    'Bedrooms': [1, 1, 4, 2, 2, 1, 4, 1, 1, 3, 3, 3, 2, 4, 4, 4, 4, 3, 2, 2, 3, 2, 3, 4, 3, 4, 4, 1, 3, 1], 
    'Price': [116, 136, 136, 138, 126, 119, 177, 112, 144, 91, 103, 143, 90, 166, 97, 161, 151, 
125, 155, 81, 164, 140, 123, 112, 159, 164, 134, 79, 142, 112] 
}
df=pd.DataFrame(data)
s=df["Size"]
b=df["Bedrooms"]
p=df["Price"]

x=np.column_stack((s,b))
y=df["Price"]
xt,xtest,yt,ytest=train_test_split(x,y,test_size=0.2,random_state=21)
model=LinearRegression()
model.fit(xt,yt)
yp=model.predict(xtest)

xrange=np.linspace(s.min(),s.max(),50)
yrange=np.linspace(b.min(),b.max(),50)
xx,yy=np.meshgrid(xrange,yrange)
grid="""

#svm
from sklearn import svm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

"""x=np.array([[1,1],[2,1],[2,2],[3,2],[4,1],[5,4],[6,5],[6,6],[7,5],[7,6]])
y=np.array([1,1,1,1,1,0,0,0,0,0])"""
x = np.array( 
    [[1, 1], 
     [2, 1], 
     [2, 2], 
     [3, 2], 
     [4, 1], 
     [5, 4], 
     [6, 5], 
     [6, 6], 
     [7, 5], 
     [7, 6]] 
) 
y = np.array([1,1,1,1,1,0,0,0,0,0]) 
clf=svm.SVC(kernel="linear")
clf.fit(x,y)

xx,yy=np.meshgrid(np.linspace(-10,10,500),np.linspace(-10,10,500))
z=clf.decision_function(np.c_[xx.ravel(),yy.ravel()])
z=z.reshape(xx.shape)

fig,ax=plt.subplots()
ax.contour(xx, yy, z, colors='k', levels=[-1,0,1], 
           linestyles=['--','-','--']) 
# Plot data points 
ax.scatter(x[:, 0], x[:, 1], c=y, cmap='coolwarm', 
           s=70, edgecolors='k')
supportpoints=clf.support_vectors_
ax.scatter(supportpoints[:,0],supportpoints[:,1],s=150,edgecolor="k",label="support vectors")

ax.legend()
ax.grid()
plt.show()





