"""#frutifizz
import matplotlib.pyplot as plt
import random
from collections import Counter

fla=["mango","grapes","berry","pineapple"]
pri=[20,40,30]
buy=["taste","price","packaging","brand"]

def simulate(n=1000):
    flavourChoice=random.choices(fla,weights=[40,30,20,10],k=n)
    priceChoice=random.choices(pri,weights=[30,20,10],k=n)
    buyChoice=random.choices(buy,weights=[40,30,20,10],k=n)
    print(flavourChoice)
    print(priceChoice)
    print(buyChoice)
    return flavourChoice,priceChoice,buyChoice

def anaylaze(fla,pri,buy):
    flaCount=Counter(fla)
    priCount=Counter(pri)
    buyCount=Counter(buy)
    print(flaCount,"\n",priCount,"\n",buyCount)
    return flaCount,priCount,buyCount

def plotbarchart(data,title,xlabel,ylabel):
    items=list(data.keys())
    values=list(data.values())
    plt.bar(items,values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()

flaChoice,priChoice,buyChoice=simulate()
flaCount,priCount,buyCount=anaylaze(flaChoice,priChoice,buyChoice)
plotbarchart(flaCount,"flavou preferences","flavor","number")
plotbarchart(priCount,"price preferences","price","number")
plotbarchart(buyCount,"factors preferences","factors","number")
"""


"""#case study 2 disease outbreak
import matplotlib.pyplot as plt
import random
from collections import Counter
tp=1000
infected=10
recovered=0
irate=0.1
rrate=0.05
days=60
susceptible=tp-infected

slist=[]
ilist=[]
rlist=[]

for i in range(days):
    newi=irate*infected*susceptible/tp
    newr=rrate*infected
    susceptible=susceptible-newi
    infected=infected+newi-newr
    recovered=recovered+newr
    slist.append(susceptible)
    ilist.append(infected)
    rlist.append(recovered)

print(slist,ilist,rlist)
plt.plot(slist,label="sus")
plt.plot(ilist)
plt.plot(rlist)
plt.xlabel("days")
plt.ylabel("no")
plt.legend()
plt.show()
"""
    
"""#ubran traffic survey
import random
from collections import Counter
import pandas as pd
mt=["car","bike","cycle","walk"]
tc=["morning","afternoon","evening","night"]
de=["trafficjam","signal wait","road work","none"]
sl=["low","medium","high"]

def simulate(n=100):
    data={
    "mode":random.choices(mt,k=n),
    "time":random.choices(tc,k=n),
    "delay":random.choices(de,k=n),
    "satlevel":random.choices(sl,k=n),
    }
    df=pd.DataFrame(data)
    print(df)
    return df

def anaylse(df):
    print("max mode:",df["mode"].value_counts().idxmax())
    delaydf=df[df["delay"]!="none"]
    print("delay time: ",delaydf["time"].value_counts().idxmax())
    delay_sat=df.groupby('delay')["satlevel"].value_counts().unstack().fillna(0)
    ma=delay_sat["high"].idxmax()
    print("max delay sat: ",ma)
    print("delay_sat: \n",delay_sat)
    return delay_sat
df=simulate()
delay_sat=anaylse(df)
"""


"""#naive bayes
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,precision_score,recall_score,classification_report
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

data=[
    "India is my country, and ",
    "all Indians are my brothers and sisters.",
    "I love my country, and I am proud of its rich",
    "and varied heritage.",
    "I shall always strive to be worthy of it.",
    "I shall give my parents, teachers and all elders respect and",
    "treat everyone with courtesy.",
    "To my country and my people,",
    "I pledge my devotion.",
    "In their well-being and prosperity alone, lies my happiness."
    ]
labels=[1,1,1,0,0,0,1,1,0,0]

vectorizer=CountVectorizer()
X=vectorizer.fit_transform(data)

xtrain,xtest,ytrain,ytest=train_test_split(X,labels,test_size=0.3,random_state=42)
nb=MultinomialNB()
nb.fit(xtrain,ytrain)
y_pred=nb.predict(xtest)

print("acc: ",accuracy_score(ytest,y_pred))
print("precision: ",precision_score(ytest,y_pred))
print("recall: ",recall_score(ytest,y_pred))
print("report:\n",classification_report(ytest,y_pred))
"""

"""#svm
import matplotlib.pyplot as plt
from sklearn import svm
import numpy as np

x=np.array([[1,1],[2,1],[2,2],[3,2],[4,1],[5,4],[6,5],[6,6],[7,5],[7,6]])
labels=np.array([1,1,1,1,1,0,0,0,0,0])
clf=svm.SVC(kernel="linear")
clf.fit(x,labels)

xx,yy=np.meshgrid(np.linspace(-10,10,500),np.linspace(-10,10,500))
z=clf.decision_function(np.c_[xx.ravel(),yy.ravel()])
z=z.reshape(xx.shape)
fig,ax=plt.subplots()
ax.contour(xx,yy,z,levels=[-1,0,1],linestyles=["--","-","--"])
ax.scatter(x[:,0],x[:,1],c=labels,cmap="coolwarm")
support_points=clf.support_vectors_
print(support_points)
ax.scatter(support_points[:,0],support_points[:,1],label="support vector")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("svm decision boundary")
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_xticks(np.arange(-10,11,1))
ax.set_yticks(np.arange(-10,11,1))
ax.minorticks_on()
ax.grid()
ax.legend()
plt.show()"""

"""#knn
import numpy as np
from collections import Counter

def euclidean_distance(point1,point2):
    return np.sqrt(np.sum(np.array(point1)-np.array(point2))**2)
def knn(training_data,training_labels,testing_data,k):
    distance=[]
    for i in range(len(training_data)):
        d=euclidean_distance(testing_data,training_data[i])
        distance.append((d,training_data[i],training_labels[i]))
    distance.sort(key=lambda x:x[0])
    print("distance for test points")
    for d,data,label in distance:
        print(d,data[:],label)
    knn=[]
    for i in range(k):
        knn.append(distance[i][2])
    return Counter(knn).most_common(1)[0][0]
training_data = [[8, 160], [6.2, 170], [7.2, 168], [8.2, 155]] 
training_labels = ['Action', 'Action', 'Comedy', 'Comedy'] 
test_point = [7.4, 114]   
k = 3
predict=knn(training_data,training_labels,test_point,k)
print(predict)
"""

"""#matrix
import numpy as np

#matrix=np.array([[1,2,3],[4,5,6]])
r=int(input("enter the no of row: "))
c=int(input("enter the no of col: "))
matrix1=np.empty((r,c),dtype=int)
for i in range(r):
    for j in range(c):
        matrix1[i][j]=int(input())
print(matrix1)
mean=np.mean(matrix1)
print("mean: ",mean)
med=np.median(matrix1)
print("med: ",med)
std=np.std(matrix1)
print(std)

matrix2=np.empty((r,c),dtype=int)
for i in range(r):
    for j in range(c):
        matrix2[i][j]=int(input())
print(matrix2)
print("add\n",np.add(matrix1,matrix2))
print("sub\n",np.subtract(matrix1,matrix2))
print("mul: \n",np.dot(matrix1,matrix2))
print("transpose: \n",np.transpose(matrix1))
print("transpose: \n",matrix2.T)

m=np.random.randint(0,101,size=(4,4))
print(m)
print("max:",np.max(m))
print("min: ",np.min(m))
        
 """

#decision tree
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.preprocessing import LabelEncoder

sampleData={
    "Weather":['Sunny','Sunny','Cloudy','Rain','Rain','Rain','Cloudy','Sunny','Sunny','Rainy','Sunny','Cloudy','Cloudy','Rainy'],
    'Humidity':['High','High','High','High','Normal','Normal','Normal','High','Normal','Normal','Normal','High',' Normal','High'], 
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Cool','Mild','Cool','Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak','Strong', 'Strong', 'Weak', 'Strong'], 
    'Decision': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No'] 
}
df=pd.DataFrame(sampleData)
print(df)

w=LabelEncoder()
h=LabelEncoder()
t=LabelEncoder()
w=LabelEncoder()
d=LabelEncoder()

df["Weather"]=w.fit_transform(df["Weather"])
df["Humidity"]=h.fit_transform(df["Humidity"])
df["Temperature"]=t.fit_transform(df["Temperature"])
df["Wind"]=w.fit_transform(df["Wind"])
df["Decision"]=d.fit_transform(df["Decision"])

x=df[['Weather','Humidity','Temperature','Wind']]
y=df['Decision']
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=37)
model=DecisionTreeClassifier()
model.fit(xtrain,ytrain)

win="Sunny"
hin="High"
tin="Cool"
win="Strong"

plot_tree(model,feature_names=['Weather','Humidity','Temperature','Wind'],class_names=['Yes','No'],filled=True)

plt.show()




""" #csv
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data={
    "name":["aaa","bbb","ccc","ddd","eee"],
    "marks":[25,34,23,32,28],
    "subjects":["maths","hindi","english","science","social"],
    }
df=pd.DataFrame(data)
#print(df)

df.to_csv("stu.csv",index=False)
dfcsv=pd.read_csv("stu.csv")
print(dfcsv)

sortl=dfcsv.apply(sorted,axis=0)
print("sorted \n",sortl)
print("sorted\n",sortl[::-1])
sns.barplot(x="name",y="marks",hue="subjects",data=dfcsv)
plt.tight_layout()
plt.show()
"""

"""import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df=pd.read_csv("extexam.csv")
print(df)

x=df[["hours"]]
y=df["score"]

xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=0)
model=LinearRegression()
model.fit(xtrain,ytrain)
y_pred=model.predict(xtest)
print(y_pred)

plt.figure()
plt.scatter(xtest,ytest,label="actual")
plt.plot(xtest,y_pred,color="red",label="predict")

plt.legend()
"""
plt.show()
