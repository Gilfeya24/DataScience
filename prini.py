import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
data={
    "x":[4,8,13,7],
    "y":[11,4,5,14]
}
df=pd.DataFrame(data)
xx=df["x"]
yy=df["y"]
x_mean=np.mean(xx)
y_mean=np.mean(yy)
x_std=np.std(xx)
y_std=np.std(yy)

cov=[]
n=len(xx)
cov.append([np.sum((xx-x_mean)*(xx-x_mean))/(n-1),np.sum((xx-x_mean)*(yy-y_mean))/(n-1)])
cov.append([np.sum((yy-y_mean)*(xx-x_mean))/(n-1),np.sum((yy-y_mean)*(yy-y_mean))/(n-1)])

for i in range(2):
    for j in range(2):
        cov[i][j]=cov[i][j].item()
print("con matrix\n",cov)

evalues,evectors=np.linalg.eig(cov)
sindex=np.argsort(evalues)[::-1]
evalues=evalues[sindex]
evectors=evectors[:,sindex]

print("eigen values",evalues[0])
print('eigen vectrs',evectors[:,0])

v1=np.array(evectors[:,0])
print("v1", v1)

x_new=np.column_stack((xx-x_mean,yy-y_mean))
nd=np.dot(x_new,v1)
print("new data",nd)

plt.figure()
plt.scatter(xx,yy,color="blue",label="before pca")
for i in range(len(xx)):
    plt.text(xx[i],yy[i],f'({xx[i]},{yy[i]})',ha="right")
plt.title("before pca")


t=np.linspace(-10,10,100)
plt.plot(t*v1[0]+x_mean,t*v1[1]+y_mean,color="red",label="first")

v2=np.array(evectors[:,1])
plt.plot(t*v2[0]+x_mean,t*v2[1]+y_mean,color="green",label="second")

x_recon=nd*v1[0]+x_mean
y_recon=nd*v1[1]+y_mean
plt.gca().set_aspect('equal',adjustable='box')
plt.scatter(x_recon,y_recon,color='red',label='second')
plt.legend()
plt.show()
