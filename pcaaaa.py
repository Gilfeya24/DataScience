import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data={
    "x":[4,8,13,7],
    "y":[11,4,5,14]
}
'''df=pd.read_csv("student_height.csv")
X=df["Height (cm)"]
Y=df["Weight (kg)"]'''
df=pd.DataFrame(data)
X=df['x']
Y=df['y']
x_mean=np.mean(X)
x_dev=np.std(X)
y_mean=np.mean(Y)
y_dev=np.std(Y)
'''
X=(X-x_mean)/x_dev     #standardize
Y=(Y-y_mean)/y_dev     #standardize
'''
print(X)
print(Y)

cov_matrix=[]
n=len(X)
cov_matrix.append([np.sum( (X-x_mean) * (X-x_mean) )/(n-1), np.sum( (X-x_mean) * (Y-y_mean) )/(n-1)])
cov_matrix.append([np.sum( (Y-y_mean) * (X-x_mean) )/(n-1), np.sum( (Y-y_mean) * (Y-y_mean) )/(n-1)])
for i in range(2):
    for j in range(2):
        cov_matrix[i][j]=cov_matrix[i][j].item()
print("cov",cov_matrix)

eigenvalues,eigenvectors=np.linalg.eig(cov_matrix)

sorted_index=np.argsort(eigenvalues)[::-1]     #calculate index in sorted manner descending
eigenvalues=eigenvalues[sorted_index]          #assign in sorted order descending
eigenvectors=eigenvectors[:,sorted_index]

print("eigenvalues: ",eigenvalues[0])
print("eigenvectors: ")
print(eigenvectors[:,0])

V1=np.array(eigenvectors[:,0])

X_new=np.column_stack((X-x_mean,Y-y_mean))
New_Data=np.dot(X_new,V1)
print("New data after PCA: ",New_Data)

plt.figure()
plt.scatter(X,Y,color="blue",label="before PCA")
for i in range(len(X)):
    plt.text(X[i], Y[i], f'({X[i]}, {Y[i]})', fontsize=9, color='black', ha='right')
plt.title("Before PCA")

#plotting eigenvectors; equation of line y=tx+mean
t=np.linspace(-10,10,100)
plt.plot(t*V1[0]+x_mean,t*V1[1]+y_mean,color="red",label="First Principal Component")

V2=np.array(eigenvectors[:,1])
plt.plot(t*V2[0]+x_mean,t*V2[1]+y_mean,color="green",label="Second Principal Component")


#data reconstructed=data reduced*eigenvector transpose + mean matrix; do seperate for x and y
x_reconstructed=New_Data*V1[0]+x_mean
y_reconstructed=New_Data*V1[1]+y_mean

plt.scatter(x_reconstructed,y_reconstructed,color="red",label="After PCA")
plt.gca().set_aspect('equal', adjustable='box')
plt.legend()
plt.show()
