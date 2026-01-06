import numpy as np

#user input matrix
row=int(input("Enter the number of rows of matrix: "))
col=int(input("Enter the number of column of matrix: "))
m1=np.empty((row,col),dtype=int)
print("Enter the elements of matrix 1: ")
for i in range(row):
    for j in range(col):
        m1[i,j]=int(input())
        
m2=np.empty((row,col),dtype=int)
print("Enter the elements of matrix 2: ")
for i in range(row):
    for j in range(col):
        m2[i,j]=int(input())

print("Matrix 1\n",m1)
print("Matrix 2\n",m2)
        
#Transpose of matrix1
t1=np.transpose(m1)
print("Transpose of matrix 1:\n",t1)
t2=m2.T
print("Transpose of matrix 1:\n",t2)
#Addition of matrices
s=np.add(m1,m2)
print("Sum of matrices is: \n",s)
#Subtraction of matrices
sub=np.subtract(m1,m2)
print("Subtraction of matrices\n",sub)
#Multiplication of matrices
mul=np.dot(m1,m2)
print("Product of matrices is: \n",mul)
        
