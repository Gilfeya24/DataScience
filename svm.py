"""import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# Define your data points
X = np.array([
    [1, 0.5], [1, 1], [1, -0.5], 
    [-0.5, 0.5], [0.5, 0.5], 
    [2, 0], [4, 0], [4.5, 1], 
    [4.5, 0.5], [5, -1], [5.5, 0]
])

# Assign labels (for example, first 6 are class 0, last 5 are class 1)
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Create and fit the SVM model
model = SVC(kernel='linear')  # Linear kernel for simplicity
model.fit(X, y)

# Print support vectors
print("Support Vectors:")
print(model.support_vectors_)
print("Bias (intercept):", model.intercept_)

# Print predicted class for each point
predictions = model.predict(X)
print("\nPredictions for input points:")
for point, pred in zip(X, predictions):
    print(f"Point {point} => Class {pred}")

# Visualize decision boundary
def plot_svm(model, X, y):
    plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap='bwr')
    
    # Plot support vectors
    plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], 
                s=100, facecolors='none', edgecolors='k', label='Support Vectors')
    
    # Create grid to evaluate model
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xx = np.linspace(xlim[0]-1, xlim[1]+1, 500)
    yy = np.linspace(ylim[0]-1, ylim[1]+1, 500)
    YY, XX = np.meshgrid(yy, xx)
    xy = np.vstack([XX.ravel(), YY.ravel()]).T
    Z = model.decision_function(xy).reshape(XX.shape)
    
    # Plot decision boundary and margins
    ax.contour(XX, YY, Z, colors='k', levels=[-1, 0, 1], alpha=0.5,
               linestyles=['--','-','--'])
    
    plt.legend()
    plt.show()
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# Data points
X = np.array([
    [1, 0.5], [1, 1], [1, -0.5], 
    [-0.5, 0.5], [0.5, 0.5], 
    [2, 0], [4, 0], [4.5, 1], 
    [4.5, 0.5], [5, -1], [5.5, 0]
])
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Convert labels to -1 and +1 for SVM formula
y_svm = np.where(y == 0, -1, 1)

# Train linear SVM
model = SVC(kernel='linear')
model.fit(X, y_svm)

# Support vectors and dual coefficients
sv = model.support_vectors_
dual_coef = model.dual_coef_[0]
intercept = model.intercept_[0]

print("Support Vectors:\n", sv)
print("Dual Coefficients (alpha*y):\n", dual_coef)
print("Intercept (bias):", intercept)

# Compute weight vector explicitly: w = sum(alpha_i * y_i * x_i)
w = np.sum((dual_coef[:, np.newaxis] * sv), axis=0)
print("Weight vector w:", w)

# Hyperplane equation
print(f"Hyperplane equation: {w[0]:.3f}*x + {w[1]:.3f}*y + {intercept:.3f} = 0")

# Plot points and support vectors
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', s=50)
plt.scatter(sv[:,0], sv[:,1], facecolors='none', edgecolors='k', s=100, label='Support Vectors')

# Plot hyperplane
if w[1] != 0:
    x_plot = np.linspace(min(X[:,0])-1, max(X[:,0])+1, 500)
    y_plot = -(w[0]*x_plot + intercept)/w[1]
    plt.plot(x_plot, y_plot, 'k-', linewidth=2, label='Hyperplane')
else:
    # Vertical line
    x0 = -intercept / w[0]
    plt.axvline(x=x0, color='k', linewidth=2, label='Hyperplane')

plt.legend()
plt.title("SVM Hyperplane from Support Vectors and α coefficients")
plt.show()


plot_svm(model, X, y)
