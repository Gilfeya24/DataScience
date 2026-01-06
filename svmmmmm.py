import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

X = np.array(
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

# Train SVM
clf = svm.SVC(kernel='linear')
clf.fit(X, y)

"""#Hyperplane coefficients
w = clf.coef_[0]
b = clf.intercept_[0]
print(b)
print(f"Hyperplane: {w[0]:.2f}*x1 + {w[1]:.2f}*x2 + {b:.2f} = 0")"""

# Grid for plotting
xx, yy = np.meshgrid(np.linspace(-10, 10, 500),
                     np.linspace(-10, 10, 500))
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig, ax = plt.subplots()

# Plot decision boundary and margins
ax.contour(xx, yy, Z, colors='k', levels=[-1,0,1],
           linestyles=['--','-','--'])

# Plot data points
ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm',
           s=70, edgecolors='k')

# Custom support vectors
support_points = clf.support_vectors_
ax.scatter(support_points[:, 0], support_points[:, 1],
           s=150, facecolors='none', edgecolors='k', label='Support Vectors')

# Coordinate plane
ax.axhline(0, color='black', linewidth=1.5)
ax.axvline(0, color='black', linewidth=1.5)
# Grid
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)
ax.set_xticks(np.arange(-10, 11, 1))
ax.set_yticks(np.arange(-10, 11, 1))
ax.grid(which='both', color='gray', linestyle='--', linewidth=0.5)
ax.minorticks_on()
ax.grid(which='minor', color='lightgray', linestyle=':', linewidth=0.3)
# Labels
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title("SVM Decision Boundary with Support Vectors")

ax.legend()
plt.show()
