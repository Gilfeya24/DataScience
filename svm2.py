import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

# Data points
X = np.array([
    [1, 0.5], [1, 1], [1, -0.5], [-0.5, 0.5], [0.5, 0.5],
    [2, 0], [4, 0], [4.5, 1], [4.5, 0.5], [5, -1], [5.5, 0]
])
y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

# Train SVM
clf = svm.SVC(kernel='linear')
clf.fit(X, y)

 #Hyperplane coefficients
w = clf.coef_[0]
b = clf.intercept_[0]
print(b)
print(f"Hyperplane: {w[0]:.2f}*x1 + {w[1]:.2f}*x2 + {b:.2f} = 0")

# Grid for plotting
xx, yy = np.meshgrid(np.linspace(-10, 10, 500),
                     np.linspace(-10, 10, 500))
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig, ax = plt.subplots()

# Plot decision boundary and margins
ax.contour(xx,yy,Z, colors='k', levels=[1],
           linestyles=[ '--'])

# Plot data points
ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm',
           s=70, edgecolors='k')

# Custom support vectors
support_points = np.array([[2, 0], [4, 0]])
ax.scatter(support_points[:, 0], support_points[:, 1],
           s=150, facecolors='none', edgecolors='k', label='Support Vectors')

# Coordinate plane
ax.axhline(0, color='black', linewidth=1.5)
ax.axvline(0, color='black', linewidth=1.5)

# +3 hyperplane for comparison
#x_vals = np.linspace(-10, 10, 200)
#y_plus3 = (-w[0] * x_vals - b + 3) / w[1]
#ax.plot(x_vals, y_plus3, 'g--', linewidth=2, label='+3 hyperplane')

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

# Show hyperplane equation on plot
#eq_text = f"{w[0]:.2f}x1 + {w[1]:.2f}x2 + {b:.2f} = 0"
#ax.text(0, 9, eq_text, fontsize=10, color="blue")

ax.legend()
#ax.set_aspect('equal', adjustable='box')

plt.show()
