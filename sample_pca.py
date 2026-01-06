import numpy as np
import matplotlib.pyplot as plt

# Step 1: Dataset (2 variables × 4 samples)
X = np.array([[2.5, 0.5, 2.2, 1.9],   # Feature X
              [2.4, 0.7, 2.9, 2.2]])  # Feature Y
n = X.shape[1]  # number of samples

print("Original Dataset:\n", X)

# Step 2: Compute mean using formula mean = (Σ xi)/n
mean_x = np.sum(X[0]) / n
mean_y = np.sum(X[1]) / n
means = np.array([mean_x, mean_y])
print("\nMeans (x̄, ȳ):", means)

# Step 3: Center data: xi' = xi - mean_x , yi' = yi - mean_y
X_centered = np.vstack((X[0] - mean_x, X[1] - mean_y))
print("\nCentered Data:\n", X_centered)

# Step 4: Covariance matrix using formula
# Cov(X,X) = (1/(n-1)) * Σ (xi - mean_x)^2
# Cov(X,Y) = (1/(n-1)) * Σ (xi - mean_x)(yi - mean_y)
cov_xx = np.sum((X[0] - mean_x) * (X[0] - mean_x)) / (n - 1)
cov_yy = np.sum((X[1] - mean_y) * (X[1] - mean_y)) / (n - 1)
cov_xy = np.sum((X[0] - mean_x) * (X[1] - mean_y)) / (n - 1)

cov_matrix = np.array([[cov_xx, cov_xy],
                       [cov_xy, cov_yy]])

print("\nManual Covariance Matrix:\n", cov_matrix)

# Step 5: Eigenvalues using formula for 2×2 matrix
# For matrix [[a, b], [b, d]]:
# λ = ( (a+d) ± sqrt((a-d)^2 + 4b^2) ) / 2
a, b, d = cov_xx, cov_xy, cov_yy
trace = a + d
det = a * d - b * b
discriminant = (a - d)**2 + 4*(b**2)

lambda1 = (trace + np.sqrt(discriminant)) / 2
lambda2 = (trace - np.sqrt(discriminant)) / 2
eigenvalues = np.array([lambda1, lambda2])

print("\nEigenvalues (formula):\n", eigenvalues)

# Step 6: Eigenvectors using formula
# Solve (A - λI)u = 0 → (a-λ)x + b y = 0 → choose x=1, solve for y
def eigenvector_for_lambda(lmbd):
    if b != 0:
        x = 1
        y = -(a - lmbd) / b
    else:  # diagonal matrix case
        x, y = 1, 0
    vec = np.array([x, y])
    # Normalize: u = u / sqrt(x^2 + y^2)
    norm = np.sqrt(np.sum(vec**2))
    return vec / norm

evec1 = eigenvector_for_lambda(lambda1)
evec2 = eigenvector_for_lambda(lambda2)
eigenvectors = np.column_stack((evec1, evec2))

print("\nEigenvectors (normalized):\n", eigenvectors)

# Step 7: Project data onto first principal component
pc1 = evec1  # eigenvector for largest eigenvalue
projections_1d = []
for k in range(n):
    # Formula: projection = xi'*ux + yi'*uy
    proj = X_centered[0, k]*pc1[0] + X_centered[1, k]*pc1[1]
    projections_1d.append(proj)
projections_1d = np.array(projections_1d)

print("\nProjections onto PC1 (1D values):\n", projections_1d)

# Step 8: Reconstruct approximate data from 1D projection
# x' ≈ proj*ux , y' ≈ proj*uy , then add mean back
X_reconstructed = []
for proj in projections_1d:
    x_new = proj * pc1[0] + mean_x
    y_new = proj * pc1[1] + mean_y
    X_reconstructed.append([x_new, y_new])
X_reconstructed = np.array(X_reconstructed).T

print("\nReconstructed Data from 1D:\n", X_reconstructed)

# Step 9: Visualization
plt.figure(figsize=(6,6))
plt.scatter(X_centered[0], X_centered[1], c='blue', label="Centered Data")
# PC1 line
t = np.linspace(-3, 3, 50)
line = np.outer(pc1, t)
plt.plot(line[0], line[1], 'r', label="PC1")
# Projected points
proj_points = np.outer(projections_1d, pc1)
plt.scatter(proj_points[:,0], proj_points[:,1], c='orange', label="Projected on PC1")
plt.axhline(0, color='gray', linestyle='--')
plt.axvline(0, color='gray', linestyle='--')
plt.legend()
plt.grid(True)
plt.title("Manual PCA with Formulas (2×4 → 1D)")
plt.show()
