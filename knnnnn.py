

import numpy as np
from collections import Counter

def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((np.array(point1) - np.array(point2))**2))

def knn_predict(training_data, training_labels, test_point, k):
    distances = []
    for i in range(len(training_data)):
        dist = euclidean_distance(test_point, training_data[i])
        distances.append((dist, training_labels[i], training_data[i]))  # Added training point
    distances.sort(key=lambda x: x[0])
    print("Distance for test points:")
    for dist, d, point in distances:
        print(f" Point: {point}, Label: {d[:]}, Distance: {dist:.2f}")
    k_nearest_labels = [label for _, label, _ in distances[:k]]
    return Counter(k_nearest_labels).most_common(1)[0][0]

training_data = [[8, 160], [6.2, 170], [7.2, 168], [8.2, 155]]
training_labels = ['Action', 'Action', 'Comedy', 'Comedy']
test_point = [7.4, 114]  
k = 3

prediction = knn_predict(training_data, training_labels, test_point, k)
print("\nPredicted class:", prediction)
