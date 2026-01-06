import math

# Step 1: Dataset — [feature1, feature2, label]
dataset = [
    [8.0, 160.0, 'A'],
    [6.2, 170.0, 'A'],
    [7.2, 168.0, 'B'],
    [8.2, 155.0, 'B']
]

# Step 2: Function to calculate Euclidean distance (your version)
def euclidean_distance(point1, point2):
    distance = 0.0
    for i in range(len(point1) - 1):
        distance += (point1[i] - point2[i]) ** 2
    return math.sqrt(distance)

# Step 3: Compute all distances
def compute_distances(dataset, test_point):
    distances = []
    for data_point in dataset:
        dist = euclidean_distance(data_point, test_point + [''])  
        distances.append((data_point, dist))
    distances.sort(key=lambda x: x[1])

    # Print all distances
    print("Distances from test point:")
    for dp, d in distances:
        print(f"  Point: {dp[:-1]}, Label: {dp[-1]}, Distance: {d:.2f}")
    return distances

# Step 4: Predict for given k (returns prediction + neighbors)
def predict_classification(distances, k):
    neighbors = [distances[i][0] for i in range(k)]
    output_values = [row[-1] for row in neighbors]
    prediction = max(set(output_values), key=output_values.count)
    return prediction, neighbors

# Step 5: Test data
test_data = [7.4, 114.0]

# Step 6: Compute all distances
distances = compute_distances(dataset, test_data)

# Step 7: Predictions for k = 1 and k = 3
final_prediction = None
for k in [1, 3]:
    prediction, neighbors = predict_classification(distances, k)
    print(f"\nFor k = {k}:")
    print("Nearest Neighbors:")
    for n in neighbors:
        print(f"  Point: {n[:-1]}, Label: {n[-1]}")
    print(f"Predicted Class: {prediction}")

    if k == 3:
        final_prediction = prediction

# Step 8: Final overall prediction (for k=3)
print(f"\nFinal Predicted Class (based on k=3): {final_prediction}")
