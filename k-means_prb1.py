import matplotlib.pyplot as plt
import random

# Read the data from the text file
with open('cluster_data.txt', 'r') as file:
    data_points = [line.strip().split('\t') for line in file]

# Convert the data to float values
coordinates = [(float(row[0]), float(row[1])) for row in data_points]

# Calculate Manhattan distance between two points
def manhattan_distance(point1, point2):
    return abs(point1[0] - point2[0]) + abs(point1[1] - point2[1])

# Define the number of star_clustering (k)
k_value = 3

# Initialize centroids randomly
initial_centroids = random.sample(coordinates, k_value)

# Assign each point to the nearest centroid using Manhattan distance
def assign_to_closest(coordinates, initial_centers):
    star_clustering = [[] for _ in range(k_value)]
    for point in coordinates:
        distances = [manhattan_distance(point, center) for center in initial_centroids]
        cluster_index = distances.index(min(distances))
        star_clustering[cluster_index].append(point)
    return star_clustering

# Update centroids based on the median of points in each cluster
def update_centroids(star_clustering):
    return [(sorted([point[0] for point in cluster])[len(cluster)//2],
             sorted([point[1] for point in cluster])[len(cluster)//2]) for cluster in star_clustering]

# Convergence threshold
threshold = 0.001

# Perform k-means clustering with convergence check
for iteration in range(100):
    previous_centers = initial_centroids.copy()
    
    star_clustering = assign_to_closest(coordinates, initial_centroids)
    initial_centroids = update_centroids(star_clustering)
    
    # Check for convergence
    centroid_changes = [manhattan_distance(prev, current) for prev, current in zip(previous_centers, initial_centroids)]
    if all(change < threshold for change in centroid_changes):
        print(f"Converged after {iteration + 1} iterations.")
        break

# Plot the clustered data
colors = ['orange', 'green', 'red']
for i, cluster in enumerate(star_clustering):
    x_vals = [point[0] for point in cluster]
    y_vals = [point[1] for point in cluster]
    plt.scatter(x_vals, y_vals, color=colors[i], label=f'Cluster {i + 1}')

plt.scatter(*zip(*initial_centroids), s=200, color='brown', label='Centroids')
plt.legend()
plt.xlabel('x-coordinate')
plt.ylabel('y-coordinate')
plt.show()
