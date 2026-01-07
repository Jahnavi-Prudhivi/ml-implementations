import matplotlib.pyplot as plt
import random
from sklearn.datasets import load_digits
from sklearn.metrics import fowlkes_mallows_score, confusion_matrix
import numpy as np

digits = load_digits()
data = digits.data
true_labels = digits.target  # True labels

k = 10

initial_clusters = random.sample(data.tolist(), k)

initial_clusters = np.array(initial_clusters)

def euclidean_distance(point1, point2):
    return np.linalg.norm(point1 - point2)

def closestTo(data, initial_clusters):
    clusters = [[] for _ in range(k)]
    for point in data:
        distances = np.linalg.norm(initial_clusters - point, axis=1)
        cluster_index = np.argmin(distances)
        clusters[cluster_index].append(point)
    return clusters

def cluster_eval(labels, true_labels):
    fmi = fowlkes_mallows_score(true_labels, labels)
    con = confusion_matrix(true_labels, labels, labels=range(10))
    return fmi, con

def majority_vote(labels):
    return np.argmax(np.bincount(labels))

def update_centroids(clusters):
    cluster_labels = [majority_vote([true_labels[np.where((data == point).all(axis=1))[0][0]] for point in cluster]) for cluster in clusters]
    return cluster_labels, [np.mean(cluster, axis=0) for cluster in clusters]

# Convergence threshold
convergence_threshold = 0.001

# Perform k-means clustering with convergence check
for iteration in range(100):
    previous_centroids = np.copy(initial_clusters)

    clusters = closestTo(data, initial_clusters)
    cluster_labels, initial_clusters = update_centroids(clusters)

    # Check for convergence
    centroid_changes = [euclidean_distance(prev, current) for prev, current in zip(previous_centroids, initial_clusters)]
    if all(change < convergence_threshold for change in centroid_changes):
        print(f"Converged after {iteration + 1} iterations.")
        break

# Display confusion matrix and Fowlkes-Mallows Index
predicted_labels = np.concatenate([np.full(len(cluster), label) for label, cluster in zip(cluster_labels, clusters)])
fmi, con = cluster_eval(predicted_labels, true_labels)
print(f"Fowlkes-Mallows Index: {fmi}")
print("Confusion Matrix:")
print(con)

# Plot the clustered data
fig, ax = plt.subplots(2, 5, figsize=(8, 4))
ax = ax.flatten()

for i, cluster in enumerate(clusters):
    cluster_mean = np.mean(cluster, axis=0)
    cluster_image = cluster_mean.reshape(8, 8)
    ax[i].imshow(cluster_image, cmap='gray')
    ax[i].set_title(f'Cluster {i}, Label: {cluster_labels[i]}')

plt.show()
