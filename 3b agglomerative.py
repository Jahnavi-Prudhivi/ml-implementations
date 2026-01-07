import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import confusion_matrix, fowlkes_mallows_score
import numpy as np

# Load digits data
digits = load_digits()
data = digits.data
true_labels = digits.target

k = 10

# Use the entire dataset for clustering
clustering = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(data)
predicted_labels = clustering.labels_

# Handle the case where the number of clusters obtained is less than k
if len(np.unique(predicted_labels)) < k:
    # Less than 10 clusters obtained
    missing_clusters = set(range(k)) - set(np.unique(predicted_labels))
    conf_matrix = confusion_matrix(true_labels, predicted_labels)
    for missing_cluster in missing_clusters:
        conf_matrix = np.insert(conf_matrix, missing_cluster, -1, axis=1)
else:
    # Majority Voting for assigning labels to clusters
    def majority_vote(labels):
        return np.argmax(np.bincount(labels))

    cluster_labels = [majority_vote([true_labels[i] for i, label in enumerate(predicted_labels) if label == cluster]) for cluster in range(k)]

    # Print which cluster is assigned to which label
    for i, label in enumerate(cluster_labels):
        print(f"Cluster {i} is assigned to label {label}")

    # Confusion Matrix
    conf_matrix = confusion_matrix(true_labels, predicted_labels)

print("Confusion Matrix:")
print(conf_matrix)

# Fowlkes-Mallows Index
fm_index = fowlkes_mallows_score(true_labels, predicted_labels)
print(f"Fowlkes-Mallows Index: {fm_index}")

# Plotting
clusters = [[] for _ in range(k)]
for i, label in enumerate(predicted_labels):
    clusters[label].append(data[i])

fig, ax = plt.subplots(2, 5, figsize=(8, 4))
ax = ax.flatten()

for i, cluster in enumerate(clusters):
    cluster_mean = np.mean(cluster, axis=0)
    cluster_image = cluster_mean.reshape(8, 8)
    ax[i].imshow(cluster_image, cmap='gray')
    ax[i].set_title(f'Cluster {i}, Label: {cluster_labels[i]}')

plt.show()
