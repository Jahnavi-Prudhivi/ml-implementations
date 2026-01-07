import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import fowlkes_mallows_score, confusion_matrix
import numpy as np
import random

# Load digits data
digits = load_digits()
data = digits.data.tolist()

k = 10

# Randomly select initial clusters
initial_clusters = random.sample(data, k)

# Affinity Propagation clustering
clustering = AffinityPropagation(damping=0.9, preference=-50, max_iter=500, random_state=42).fit(initial_clusters)
labels = clustering.predict(data)

# Extract exemplars from initial clusters
exemplars = [initial_clusters[idx] for idx in clustering.cluster_centers_indices_]

# Create clusters based on labels
clusters = [[] for _ in range(len(set(labels)))]
for i, label in enumerate(labels):
    clusters[label].append(data[i])

# Plotting exemplars
fig, ax = plt.subplots(2, 5, figsize=(8, 4))
ax = ax.flatten()

for i, exemplar in enumerate(exemplars):
    exemplar_image = np.array(exemplar).reshape(8, 8)
    ax[i].imshow(exemplar_image, cmap='gray')
    ax[i].set_title(f'Cluster {i}')

plt.show()

# Create a list to represent the majority digit in each cluster
majority_digits = [np.argmax(np.bincount(digits.target[np.where(labels == cluster)])) for cluster in range(len(clusters))]

# Print which cluster is assigned to which label
for i, digit in enumerate(majority_digits):
    print(f"Cluster {i} is assigned to label {digit}")

# Assign each data point to the majority digit cluster
predicted_labels = [majority_digits[label] for label in labels]

# Report the 10x10 confusion matrix
conf_mat = confusion_matrix(digits.target, predicted_labels, labels=range(10))

# Calculate the accuracy using the Fowlkes-Mallows index
fmi = fowlkes_mallows_score(digits.target, predicted_labels)

print("\nConfusion Matrix:")
print(conf_mat)
print("\nFowlkes-Mallows Index:", fmi)
