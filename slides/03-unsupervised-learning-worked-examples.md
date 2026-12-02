---
marp: true
theme: default
size: 16:9
paginate: true
style: |
  section { background: #f6f8fc; color: #192a43; font-family: Arial, sans-serif; font-size: 28px; padding: 65px 84px; }
  h1, h2 { color: #154b69; }
  h2 { font-size: 47px; }
  strong { color: #11685d; }
  blockquote { color: #22506a; border-left: 5px solid #36a793; }
  pre { font-size: 21px; }
  table { font-size: 23px; }
  section.lead { background: #15334c; color: #e8f3ff; }
  section.lead h1 { color: #f8fcff; }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Unsupervised Learning and Preprocessing

Chapter 3 · *Introduction to Machine Learning with Python*

A hands-on scikit-learn lesson with wine, handwritten digits, and two moons.

<!-- Ask students to recall what X and y represent in supervised learning. -->

---

## Set up the demos

Run the Python cells in order in a notebook.

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True, as_frame=True)
print(X.shape)
print(X[["alcohol", "proline"]].describe().round(2))
```

Expect **178 rows and 13 features**. If needed, install dependencies with `%pip install scikit-learn matplotlib`. Compare the two columns’ ranges. We’ll use features to build representations and use labels later to check results.

---

## Plot two raw features

```python
columns = ["alcohol", "proline"]
raw = X[columns]
plt.scatter(raw["alcohol"], raw["proline"], s=14)
plt.xlabel("Alcohol")
plt.ylabel("Proline")
plt.show()
```

Which column changes more in its original units? A distance-based model can give that column more influence. Try scaling the columns and comparing the axes.

---

## Alcohol and proline in their original units

![w:760 Alcohol and proline in their original units](../images/ch03-wine-raw.png)

Each dot is one wine. Compare the scales on the two axes.

---

## Compare four transforms on the same rows

```python
from sklearn.preprocessing import (
    MinMaxScaler, Normalizer, RobustScaler, StandardScaler,
)

print(raw.head(3).round(2))
for transform in [StandardScaler(), MinMaxScaler(),
                  RobustScaler(), Normalizer()]:
    values = transform.fit_transform(raw)
    print(type(transform).__name__, values[:3].round(3))
```

The first three transform **columns** using statistics from the fitted rows. The normalizer divides each row by its own Euclidean norm.

---

## The same wine rows after four transforms

![w:960 Scatter plots of transformed alcohol and proline for StandardScaler, MinMaxScaler, RobustScaler, and Normalizer](../images/ch03-wine-four-transforms.png)

Compare the tick values. The first three rescale each feature independently. Normalizer puts each row on the unit circle.

---

## Check what each transform learned

```python
import numpy as np

standard = StandardScaler().fit_transform(raw)
minmax = MinMaxScaler().fit_transform(raw)
unit_rows = Normalizer().fit_transform(raw)

print(standard.mean(axis=0).round(3))  # near [0, 0]
print(standard.std(axis=0).round(3))   # [1, 1]
print(minmax.max(axis=0))              # near [1, 1]
print(np.linalg.norm(unit_rows, axis=1)[:3])  # [1, 1, 1]
```

Here we inspect a dataset. For a held-out score, split first and learn column statistics from training rows only.

---

## Try scaling an outlier

```python
values = np.array([[10], [20], [30], [40], [1000]])
for scaler in [StandardScaler(), RobustScaler()]:
    scaled = scaler.fit_transform(values).ravel()
    print(type(scaler).__name__, scaled.round(2))
```

Compare the spacing among the first four values. The outlier affects the mean and standard deviation. `RobustScaler` uses the median and interquartile range, so the central values keep more separation in this example.

---

## Fit on training data, transform both splits

Training durations range from 10 to 50 minutes. A test trip lasts 60 minutes.

Using the training scale, its value is **(60 − 10) / (50 − 10) = 1.25**.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform([[10], [30], [50]])
test_scaled = scaler.transform([[60]])
```

Refitting on the test set changes the coordinate system and leaks test information.

---

## Does scaling help a classifier?

Compare the same RBF SVM on the same held-out split.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
split = train_test_split(X, y, stratify=y, random_state=0)
X_train, X_test, y_train, y_test = split
for model in [SVC(), make_pipeline(StandardScaler(), SVC())]:
    model.fit(X_train, y_train)
    print(round(model.score(X_test, y_test), 3))
```

The two numbers are test accuracies. Compare them to see how scaling changes the SVM on this split.

<!-- The RBF kernel depends on distances. The pipeline fits the scaler only on training rows, including within each fold when cross-validating. -->

---

<!-- _class: lead -->

# Represent the same data with fewer features

PCA · NMF · t-SNE

---

## Plot wine samples in two PCA coordinates

```python
from sklearn.decomposition import PCA

wine_scaled = StandardScaler().fit_transform(X)
pca_view = PCA(n_components=2)
wine_xy = pca_view.fit_transform(wine_scaled)
plt.scatter(*wine_xy.T, c=y, cmap="viridis", s=16)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()
```

PCA finds directions of high variance using the 13 features. The labels color the points after fitting. Where do wine classes overlap in this view?

---

## Wine samples in the first two principal components

![w:760 Wine samples in the first two principal components](../images/ch03-wine-pca.png)

Colors show the known wine classes. Look for overlap between colors.

---

## PCA in code · compress and reconstruct

Continue with the wine train/test split from the SVM demo.

```python
from sklearn.decomposition import PCA

scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_test_scaled = scale.transform(X_test)

pca = PCA(n_components=2)
Z_train = pca.fit_transform(X_train_scaled)
Z_test = pca.transform(X_test_scaled)
X_test_approx = scale.inverse_transform(pca.inverse_transform(Z_test))
print(pca.explained_variance_ratio_.round(3))
```

Use the component weights to interpret the axes. Use the reconstruction to inspect information lost.

<!-- Each row of components_ is one direction in the scaled feature space. Component signs are arbitrary. -->

---

## NMF learns additive components

Suppose each row counts grocery items in a basket.

**Baskets × products ≈ (baskets × components) · (components × products)**

- Each component contains nonnegative weights for products.
- Each basket combines components with nonnegative weights.
- A component might emphasize pasta and canned tomatoes. Treat that interpretation as a hypothesis.

```python
from sklearn.decomposition import NMF

baskets = [[4, 3, 0, 0], [3, 4, 0, 0],
           [0, 0, 4, 3], [0, 0, 3, 4], [2, 2, 2, 2]]
nmf = NMF(n_components=2, init="nndsvda", random_state=0)
weights = nmf.fit_transform(baskets)
parts = nmf.components_
print(parts.round(2))
print(weights[-1].round(2))
```

---

## Inspect the images before embedding them

```python
from sklearn.datasets import load_digits

digits = load_digits()
print(digits.images.shape, digits.data.shape)
fig, axes = plt.subplots(1, 5, figsize=(8, 2))
for ax, image in zip(axes, digits.images):
    ax.imshow(image, cmap="gray")
    ax.axis("off")
plt.show()
```

Each image has **8 × 8 pixels**. Flattening gives **64 features** per image. The next cell uses t-SNE to map nearby pixel patterns into a two-dimensional view.

---

## Five handwritten digit images

![w:1000 Five handwritten digit images](../images/ch03-digits-samples.png)

The same digits enter t-SNE as rows of 64 pixel values.

---

## Visualize digit neighborhoods

Fit using pixel values. Use digit labels only to color the result.

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

X_digits, digit = load_digits(return_X_y=True)
embedding = TSNE(
    n_components=2, perplexity=30, init="pca", random_state=0
).fit_transform(X_digits)
plt.scatter(*embedding.T, c=digit, cmap="tab10", s=8)
plt.colorbar(ticks=range(10))
plt.show()
```

Rerun with `perplexity=5`. Compare which local groups persist. Inspect digit images near an overlap.

---

## t-SNE embedding of the handwritten digits

![w:760 t-SNE embedding of the handwritten digits](../images/ch03-digits-tsne.png)

Each point represents an image. Look for neighborhoods with mixed colors.

---

<!-- _class: lead -->

# Group observations

k-means · Agglomerative clustering · DBSCAN

---

## k-means alternates two steps

1. Assign each point to its nearest centroid.
2. Replace each centroid with the mean of its assigned points.

For points **0, 2, 10, 12**, start with centers at 0 and 10.

| Step | Result |
|---|---|
| Assign | {0, 2} and {10, 12} |
| Update | Centers move to 1 and 11 |
| Reassign | Membership stays the same |

k-means minimizes within-cluster squared distance locally. Use multiple initializations and choose **k**.

---

## Print centers and predict a new assignment

```python
from sklearn.cluster import KMeans

points = [[0], [2], [10], [12]]
km = KMeans(n_clusters=2, n_init=10, random_state=0)
km.fit(points)
print(km.cluster_centers_.ravel())
print(km.predict([[3], [9]]))
```

Expect centers at **1** and **11**, in either order. Link each predicted ID to its center. Try predicting at 5 and 7 to see where the assignment changes.

---

## Agglomerative clustering builds a hierarchy

Start with one cluster per point. Repeatedly merge clusters according to a **linkage** rule.

| Linkage | Which pair is merged? |
|---|---|
| Ward | Smallest increase in within-cluster sum of squares |
| Complete | Smallest farthest-point distance |
| Average | Smallest mean pairwise distance |

A dendrogram records the merges. A horizontal cut selects a grouping at a chosen height.

---

## Read a dendrogram

For points **0, 2, 10, 12** using complete linkage:

![w:750 Dendrogram showing two pairs merging at height 2, both pairs merging at 12, and a cut at 5](../images/ch03-complete-linkage-dendrogram.svg)

The cut at 5 crosses two branches, giving **{0, 2}** and **{10, 12}**.

<!-- Ask for the number of groups below height 2 and above height 12. Answers: four and one. -->

---

## Check the dendrogram with scikit-learn

```python
from sklearn.cluster import AgglomerativeClustering

tree = AgglomerativeClustering(
    n_clusters=None, distance_threshold=5, linkage="complete"
).fit([[0], [2], [10], [12]])

print(tree.distances_)  # [2, 2, 12]
print(tree.labels_)
```

Compare the printed merge heights with the diagram. At a threshold of **5**, the first two points share an ID and the last two share another. Try a threshold of **13**.

---

## Find DBSCAN core points and noise

```python
from sklearn.cluster import DBSCAN

points = [[0], [0.1], [0.2], [1.0]]
db = DBSCAN(eps=0.11, min_samples=3).fit(points)
print(db.labels_)             # [0, 0, 0, -1]
print(db.core_sample_indices_)  # [1]
```

The point at **0.1** has three neighbors counting itself. Its two neighbors join as border points. The isolated point gets **−1**. Change `eps` to 0.09 and rerun. Which points become noise?

---

## Compare all three on the same moons

```python
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X_moons, truth = make_moons(300, noise=0.05, random_state=0)
methods = {
    "k-means": KMeans(n_clusters=2, n_init=10, random_state=0),
    "Ward": AgglomerativeClustering(n_clusters=2),
    "DBSCAN": DBSCAN(eps=0.18, min_samples=5),
}
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, (name, model) in zip(axes, methods.items()):
    labels = model.fit_predict(X_moons)
    ax.scatter(*X_moons.T, c=labels, s=10)
    ax.set_title(f"{name} · ARI {adjusted_rand_score(truth, labels):.2f}")
    ax.set_aspect("equal")
    if name == "DBSCAN":
        print("Noise fraction", (labels == -1).mean())
plt.show()
```

---

## Three clustering methods on two moons

![w:1000 Three clustering methods on two moons](../images/ch03-moons-clustering.png)

Compare how each method follows the curves. ARI measures agreement with the known moon labels.

---

## Evaluate with reference labels

The **adjusted Rand index (ARI)** compares which pairs of points are grouped together, with a correction for chance.

| Reference labels | Predicted labels | ARI |
|---|---|---:|
| 0, 0, 1, 1 | 1, 1, 0, 0 | 1.0 |
| 0, 0, 1, 1 | 0, 1, 0, 1 | −0.5 |

Cluster IDs can be permuted freely. The moons’ labels let us check recovery of the known structure.

<!-- ARI treats the DBSCAN noise label as another group if passed through unchanged. Report noise fraction as well. -->

---

## Measure silhouette and report noise

Run this after the moons comparison.

```python
from sklearn.metrics import silhouette_score

labels = methods["DBSCAN"].labels_
assigned = labels != -1
print("Noise fraction", 1 - assigned.mean())
n_clusters = len(set(labels[assigned]))
if 2 <= n_clusters < assigned.sum():
    print(silhouette_score(X_moons[assigned], labels[assigned]))
```

This silhouette score describes the assigned points only. Read it alongside the noise fraction and scatter plot. Silhouette can favor compact groups over curved ones.

---

## Choose a clustering method

| Method | Main choice | Useful when | Watch for |
|---|---|---|---|
| k-means | Number of clusters | Compact groups and future assignments | Curved groups or uneven spread |
| Agglomerative | Linkage and tree cut | Exploring structure at several resolutions | Linkage changes the hierarchy |
| DBSCAN | Radius and minimum neighbors | Curved groups and explicit noise labels | Varying densities and scale sensitivity |

---

## In-class experiment

1. Run the moons comparison and record ARI and noise fraction for DBSCAN.
2. Change `eps` to 0.08, then 0.45. How do group connectivity and noise change?
3. Multiply the horizontal coordinate by 10 and rerun. What changes when you standardize both features?
4. Without the known labels, what evidence would you use to defend your grouping?

<!-- Expect a small radius to fragment neighborhoods or mark points as noise and a large radius to risk bridging the moons. Compare the scatter plots before interpreting a single score. -->

---

## Summary and outlook

- Fit preprocessing on training data and reuse it for evaluation and inference.
- Use PCA for linear compression, NMF for additive components, and t-SNE for visual exploration.
- Pick a clustering method whose assumptions match the structure you want to find.
- Next, test whether features from a transformation improve a supervised task using a cross-validated pipeline.

[Chapter 3 · Müller and Guido, O’Reilly](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/ch03.html)
