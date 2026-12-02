---
marp: true
theme: course
paginate: true
footer: 'Introduction to Machine Learning · Ch.3 Exercises'
---

<!-- _class: lead -->

# Chapter 3 — Exercises

## Multiple-Choice Questions

Unsupervised learning & preprocessing

---

## How to Use These Slides

- **12 multiple-choice** questions on Chapter 3 concepts
- Pick **one** answer (A–D) for each question
- Each question is followed by its **answer and explanation**
- Try to answer before revealing the solutions

> Topics: scaling, PCA / NMF / t-SNE, k-Means, agglomerative clustering, DBSCAN, and evaluating clusters.

---

## Q1. The main challenge of unsupervised learning is that it:

A. always needs a GPU

B. is hard to evaluate because there are no labels

C. only works on image data

D. requires more features than samples

---

## Q1. Answer

**B. It is hard to evaluate because there are no labels**

Without ground-truth labels, there is no direct way to check whether the patterns the algorithm found match the groups or structure you care about.

---

## Q2. `StandardScaler` transforms each feature to have:

A. mean 0 and variance 1

B. values exactly in [0, 1]

C. unit length per sample

D. only integer values

---

## Q2. Answer

**A. Mean 0 and variance 1**

By default, the scaler subtracts the training mean and divides by the training standard deviation for each feature. Constant training features become zero after centering.

---

## Q3. A scaler should be fit on:

A. the test data

B. the whole dataset at once

C. the training data only

D. each fold's test portion

---

## Q3. Answer

**C. The training data only**

Fit the scaler on the training data, then use the same scaling on held-out data. In cross-validation, fit it separately on each fold’s training portion. This prevents data leakage.

---

## Q4. PCA orders its principal components by:

A. alphabetical order

B. the number of samples

C. correlation with the labels

D. the amount of variance they capture

---

## Q4. Answer

**D. The amount of variance they capture**

The first principal component captures the most variance. Each subsequent component captures the most remaining variance along a direction orthogonal to the previous components.

---

## Q5. t-SNE is primarily used for:

A. visualizing high-dimensional data in 2-D

B. transforming new data for a model

C. supervised classification

D. feature scaling

---

## Q5. Answer

**A. Visualizing high-dimensional data in 2-D**

t-SNE places nearby points from the original space close together in the plot, helping you see local structure.

---

## Q6. `MinMaxScaler` shifts the data into the range:

A. mean 0, variance 1

B. [-1, 1]

C. [0, 1]

D. unbounded

---

## Q6. Answer

**C. [0, 1]**

With the default range, the training minimum and maximum of each nonconstant feature map to 0 and 1. New values outside those training bounds can transform outside the range.

---

## Q7. k-Means clustering requires you to:

A. label some of the data first

B. specify the number of clusters in advance

C. scale the target variable

D. build a dendrogram

---

## Q7. Answer

**B. Specify the number of clusters in advance**

The value of k determines how many centers the algorithm maintains while alternating between assigning points and updating centers.

---

## Q8. An advantage of DBSCAN is that it:

A. always needs the number of clusters set

B. only finds spherical clusters

C. cannot detect outliers

D. finds arbitrary shapes and flags noise, without setting a cluster count

---

## Q8. Answer

**D. Finds arbitrary shapes and flags noise, without setting a cluster count**

DBSCAN grows clusters through connected dense regions, so clusters can follow curved shapes. Points outside those clusters are marked as noise.

---

## Q9. Compared to PCA, NMF produces components that are:

A. non-negative and additive ("parts")

B. always orthogonal

C. ordered by variance

D. computed from the labels

---

## Q9. Answer

**A. Non-negative and additive (“parts”)**

NMF represents each sample as a weighted sum of non-negative components. The weights are also non-negative, so components contribute additively.

---

## Q10. To evaluate clustering against **known labels**, use:

A. `accuracy_score`

B. `r2_score`

C. `adjusted_rand_score` (ARI)

D. `mean_squared_error`

---

## Q10. Answer

**C. Adjusted Rand index (ARI)**

ARI compares which pairs of samples are grouped together in the two partitions and adjusts for chance agreement. It gives the same score if the cluster IDs are renamed.

---

## Q11. Why is `accuracy_score` wrong for evaluating clusters?

A. It is too slow to compute

B. Cluster label numbers are arbitrary

C. It needs probability estimates

D. It only works for regression

---

## Q11. Answer

**B. Cluster label numbers are arbitrary**

Swapping cluster IDs can change raw accuracy even when every sample stays in the same group. For example, clusters numbered 0 and 1 could align perfectly with classes 1 and 0, respectively.

---

## Q12. Agglomerative clustering works by:

A. randomly assigning points to k groups

B. iteratively updating cluster centers

C. expanding dense regions

D. bottom-up merging of the closest clusters

---

## Q12. Answer

**D. Bottom-up merging of the closest clusters**

Each sample starts in its own cluster. The algorithm repeatedly merges the closest pair according to the chosen linkage criterion.

---

<!-- _class: lead -->

# Well done!

### Review Chapter 3 for any you missed
