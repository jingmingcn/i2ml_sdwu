---
marp: true
theme: course
size: 16:9
paginate: true
title: 'Chapter 4 — Representing Data and Engineering Features'
footer: 'Introduction to Machine Learning · Ch.4 Representing Data & Engineering Features'
---

<style>
.figure { text-align: center; margin: 0.15em 0; }
.figure img { max-width: 100%; max-height: 235px; width: auto; }
.figure.tall img { max-height: 270px; }
section:has(.figure) h1 { font-size: 38px; margin-bottom: 10px; }
section:has(.figure) p { margin: 8px 0; }
.caption { color: var(--muted); font-family: var(--sans); font-size: 15px; text-align: center; margin-top: 2px; }
.small, .small p, .small li { font-size: 21px; }
.tiny, .tiny p, .tiny li { font-size: 18px; }
.tight li { margin: 2px 0; }
.compact h1 { margin-bottom: 14px; }
.compact p, .compact li { font-size: 22px; }
.compact pre { font-size: 0.61em; }
.flow { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr; gap: 12px; align-items: center; margin: 36px 0; }
.flow .step { background: var(--panel); border: 1px solid var(--line); border-top: 4px solid var(--primary); border-radius: 5px; padding: 18px 12px; text-align: center; font-family: var(--sans); font-size: 21px; min-height: 76px; }
.flow .arrow { color: var(--accent); font-size: 30px; }
.three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; align-items: start; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 5px; padding: 14px 20px; }
.card h3 { margin: 0 0 8px; }
.card p, .card li { font-size: 21px; }
.check { border: 2px solid var(--accent); background: #f5efe9; border-radius: 6px; padding: 12px 24px; }
.check h3 { margin-top: 0; }
.answer { color: var(--muted); }
.center { text-align: center; }
.mb0 { margin-bottom: 0; }
.mt0 { margin-top: 0; }
section.lead .kicker { font-family: var(--sans); color: var(--accent); letter-spacing: 0.08em; text-transform: uppercase; font-size: 18px; }
section.lead .subtitle { color: var(--muted); font-size: 25px; }
</style>

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

<div class="kicker">Introduction to Machine Learning</div>

# Chapter 4
## Representing Data & Engineering Features

<div class="subtitle">Make the structure in raw data visible to a learning algorithm</div>

Based on Müller & Guido, *Introduction to Machine Learning with Python*, pp. 211–250

---

# The big idea: models see columns, not meaning

<div class="flow">
<div class="step">Raw data<br><span class="muted">tables, dates, labels</span></div>
<div class="arrow">→</div>
<div class="step">Representation<br><span class="muted">numeric features</span></div>
<div class="arrow">→</div>
<div class="step">Learning algorithm<br><span class="muted">linear, tree, SVM…</span></div>
<div class="arrow">→</div>
<div class="step">Predictions<br><span class="muted">evaluated on new data</span></div>
</div>

**Feature engineering** is the process of choosing and constructing that representation.

- The same estimator can fail or succeed with different input columns.
- The best representation depends on both the **data semantics** and the **model**.

> Representation is part of the model—not a cosmetic preprocessing detail.

---

# Learning objectives

By the end, you should be able to:

1. Encode **nominal, ordinal, and integer-coded** categorical variables appropriately.
2. Use **binning, interactions, and polynomial features** to enrich linear models.
3. Apply **nonlinear transformations** such as `log1p` and explain when they help.
4. Compare **univariate, model-based, and iterative** feature selection.
5. Use **domain knowledge** to construct informative features.
6. Prevent **target leakage, column mismatch, and validation leakage**.

---

# Start with meaning, not storage type

| Feature kind | Examples | What the values mean |
|---|---|---|
| **Continuous** | temperature, petal length | Ordered quantities with meaningful differences |
| **Nominal categorical** | department, product brand | Group labels; no natural order |
| **Ordinal categorical** | low / medium / high, star rating | Ordered labels; spacing may be unknown |
| **Count** | logins, rentals, orders | Nonnegative integers; often right-skewed |

A column stored as integers can still be categorical: `0 = government`, `1 = private`, `2 = self-employed`.

**Ask:** Does subtracting or multiplying two values have a meaningful interpretation?

---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

<div class="kicker">Part 1 · pp. 212–219</div>

# Categorical Variables
## Give each category a meaningful numeric representation

---

# Running example: the Adult income dataset

**Task:** predict whether a worker's income is `≤50K` or `>50K` using 1994 US census records.

| age | workclass | education | gender | hours/week | occupation | income |
|---:|---|---|---|---:|---|---|
| 39 | State-gov | Bachelors | Male | 40 | Adm-clerical | ≤50K |
| 50 | Self-emp-not-inc | Bachelors | Male | 13 | Exec-managerial | ≤50K |
| 28 | Private | Bachelors | Female | 40 | Prof-specialty | ≤50K |

- **Continuous inputs:** `age`, `hours-per-week`
- **Categorical inputs:** `workclass`, `education`, `gender`, `occupation`
- **Target:** `income`—keep it out of `X`

---

# Why arbitrary integer codes fail

Suppose we encode `Government = 0`, `Private = 1`, `Self-employed = 2`.

A linear model receives one feature `x` and learns one coefficient `w`:

`prediction = w × workclass_code + b`

- Moving from Government to Private changes the prediction by `w`.
- Moving from Private to Self-employed must change it by the **same** `w`.
- Doubling a code doubles its contribution—even though the code is only a label.

**The model invents order and spacing that do not exist.** Renumbering the categories would change the model.

---

# One-hot encoding: one switch per category

Replace one categorical column with **one 0/1 indicator per category**.

| workclass | Government | Private | Self-employed | Self-employed-inc. |
|---|---:|---:|---:|---:|
| Government | 1 | 0 | 0 | 0 |
| Private | 0 | 1 | 0 | 0 |
| Self-employed | 0 | 0 | 1 | 0 |
| Self-employed-inc. | 0 | 0 | 0 | 1 |

- Exactly one indicator is active for each row: **one-out-of-N**.
- Drop the original column after encoding.
- Each category can now receive its own coefficient.

<div class="small muted">Statistics often uses k−1 dummy columns with a reference category. Regularized ML workflows commonly retain all k indicators.</div>

---

# Inspect values; separate the target; then encode

```python
import pandas as pd

data.gender.value_counts()       # catch spelling/capitalization variants

X = data.drop(columns="income")  # six input columns
y = data["income"]              # target stays separate

X_encoded = pd.get_dummies(X, dtype=float)
X_encoded.shape                  # (32561, 44)
```

- Continuous columns remain unchanged; string/categorical columns expand.
- In the book, logistic regression on these 44 features reaches **0.81 test accuracy**.
- Including `income_>50K` in `X` would be **target leakage**: the answer is hidden in the inputs.

---

# Train and test columns must have the same meaning

<div class="cols">
<div>

### The failure

| Data | Observed categories | Encoded columns |
|---|---|---|
| Train | Government, Private | Government, Private |
| Test | Self-employed, Incorporated | Self-employed, Incorporated |

Separate `get_dummies` calls can produce the **same number of columns with different meanings**.

</div>
<div>

### The requirement

The encoder must learn a **fixed category-to-column mapping** from training data, then apply that same mapping at prediction time.

- Missing training categories still need columns.
- A genuinely new category needs an explicit policy.
- Column position alone is not a mapping.

</div>
</div>

> The book encodes train and test together to align columns. A fitted scikit-learn encoder is the safer reusable workflow.

---

# Numbers can be categories too

`pd.get_dummies` leaves numeric columns unchanged by default. Name integer-coded categorical columns explicitly.

```python
demo_df = pd.DataFrame({
    "workclass_code": [0, 1, 2, 1],
    "item": ["socks", "fox", "socks", "box"],
})

encoded = pd.get_dummies(
    demo_df,
    columns=["workclass_code", "item"],
    dtype=float,
)
```

**Nominal codes** such as workclass → one-hot encode.

**Ordered values** such as star ratings → numeric or one-hot may both be reasonable; validate the choice for the task and model.

---

# A reusable encoding workflow

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

categorical = ["workclass", "education", "gender", "occupation"]
numeric = ["age", "hours-per-week"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numeric),
])
model = make_pipeline(
    preprocess, LogisticRegression(max_iter=2000)
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

`handle_unknown="ignore"` maps a previously unseen category to all-zero indicators for that feature.

---

<!-- _class: compact -->

# Checkpoint: what would the model receive?

<div class="check">

1. A station identifier is stored as `10, 20, 30`. Should a linear model use it as a continuous number?
2. A test row contains an occupation never seen during fitting. What does `OneHotEncoder(handle_unknown="ignore")` produce?
3. Why is it risky to run `get_dummies` independently on train and test?

</div>

**Explain your answers using “order,” “columns,” and “mapping.”**

<!-- 1. Normally no: station IDs are nominal labels. 2. All zero indicators for occupation. 3. Category sets can differ, producing missing, extra, or semantically shifted columns. -->

---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

<div class="kicker">Part 2 · pp. 220–236</div>

# Transforming Continuous Features
## Binning, interactions, polynomials, and nonlinear functions

---

# The representation must suit the model

<div class="figure tall">

![](images/ch4/wave-raw-models.png)

</div>

- A linear model can represent only a straight-line relationship with raw `x`.
- A decision tree can partition `x` and approximate the nonlinear pattern.

**Question:** Can we make the linear model more flexible without changing the estimator?

---

# Binning turns a continuous feature into categories

Divide the range `[-3, 3]` into **10 equal-width bins** using **11 boundaries**:

`-3.0, -2.4, -1.8, …, 2.4, 3.0`

<div class="flow" style="grid-template-columns: 1fr auto 1fr auto 1fr; margin-top: 24px;">
<div class="step">Continuous value<br><strong>x = −0.753</strong></div>
<div class="arrow">→</div>
<div class="step">Bin membership<br><strong>bin 4</strong></div>
<div class="arrow">→</div>
<div class="step">One-hot vector<br><strong>0001000000</strong></div>
</div>

The model can learn a separate value for every bin. In exchange, values inside the same bin become indistinguishable to a model using only those indicators.

---

# Binning in code

```python
import numpy as np
from sklearn.preprocessing import OneHotEncoder

bins = np.linspace(-3, 3, 11)       # 11 edges → 10 bins
which_bin = np.digitize(X, bins=bins)

encoder = OneHotEncoder(sparse_output=False)
X_binned = encoder.fit_transform(which_bin)
X_binned.shape                      # (100, 10)

# Apply the same bins and category mapping to a grid or new data
line_binned = encoder.transform(np.digitize(line, bins=bins))
```

**Fit on training data**, then use `transform` on validation/test data.

---

# After binning, linear regression and the tree coincide

<div class="figure tall">

![](images/ch4/wave-binned-models.png)

</div>

- Every row in a bin has identical features → every model predicts one constant per bin.
- **Linear model:** gains flexibility—one offset per bin.
- **Decision tree:** loses resolution—it could already choose its own splits.

---

# From offsets to slopes: build the interaction

<div class="figure tall">

![](images/ch4/wave-bin-slopes.png)

</div>

```python
X_combined = np.hstack([X, X_binned])          # 1 + 10 = 11
X_product = np.hstack([X_binned, X * X_binned]) # 10 + 10 = 20
```

The product `x × bin_indicator` is active only inside its bin, giving each bin its own slope.

---

# What an interaction means

Let `Iⱼ(x)` be 1 when `x` falls in bin `j`, and 0 otherwise.

`ŷ = Σⱼ bⱼ Iⱼ(x) + Σⱼ mⱼ [x Iⱼ(x)]`

Only one bin is active, so within bin `j`:

`ŷ = bⱼ + mⱼx`

- `bⱼ`: the bin's **offset**
- `mⱼ`: the bin's **slope**
- `x Iⱼ(x)`: an **interaction** between continuous `x` and categorical bin membership

**General principle:** a product lets the effect of one feature depend on another—for example, `hour × workday`.

---

# Polynomial features: add powers of the input

For one feature: `x → [x, x², x³, …, x¹⁰]`.

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=10, include_bias=False)
X_poly = poly.fit_transform(X)

X_poly.shape                         # (100, 10)
poly.get_feature_names_out()          # ['x0' 'x0^2' ... 'x0^10']
```

A linear model fitted to these columns performs **polynomial regression**:

`ŷ = w₁x + w₂x² + … + w₁₀x¹⁰ + b`

It is linear in its **coefficients**, but nonlinear in the original input `x`.

---

# Degree 2 also creates pairwise interactions

For inputs `x₁, x₂, x₃`, degree-2 expansion includes:

`1, x₁, x₂, x₃, x₁², x₁x₂, x₁x₃, x₂², x₂x₃, x₃²`

```python
poly = PolynomialFeatures(degree=2)  # include_bias=True by default
X_poly = poly.fit_transform(X_train) # 13 inputs → 105 columns
```

- With `p = 13` inputs and `degree=2`, including the bias gives **105 columns**: `C(13 + 2, 2) = 105`.
- `interaction_only=True` keeps products such as `x₁x₂` but omits powers such as `x₁²`.
- Feature counts grow quickly; scaling and regularization become important.

---

# Explicit polynomials vs. a nonlinear estimator

<div class="figure tall">

![](images/ch4/polynomial-vs-svm.png)

</div>

Both approaches can fit the wave pattern. High-degree polynomials can behave extremely near boundaries or in sparse regions; an RBF-kernel SVR learns nonlinearity without explicitly constructing powers.

---

# More engineered features do not help every model

The book's historical Boston housing experiment adds all degree-2 terms after scaling: **13 → 105 features**.

| Estimator | Original features | Degree-2 features |
|---|---:|---:|
| Ridge | 0.621 | **0.753** |
| Random forest | **0.799** | 0.763 |

<div class="small muted">Values are test R² reported in Chapter 4, pp. 230–231.</div>

- Ridge benefits because the new columns explicitly express interactions.
- The random forest already captures nonlinearities and interactions; extra columns slightly hurt here.

**Validate a representation with the estimator you actually intend to use.**

---

# Univariate nonlinear transformations

<div class="figure tall">

![](images/ch4/log-count-transform.png)

</div>

- `log1p(x) = log(x + 1)` compresses a long right tail while preserving zero.
- `sin` and `cos` can represent periodic patterns.
- Monotonic transformations usually add little to trees, which depend on ordering and split points.

<div class="caption">Synthetic count data from the book's experiment; scores reproduced with scikit-learn 1.8.</div>

---

# Log-transform count features

```python
import numpy as np
from sklearn.linear_model import Ridge

X_train_log = np.log1p(X_train)
X_test_log = np.log1p(X_test)

raw_score = Ridge().fit(X_train, y_train).score(X_test, y_test)
log_score = Ridge().fit(X_train_log, y_train).score(X_test_log, y_test)

print(raw_score, log_score)  # 0.622 0.875
```

The goal is a more useful relationship and scale—not Gaussian-shaped histograms for their own sake.

For a regression target, `log1p(y)` can also help. Use `expm1` to return predictions to the original units before computing original-unit errors.

---

# Match the transformation to the model family

| Model family | Often useful | Usually less useful |
|---|---|---|
| **Linear models** | One-hot, binning, interactions, polynomials, log transforms | Raw nominal codes |
| **Trees / random forests** | Meaningful categorical encoding; informative time/domain features | Monotonic feature transforms, manual binning |
| **SVMs, k-NN, neural nets** | Scaling, encoding; sometimes nonlinear feature expansion | Unexamined scale or category mismatch |

These are starting points. **Compare representations on held-out data; do not assume a universal winner.**

---

# Checkpoint: choose a representation

<div class="check">

1. Why can one-hot binning help linear regression but restrict a decision tree?
2. Demand peaks at mild temperatures and falls at low/high temperatures. Which simple new feature could capture this?
3. A nonnegative count contains zeros. Why use `log1p(x)` instead of `log(x)`?
4. When might `hour × workday` be more useful than `hour + workday`?

</div>

<!-- 1. Binning gives linear regression separate offsets, while a tree loses the ability to split inside bins. 2. A squared term after centering temperature, or bins. 3. log(0) is undefined; log1p(0)=0. 4. When the hourly pattern differs between workdays and non-workdays. -->

---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

<div class="kicker">Part 3 · pp. 236–241</div>

# Automatic Feature Selection
## Keep useful columns without letting validation labels choose them

---

# Why select features?

Feature expansion and high-dimensional raw data can produce many irrelevant or redundant columns.

- Fewer features can reduce **overfitting**, computation, and prediction cost.
- A smaller feature set can be easier to inspect and explain.
- Selection is **supervised** when it uses `y`.

> **Golden rule:** fit the selector on training data only. Transform validation/test data with the fitted selector.

**Book demonstration:** 30 cancer features + 50 random-noise features = 80 columns; select 40.

---

# 1. Univariate statistics: test one feature at a time

```python
from sklearn.feature_selection import SelectPercentile, f_classif

select = SelectPercentile(f_classif, percentile=50)
X_train_selected = select.fit_transform(X_train, y_train)
X_test_selected = select.transform(X_test)

mask = select.get_support()   # Boolean indicator per original column
```

- `f_classif` for classification; `f_regression` for regression.
- `SelectKBest` keeps a fixed number; `SelectPercentile` keeps a fraction.
- Fast and model-independent.
- Can miss a feature that helps **only in combination** with another feature.

---

# 2. Model-based selection: rank features together

```python
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier

select = SelectFromModel(
    RandomForestClassifier(n_estimators=100, random_state=42),
    threshold="median",
)
X_train_selected = select.fit_transform(X_train, y_train)
X_test_selected = select.transform(X_test)
```

- Trees expose `feature_importances_`; linear models expose coefficients.
- L1-regularized linear models can drive some coefficients to exactly zero.
- The selector's estimator and the final prediction model may differ.
- Considers features jointly, subject to the selector model's inductive bias.

---

# 3. Iterative selection: remove, refit, repeat

**Recursive Feature Elimination (RFE):**

`fit all features → rank importance → discard weakest → refit → … → stop at k`

```python
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier

select = RFE(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    n_features_to_select=40,
)
X_train_selected = select.fit_transform(X_train, y_train)
X_test_selected = select.transform(X_test)
```

Refitting matters: removing one feature can change the importance of every remaining feature. The repeated fits make RFE the most expensive of the three approaches here.

---

# Compare the three selection strategies

| Method | How it evaluates features | Relative cost | Book accuracy |
|---|---|---:|---:|
| No selection | Uses all 80 columns | — | 0.930 |
| Univariate | One feature at a time | Low | 0.940 |
| Model-based | One joint model, one selection | Medium | 0.951 |
| Iterative RFE | Repeated joint models | High | 0.951 |

<div class="small muted">Accuracy is logistic-regression test accuracy on the book's cancer + noise example. These results are illustrative, not a universal ranking.</div>

Feature selection often gives modest predictive gains; speed and interpretability may be stronger reasons to use it.

---

# Put selection inside cross-validation

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pipe = make_pipeline(
    StandardScaler(),
    SelectPercentile(f_classif, percentile=50),
    LogisticRegression(max_iter=5000),
)
scores = cross_val_score(pipe, X, y, cv=5)
```

For every fold, the pipeline refits scaling and selection using only that fold's training rows.

**Leakage:** fitting `SelectPercentile` on all of `X, y` before cross-validation lets validation targets influence which columns survive.

---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: "" -->

<div class="kicker">Part 4 · pp. 242–250</div>

# Utilizing Expert Knowledge
## Encode what the raw columns cannot express

---

# Domain knowledge supplies missing structure

**Flight prices:** dates, origins, and destinations may omit the reason for a demand surge.

- Add public-holiday and school-break indicators.
- Mark the days immediately before/after a holiday.
- Use domain events known **at prediction time**.

**Citi Bike:** predict rentals at one station in each 3-hour interval of August 2015.

- Raw starting point: timestamp → POSIX seconds since 1970.
- Train on the first **23 days (184 rows)**; test on the final **8 days (64 rows)**.
- A chronological split matches the goal: learn from the past, predict the future.

---

# Why POSIX time fails for the future

<div class="figure tall">

![](images/ch4/time-extrapolation.png)

</div>

Every test timestamp lies beyond the training feature range. A tree cannot extrapolate a trend beyond observed split values, so its future predictions become constant.

**Book result:** random forest using only POSIX time → test `R² = −0.04`.

---

# Better features transform both linear and tree models

<div class="figure tall">

![](images/ch4/citibike-representation-scores.png)

</div>

- **Random forest:** hour captures daily rhythm; day of week adds the weekly pattern.
- **Linear model:** integer hour/day imposes straight trends; one-hot removes that assumption; day×hour interactions allow a separate profile per day.

---

<!-- _class: compact -->

# One-hot + interactions make the linear model interpretable

```python
encoder = OneHotEncoder(sparse_output=False)
train_onehot = encoder.fit_transform(hour_day_train)
test_onehot = encoder.transform(hour_day_test)

poly = PolynomialFeatures(
    degree=2, interaction_only=True, include_bias=False
)
train_interactions = poly.fit_transform(train_onehot)
test_interactions = poly.transform(test_onehot)
model = Ridge().fit(train_interactions, y_train)
```

For a specific day `d` and hour `h`, the product `day_d × hour_h` is 1; all other day-hour products are 0.

- The fitted coefficient measures that combination's contribution.
- The book's held-out `R² = 0.85`, similar to the random forest's `0.84`.
- In practice, fit the encoder and expansion inside the training pipeline.

---

# A disciplined feature-engineering workflow

1. **Define the prediction event.** Which information is available at that moment?
2. **Inspect meaning and distributions.** Use `value_counts`, summary statistics, and plots.
3. **Establish a simple baseline.** Keep the split and evaluation metric fixed.
4. **Change one representation at a time.** Encode, expand, transform, or add domain features.
5. **Fit every learned transform on training folds only.** Use a pipeline.
6. **Compare held-out performance and inspect errors.** Check important subgroups/time periods.
7. **Keep the simplest representation that meets the goal.** More columns are not automatically better.

---

# Final retrieval practice

<div class="check">

1. Why is one-hot encoding preferable to arbitrary integer labels for a nominal feature?
2. Which feature expansion gives each bin its own slope rather than one shared slope?
3. Why can univariate selection discard a genuinely useful feature?
4. Why did POSIX time fail for Citi Bike while hour + day of week worked?
5. Where should feature selection be fitted during cross-validation?

</div>

<!-- 1. Indicators avoid false order and spacing. 2. Bin indicators multiplied by the original feature. 3. It may help only through an interaction and show little individual association. 4. Future POSIX values require extrapolation; hour/day repeat within the observed ranges. 5. Independently inside each training fold. -->

---

# Chapter summary

- **Meaning before dtype:** numeric codes may still be categories.
- **One-hot encoding** gives nominal categories usable, independently weighted columns.
- **Binning, interactions, and polynomials** can make linear models nonlinear in the original inputs.
- **Nonlinear transforms** such as `log1p` can make skewed counts easier for linear models to use.
- **Feature selection** trades compute for simpler, sometimes more generalizable models.
- **Expert knowledge** supplies structure that raw timestamps and identifiers may hide.
- **Fit on training data only**, then evaluate the complete representation + model on new data.

> The match between features and learning algorithm is often the decisive design choice.

---

<!-- _class: compact -->

# Sources and implementation notes

- Andreas C. Müller and Sarah Guido. *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O'Reilly, 2016. **Chapter 4, pp. 211–250**.
  - Categorical variables: pp. 212–219
  - Binning, interactions, polynomials, and transformations: pp. 220–236
  - Automatic feature selection: pp. 236–241
  - Expert knowledge and Citi Bike: pp. 242–250
- Code examples use current names including `sparse_output=False`, `get_feature_names_out()`, and `RFE(estimator=...)`.
- Numerical results marked as book results are reproduced from Chapter 4. Wave and time-series plots use synthetic data to illustrate the same mechanisms; the log-count scores were regenerated.
- Slides authored in [Marp](https://marp.app/); implementation examples checked with scikit-learn 1.8.

**Next:** Chapter 5—Model Evaluation and Improvement.
