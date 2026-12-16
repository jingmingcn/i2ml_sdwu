---
marp: true
theme: course
size: 16:9
paginate: true
footer: 'Introduction to Machine Learning with Python · Chapter 4'
---

<!-- _class: lead -->

# Representing Data and Engineering Features

## How many bikes will leave the station?

A worked lesson on Chapter 4 of *Introduction to Machine Learning with Python*  
Andreas C. Müller and Sarah Guido

---

# Why forecast departures?

A bike-share dispatcher can move bikes before the morning rush. At 08:00, which stations are likely to see the most departures in the next hour?

![w:960 Timeline for station 10: 18 past rentals are known at 08:00; the 24 future rentals become known at 09:00.](images/ch4/forecast-hour.svg)

**Regression target**: the number of rentals starting at one station during the next hour. The dispatcher can combine that forecast with bike availability to plan deliveries.

---

# What do we know at prediction time?

At 08:00 we predict rentals **during the coming hour**. Each row describes one station at the start of an hour. These are illustrative observations.

| Station ID | Hour | Workday | Forecast °C | Rentals in previous hour | Rentals in coming hour |
|---|---:|---|---:|---:|---:|
| 10 | 08 | Yes | 12 | 18 | 24 |
| 20 | 08 | Yes | 12 | 3 | 5 |
| 10 | 08 | No | 12 | 4 | 7 |

**Ask the class** Which column is the target? Which column looks numeric but names a place?

<!-- The final column is y. Station ID is nominal. A prediction system must have the previous hour's count available by the forecast deadline. -->

---

# Categorical variables · What does the value tell us?

| Field | Two possible values | What can we infer? |
|---|---|---|
| Station location type | Residential, commercial | Each value names a group. |
| Crowd level | Low, high | The levels have an order. The distance between them is unknown. |
| Available bikes | 4, 12 | The second station has eight more bikes. |

**Discuss** A station ID is stored as an integer. Which row above best describes its meaning?

<!-- A station ID names a group, like location type. Its storage type alone tells us little about its meaning. -->

---

# What does a station number measure?

Suppose stations 10, 20 and 30 average **24, 5 and 18** rentals under comparable conditions.

A linear model using the ID as a number predicts **b + w × ID**. Each ten-unit increase must change the prediction by the same amount.

| Move | Observed change | Change allowed by the model |
|---|---:|---:|
| 10 → 20 | −19 | 10w |
| 20 → 30 | +13 | 10w |

The IDs are **nominal categories**. Renumbering a station should preserve its meaning. An **ordinal** category, such as low / medium / high demand, carries an order, though the gaps may differ.

---

# One-hot encoding gives each station a switch

| Station ID | Station 10 | Station 20 | Station 30 |
|---|---:|---:|---:|
| 10 | 1 | 0 | 0 |
| 20 | 0 | 1 | 0 |
| 30 | 0 | 0 | 1 |

These binary features are **dummy variables**. With no intercept, weights of 24, 5 and 18 reproduce the three station averages.

**Try it** Multiply the second row by the weights and add. Which weight contributes to the prediction?

<!-- For station 20: 0 × 24 + 1 × 5 + 0 × 18 = 5 rentals. -->

<!-- With an intercept, one can omit a reference column to get an identifiable unregularized coefficient for each difference from the reference station. -->

---

# Binning turns a thermometer into switches

Choose three temperature intervals. Encode interval membership as one-hot features. Suppose their fitted predictions are 8, 15 and 11 rentals.

| Forecast temperature | Below 10°C | 10 to below 20°C | At least 20°C | Prediction |
|---|---:|---:|---:|---:|
| 9.9°C | 1 | 0 | 0 | 8 |
| 10°C | 0 | 1 | 0 | 15 |
| 19°C | 0 | 1 | 0 | 15 |
| 23°C | 0 | 0 | 1 | 11 |

**Discretization** allows a sharp jump at 10°C. It also makes 10°C and 19°C indistinguishable to a model using only these indicators.

---

# Should a tree receive the same bins?

![w:920 Predicted rentals step from 8 to 15 at 10°C, then drop to 11 at 20°C.](images/ch4/temperature-bins.svg)

A linear model predicts one level per bin. Filled dots include the boundary.

A tree can split raw temperature at 17°C. With these bins, 16°C and 18°C look identical.

---

# When does an extra degree matter more?

Let **t** be degrees above 10°C and **d** equal 1 on workdays and 0 otherwise. Add the product **t × d** to a linear model.

**Predicted rentals = 8 + t + 4d + 2td**

![w:900 Workday predictions rise three rentals per degree; weekend predictions rise one. Dots mark 12 and 13 degrees.](images/ch4/temperature-interaction.svg)

The **interaction** lets a one-degree rise add one rental on weekends and three on workdays. With only t and d, both days would share a slope.

---

# A squared feature lets demand peak

Suppose mild weather attracts riders and extreme heat discourages them. Let **x = (temperature in °C − 20) / 10**.

| Temperature | x | x² | Predicted rentals, 20 − 4x² |
|---|---:|---:|---:|
| 10°C | −1 | 1 | 16 |
| 20°C | 0 | 0 | 20 |
| 30°C | 1 | 1 | 16 |

A polynomial model fits weights on columns such as **x** and **x²**. It stays linear in its fitted weights while its prediction can curve with temperature.

**Discuss** What does this example predict at 50°C? How much would you trust it?

<!-- At 50 degrees x is 3 and the prediction is minus 16 rentals. Extrapolation can violate the physical range of a count. -->

---

# A log transform changes the scale of a surge

Previous-hour rentals can have a long right tail. Try **log1p(count)**, the natural logarithm of one plus the count.

| Previous-hour count | 0 | 9 | 99 |
|---|---:|---:|---:|
| Transformed value | 0.00 | 2.30 | 4.61 |

The jumps 0 → 9 and 9 → 99 now have nearly equal size. A linear model on this feature assigns similar effects to tenfold increases in **1 + count**.

This is a **univariate nonlinear transformation**. Compare it with the raw count on held-out hours to see which relationship predicts better.

---

# Which engineered columns earn their place?

| Selection method | How it chooses columns | What to watch |
|---|---|---|
| Univariate statistics | Score each feature separately, e.g. with a regression F-test. Keep the top k. | A feature useful only in combination can score poorly alone. |
| Model-based selection | Fit an estimator, e.g. Lasso on scaled features. Keep features with nonzero coefficients. | Correlated features can stand in for one another. |
| Iterative selection | Recursive feature elimination repeatedly fits a model and drops its least important features. | Repeated fits cost time. The result depends on the estimator. |

Compare the selected subset with the full feature set. **Fit the selector inside each training fold** so validation targets cannot influence the choice.

---

# Univariate statistics · Rank one column at a time

Predict hourly rentals. Suppose a training fold gives these regression F-scores.

| Feature | Previous-hour rentals | Temperature | Workday |
|---|---:|---:|---:|
| Illustrative F-score | 82 | 19 | 2 |

With `SelectKBest(f_regression, k=2)`, the first two columns survive. A larger score here means a stronger individual linear association with the target.

**What might we miss?** Workdays could raise morning rentals and lower afternoon rentals. Those effects can cancel when we score workday alone.

---

# Model-based selection · Let features compete

Fit a Lasso regression to standardized training features. Its penalty encourages some coefficients to become exactly zero.

| Feature | Illustrative fitted coefficient | Keep? |
|---|---:|---|
| Previous-hour rentals | 6.4 | Yes |
| Temperature | 1.2 | Yes |
| Nearby station temperature | 0.0 | No |

Both thermometers may track the weather closely. Once one is in the model, the other can add little. A zero coefficient describes this fit at this penalty strength.

---

# Iterative selection · Remove, refit, repeat

Use recursive feature elimination (RFE) with a linear estimator on standardized features. Start with four columns and ask for two.

| Round | Fit on | Smallest absolute coefficient |
|---|---|---|
| 1 | Previous rentals, hour, rain, humidity | Humidity → remove |
| 2 | Previous rentals, hour, rain | Hour → remove |
| Final fit | Previous rentals, rain | Stop at two columns |

**Why refit?** Removing humidity can change the weight on rain. The second ranking reflects the smaller model. Test the chosen pair on later hours.

---

# Python puts encoding inside the training fold

Let **X** contain one row per station-hour and **y** its next-hour rental count. Encode station IDs and scale numeric inputs inside one pipeline.

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

features = ColumnTransformer([
    ("station", OneHotEncoder(handle_unknown="ignore"), ["station_id"]),
    ("numeric", StandardScaler(), ["forecast_c", "previous_rentals"]),
])
model = make_pipeline(features, Ridge(solver="lsqr"))
```

---

# Test the forecast on later hours

Split **distinct hours** in time order. All stations observed at 08:00 on the same date belong on the same side of a split.

```python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

hours = X["timestamp"].drop_duplicates().sort_values().to_numpy()
folds = [(X["timestamp"].isin(hours[train]).to_numpy(),
          X["timestamp"].isin(hours[test]).to_numpy())
         for train, test in TimeSeriesSplit(4).split(hours)]
mae = -cross_val_score(model, X, y, cv=folds,
                       scoring="neg_mean_absolute_error")
```

The pipeline learns categories and scales from each training fold. A fold MAE of 3 means forecasts missed by **three rentals per station-hour on average**, counting errors in either direction.

---

# What does a station manager know about 23:00?

Hour 23 and hour 0 are neighbors on a clock. Raw hour values put them 23 units apart. Encode hour **h** as a point on a circle.

| Hour | cos(2πh/24) | sin(2πh/24) |
|---|---:|---:|
| 23 | 0.97 | −0.26 |
| 0 | 1.00 | 0.00 |
| 1 | 0.97 | 0.26 |

A manager also expects two commuter peaks on workdays. A linear model with one sine/cosine pair gives only one daily peak. **Hour indicators × workday** allow a separate hourly profile for each day type.

---

# Classroom challenge · Plan a fair comparison

Your baseline uses station indicators, forecast temperature and previous-hour rentals. It consistently underpredicts at 08:00 on workdays.

1. Propose one feature that could capture the missing pattern.
2. A teammate proposes using the total rentals recorded by the end of that day. Is this available at 08:00?
3. How would you decide whether to keep the new feature?

<!-- Give pairs two minutes. Ask them to explain the timestamp of each input and the unit of their chosen error metric before revealing the next slide. -->

---

# Debrief · Would you keep the commute feature?

Add a **workday × morning-commute indicator**. Its weight can shift predictions for workday mornings while leaving weekend mornings alone.

The day's final rental count arrives after the forecast deadline. Exclude it. Compare the baseline and augmented models on identical later hours, keeping every station at a given timestamp in the same fold.

Measure **mean absolute error in rentals per station-hour**, both overall and on workday mornings. Use a final untouched time period to check the choice.

**Exit question** If the commute feature improves morning forecasts but increases overall error, which outcome matters for the station manager's decision?

<!-- Reading: Andreas C. Müller and Sarah Guido, Introduction to Machine Learning with Python: A Guide for Data Scientists, Chapter 4, pp. 211–250. The bicycle examples and numerical values in these slides are illustrative. -->


---

# Summary and outlook · Which change would you test first?

| Pattern in the data | Candidate representation |
|---|---|
| Station numbers identify places | One indicator per station |
| Demand peaks at mild temperatures | Temperature bins or a squared term |
| A workday changes the morning rush | Hour-by-workday interaction |
| A few very busy hours stretch the count scale | Log-transform previous-hour rentals |
| Many columns give overlapping information | Compare feature-selection methods |

**Next experiment** Choose one change. Keep the estimator and time splits fixed. Compare the change in mean absolute error with the baseline.

Reading · Müller and Guido, *Introduction to Machine Learning with Python*, Chapter 4, pp. 211–250.
