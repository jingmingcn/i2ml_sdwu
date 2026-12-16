# Final project | Explore, discover patterns, and predict

Choose a topic that interests you and a dataset that can support two questions. **What patterns can you discover from the features alone? How well can those features predict a target on new observations?** You may choose classification for a categorical target or regression for a numerical target. Select methods that fit your questions and explain your choices.

## Project requirements

1. **Choose and explore a dataset.** Cite the source and describe what one observation represents, how the data were collected (if known), the available features, and the target. State both research questions. Reserve a test set for the prediction task, choosing a random, grouped, or chronological split appropriate to how the model would be used. Explore the training data with summaries and figures. Examine the target distribution, missing values, duplicates, and relationships relevant to your questions. Explain how your findings informed cleaning, encoding, scaling, or feature selection.
2. **Investigate structure with unsupervised learning.** Choose and apply at least two unsupervised methods to the training features, such as PCA and clustering, or two clustering algorithms. Exclude the prediction target and features that reveal it. Describe the inputs, preprocessing, and main settings for each method. Present evidence appropriate to each output, such as explained variance and loadings for PCA or group sizes and representative observations for clustering. Explain where the methods agree or what different aspects of the data they reveal.
3. **Train and evaluate supervised models.** Compare at least two supervised methods with a simple baseline on the same validation split or folds. Choose a primary metric and explain what it measures for your problem. Fit preprocessing within each training split, including any unsupervised transformation used by a predictor. Use validation results to select a model and its settings. Evaluate the selected model on the reserved test set. Show where it succeeds or fails using evidence such as a confusion matrix for classification or a residual plot for regression.
4. **Answer your questions.** Identify a concrete finding from each analysis. Discuss whether the structure discovered in the features helps explain an observed prediction result. Describe a limitation and a follow-up investigation.

## Deliverables and grading

Submit your [completed LaTeX report](../tex/final-project-report.tex), compiled PDF, figure files, and a notebook or script that reproduces the reported results. Include data access instructions, package versions, and any random seeds.

| Evidence assessed | Points |
| --- | ---: |
| Research questions, dataset exploration, preparation, and split design | 25 |
| Choice, application, and interpretation of unsupervised methods | 25 |
| Supervised comparison, validation, held-out evaluation, and error analysis | 30 |
| Answers supported by evidence, connection between analyses, and limitations | 15 |
| Reproducibility and clear presentation | 5 |
| **Total** | **100** |
