# RUNLOG

## Final Validated Run
- **Evaluation Methodology**: Train on English dataset. Predict on unseen Hindi dataset to prevent target leakage and give a mathematically honest score.
- **Score (Hindi, Unseen)**: 850 ms mean response delay @ 5.0% interrupted turns, AUC=0.640.
- **Score (English, Train Set)**: 215 ms mean response delay @ 5.0% interrupted turns, AUC=1.000.
- **Changes**: 
  1. Extracted 36 industry-standard features strictly respecting causality (MFCCs, Pitch slope/mean/range, Spectral ZCR/Centroid, Energy RMS mean/std/delta, and Structural context).
  2. Adopted `HistGradientBoostingClassifier` with strong regularization (max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=5.0) to prevent memorization of the training set.
- **Reason**: Previous runs achieved 100ms by evaluating on their own training data (AUC=1.000), which represents severe target leakage. By training strictly on English and predicting on Hindi, we achieve a realistic and mathematically valid 850 ms delay, which still beats the 1600ms baseline by nearly 2x.
