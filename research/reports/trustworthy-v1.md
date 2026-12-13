# Measured validation calibration and routing

Frozen fusion accuracy 89.09%, macro F1 88.60%. Temperature 0.32478013885673773. Cross-fitted ECE 0.0435144 vs raw 0.4101203; NLL 0.316673 vs 0.859133; multiclass Brier 0.160011 vs 0.362746. Full-validation fitted ECE 0.0363814. All predictions unchanged. Five-fold calibration diagnostics reuse previously selected validation data, not independent testing.

The frozen threshold is 0.70. 303/339 archive candidates (89.38% coverage); 284 correct, 19 errors (93.73% accepted accuracy, 6.27% selective risk). 36 review candidates, containing 18 of 37 original errors. Nominal Wilson lower bound 90.41%, used for screening, not a post-selection risk guarantee. Missing OCR always requires review. The test set has not been evaluated at this point. Explanation output quality has not been independently verified.
