# Credit Card Fraud Detection System

## Overview

This project builds a fraud detection system for highly imbalanced transaction data.
The objective is not maximizing accuracy, but designing a system that can detect rare fraud cases while controlling false alarms.

---

## Problem Definition

The dataset is extremely imbalanced:

* Fraud cases: ~0.17%
* Normal transactions: ~99.83%

A naive model achieves over 99% accuracy by predicting all transactions as non-fraud, making accuracy an unreliable metric.

### Real Objective

* Maximize fraud detection (Recall)
* Minimize false alerts (Precision)
* Design a controllable decision system

---

## Methodology

### 1. Baseline Model

* Logistic Regression without balancing
* Result: high accuracy, poor fraud detection

---

### 2. Class Weighting

* Increased penalty for misclassifying fraud
* Result: significant improvement in recall

---

### 3. Threshold Optimization

Instead of using the default probability threshold (0.5), different thresholds were evaluated.

* Lower threshold → higher recall, more false positives
* Higher threshold → higher precision, fewer false positives

Optimal threshold selected: **0.85**

---

### 4. SMOTE Evaluation

* Synthetic oversampling applied to training data
* Result: no significant improvement due to strong feature separability

---

### 5. Boosting Model

* Gradient Boosting Classifier used for comparison
* Result:

  * Higher precision
  * Lower recall

---

### 6. Hybrid Decision System

Two models were combined:

* Logistic Regression → detects potential fraud (high recall)
* Gradient Boosting → confirms fraud (high precision)

#### Strategies

**Conservative Mode (AND logic)**

* Predict fraud only when both models agree
* High precision (~0.88)
* Very low false positives
* Moderate recall (~0.68)

**Aggressive Mode (OR logic)**

* Predict fraud if either model flags it
* High recall (~0.86)
* Higher false positives

---

## Final System Design

Instead of selecting a single model, the system supports multiple operating modes:

* Aggressive Mode → maximize fraud detection
* Balanced Mode → tuned Logistic Regression
* Conservative Mode → minimize false alarms

---

## Results Summary

| Model               | Recall | Precision | Behavior         |
| ------------------- | ------ | --------- | ---------------- |
| Logistic Regression | ~0.86  | ~0.14     | High detection   |
| Gradient Boosting   | ~0.68  | ~0.87     | High confidence  |
| Hybrid (AND)        | ~0.68  | ~0.88     | Low false alarms |
| Hybrid (OR)         | ~0.86  | ~0.15     | High detection   |

---

## Key Insights

* Accuracy is not meaningful in imbalanced datasets
* Threshold tuning is a critical control mechanism
* Model choice depends on business trade-offs
* Combining models can create flexible decision systems

---

## Visualizations

The project includes:

* Confusion Matrix
* Precision–Recall Curve
* ROC Curve
* Threshold vs Metrics Curve
* Model Comparison Plots

---

## Future Work

* Integrate XGBoost for performance improvement
* Deploy system as an API
* Add real-time decision control (threshold tuning)
* Introduce cost-sensitive optimization
