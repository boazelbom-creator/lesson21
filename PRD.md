# Product Requirements Document (PRD)
## Iris Classification with Naive Bayes Classifier

---

### 1. Project Overview

**Project Name:** Iris Dataset Naive Bayes Classifier

**Version:** 1.0

**Date:** 2025-11-30

**Purpose:** Develop a Python-based machine learning project that implements a Gaussian Naive Bayes classifier from scratch to classify iris flower species using the Iris dataset.

---

### 2. Objectives

- Implement a complete machine learning pipeline without using high-level ML libraries
- Demonstrate understanding of Naive Bayes classification algorithm
- Provide comprehensive logging and error handling
- Generate visual analytics for model performance and data distribution
- Follow best practices for Python project structure

---

### 3. Functional Requirements

#### 3.1 Data Management
- **FR-1.1:** Load Iris dataset using only `numpy` library (no sklearn for data loading)
- **FR-1.2:** Split dataset into 75% training and 25% testing sets
- **FR-1.3:** Handle data preprocessing (normalization not required for Naive Bayes)

#### 3.2 Machine Learning Implementation
- **FR-2.1:** Implement Gaussian Naive Bayes classifier from scratch
- **FR-2.2:** Use Gaussian (normal) distribution assumption for continuous features
- **FR-2.3:** Train model on 75% of data
- **FR-2.4:** Predict classes for 25% test set
- **FR-2.5:** Calculate prediction accuracy
- **FR-2.6:** Generate confusion matrix

#### 3.3 Logging System
- **FR-3.1:** Log all execution steps to `logs/execution.log`
- **FR-3.2:** Log all errors and exceptions to `logs/error.log`
- **FR-3.3:** Include timestamps in all log entries
- **FR-3.4:** Log key metrics (accuracy, data split info, etc.)

#### 3.4 Visualization
- **FR-4.1:** Generate accuracy bar chart using `matplotlib`
- **FR-4.2:** Generate confusion matrix heatmap using `matplotlib`
- **FR-4.3:** Generate histogram of training data features in discrete ranges
- **FR-4.4:** Save all visualizations to `output/` directory
- **FR-4.5:** Use clear labels, titles, and color schemes

#### 3.5 Error Handling
- **FR-5.1:** Implement try-catch blocks for critical operations
- **FR-5.2:** Handle file I/O errors gracefully
- **FR-5.3:** Validate data integrity before processing
- **FR-5.4:** Provide meaningful error messages

---

### 4. Technical Requirements

#### 4.1 Project Structure
```
lesson21/
├── src/
│   ├── main.py           (≤150 lines) - Entry point, orchestration, visualization
│   ├── naive_bayes.py    (≤150 lines) - Naive Bayes implementation
│   └── utils.py          (≤150 lines) - Data loading, logging, utilities
├── logs/
│   ├── execution.log     (Generated at runtime)
│   └── error.log         (Generated at runtime)
├── output/
│   ├── accuracy_chart.png
│   ├── confusion_matrix.png
│   └── training_data_histogram.png
├── data/
│   └── iris.csv          (Iris dataset)
├── requirements.txt
├── PRD.md
└── README.md
```

#### 4.2 Python Environment
- **TR-2.1:** Python 3.8 or higher
- **TR-2.2:** Virtual environment (venv)
- **TR-2.3:** Dependencies managed via `requirements.txt`

#### 4.3 Dependencies
```
numpy>=1.24.0
matplotlib>=3.7.0
```

#### 4.4 Code Organization

**main.py:**
- Entry point for the application
- Orchestrate data loading, training, prediction
- Generate visualizations (accuracy, confusion matrix, histograms)
- Handle high-level error catching

**naive_bayes.py:**
- `GaussianNaiveBayes` class
- Methods: `fit()`, `predict()`, `_calculate_prior()`, `_calculate_likelihood()`
- Implement Gaussian probability density function

**utils.py:**
- Data loading function (load Iris dataset with numpy)
- Train-test split function
- Logging configuration
- Confusion matrix calculation
- Accuracy calculation

---

### 5. Algorithm Specifications

#### 5.1 Gaussian Naive Bayes

**Mathematical Foundation:**
- Prior probability: P(y) = count(y) / total_samples
- Likelihood: P(x|y) using Gaussian distribution
- Posterior: P(y|x) ∝ P(y) × ∏P(x_i|y)

**Implementation Steps:**
1. Calculate prior probabilities for each class
2. Calculate mean and variance for each feature per class
3. Use Gaussian PDF for likelihood calculation
4. Predict class with maximum posterior probability

---

### 6. Visualization Requirements

#### 6.1 Accuracy Bar Chart
- Bar chart showing model accuracy on test set
- Y-axis: Accuracy (0-100%)
- Clear title and labels
- Saved as `output/accuracy_chart.png`

#### 6.2 Confusion Matrix Heatmap
- Heatmap visualization of confusion matrix
- Show true vs predicted labels
- Color gradient to indicate values
- Annotations showing counts
- Saved as `output/confusion_matrix.png`

#### 6.3 Training Data Histogram
- **VR-3.1:** Display histograms for all 4 features of Iris dataset
- **VR-3.2:** Use discrete ranges (bins) for continuous feature values
- **VR-3.3:** Show separate distributions for each class (species) using different colors
- **VR-3.4:** 4 subplots (one per feature): sepal length, sepal width, petal length, petal width
- **VR-3.5:** Include appropriate bin sizes to show distribution clearly
- **VR-3.6:** Add legend identifying each class
- **VR-3.7:** Clear axis labels and titles
- **VR-3.8:** Saved as `output/training_data_histogram.png`

---

### 7. Non-Functional Requirements

#### 7.1 Performance
- **NFR-1.1:** Execute complete pipeline in under 5 seconds
- **NFR-1.2:** Memory efficient implementation

#### 7.2 Code Quality
- **NFR-2.1:** Maximum 150 lines per Python file
- **NFR-2.2:** Follow PEP 8 style guidelines
- **NFR-2.3:** Include docstrings for all functions and classes
- **NFR-2.4:** Clear variable naming conventions

#### 7.3 Maintainability
- **NFR-3.1:** Modular design with separation of concerns
- **NFR-3.2:** Reusable utility functions
- **NFR-3.3:** Comprehensive logging for debugging

#### 7.4 Usability
- **NFR-4.1:** Simple execution: `python src/main.py`
- **NFR-4.2:** Clear console output with progress indicators
- **NFR-4.3:** Self-contained project (easy setup)

---

### 8. Deliverables

1. **Source Code:**
   - `src/main.py`
   - `src/naive_bayes.py`
   - `src/utils.py`

2. **Configuration:**
   - `requirements.txt`

3. **Documentation:**
   - `PRD.md` (this document)
   - `README.md` (usage instructions)

4. **Runtime Outputs:**
   - `logs/execution.log`
   - `logs/error.log`
   - `output/accuracy_chart.png`
   - `output/confusion_matrix.png`
   - `output/training_data_histogram.png`

---

### 9. Success Criteria

- **SC-1:** Naive Bayes classifier achieves >90% accuracy on test set
- **SC-2:** All code files comply with 150-line limit
- **SC-3:** Project runs without errors in fresh virtual environment
- **SC-4:** All visualizations are generated correctly (3 charts)
- **SC-5:** Logs contain comprehensive execution information
- **SC-6:** Code is well-documented and maintainable
- **SC-7:** Training data histograms clearly show feature distributions per class

---

### 10. Assumptions and Constraints

#### Assumptions:
- Iris dataset is publicly available or provided
- Python 3.8+ is available on target system
- User has basic knowledge of Python and virtual environments

#### Constraints:
- No use of sklearn for ML implementation (only for dataset reference)
- Must use numpy for numerical operations
- Each Python file limited to 150 lines
- Only matplotlib for visualizations

---

### 11. Future Enhancements (Out of Scope for v1.0)

- Support for additional datasets
- Cross-validation implementation
- Parameter tuning capabilities
- ROC curve and AUC metrics
- Interactive web dashboard
- Model persistence (save/load)
- Comparison with other classifiers
- Additional statistical visualizations

---

### 12. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Iris dataset unavailable | High | Include dataset download/generation utility |
| Line limit constraint | Medium | Careful code organization and refactoring |
| Numerical instability | Medium | Use log probabilities to prevent underflow |
| Poor accuracy | Medium | Ensure correct implementation of Gaussian NB |
| Too many visualizations for line limit | Medium | Create efficient plotting helper functions |

---

### 13. Timeline (Development Phases)

1. **Phase 1:** Project setup and structure (10%)
2. **Phase 2:** Utility functions and logging (20%)
3. **Phase 3:** Naive Bayes implementation (30%)
4. **Phase 4:** Main orchestration and visualization (25%)
5. **Phase 5:** Testing and documentation (15%)

---

**Document Status:** Approved for Implementation

**Last Updated:** 2025-11-30
