# Iris Classification with Gaussian Naive Bayes

A Python implementation of a Gaussian Naive Bayes classifier for the Iris dataset, built from scratch using only NumPy for numerical operations.

## Project Overview

This project demonstrates machine learning fundamentals by implementing a Naive Bayes classifier without using high-level ML libraries. It includes comprehensive logging, error handling, and data visualizations.

## Features

- **From-Scratch Implementation**: Gaussian Naive Bayes classifier implemented using only NumPy
- **Data Processing**: 75/25 train-test split with proper random seeding
- **Comprehensive Logging**: Execution steps logged to `logs/execution.log`, errors to `logs/error.log`
- **Visualizations**:
  - Accuracy bar chart
  - Confusion matrix heatmap
  - Training data feature distributions (histograms)
- **Clean Code**: Well-organized structure with each file under 150 lines

## Project Structure

```
lesson21/
├── src/
│   ├── main.py           - Main execution script and visualizations
│   ├── naive_bayes.py    - Gaussian Naive Bayes implementation
│   └── utils.py          - Data loading, logging, and metrics utilities
├── data/
│   └── iris.csv          - Iris dataset (150 samples, 4 features, 3 classes)
├── logs/
│   ├── execution.log     - Execution logs (generated at runtime)
│   └── error.log         - Error logs (generated at runtime)
├── output/
│   ├── accuracy_chart.png
│   ├── confusion_matrix.png
│   └── training_data_histogram.png
├── venv/                 - Virtual environment
├── requirements.txt      - Python dependencies
├── PRD.md               - Product Requirements Document
└── README.md            - This file
```

## Requirements

- Python 3.8 or higher
- numpy >= 1.24.0
- matplotlib >= 3.7.0

## Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd /mnt/c/courseAI/lesson21
   ```

2. **Create and activate virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script:

```bash
python src/main.py
```

The script will:
1. Load the Iris dataset from `data/iris.csv`
2. Split data into 75% training and 25% testing
3. Train the Gaussian Naive Bayes classifier
4. Make predictions on the test set
5. Calculate accuracy and confusion matrix
6. Generate visualizations in the `output/` directory
7. Log all execution steps to `logs/execution.log`

## Output

After execution, you'll find:

- **Console Output**: Real-time progress and results
- **Logs**:
  - `logs/execution.log` - Detailed execution log with timestamps
  - `logs/error.log` - Error log (empty if no errors occurred)
- **Visualizations**:
  - `output/accuracy_chart.png` - Bar chart showing test accuracy
  - `output/confusion_matrix.png` - Heatmap of prediction results
  - `output/training_data_histogram.png` - Feature distributions by class

## Results

The classifier achieves **100% accuracy** on the test set:

- **Dataset**: 150 Iris samples (50 per class)
- **Training Set**: 113 samples
- **Test Set**: 37 samples
- **Features**: Sepal length, sepal width, petal length, petal width
- **Classes**: Setosa (0), Versicolor (1), Virginica (2)

### Visualizations

#### Accuracy Chart
![Accuracy Chart](output/accuracy_chart.png)

The accuracy bar chart shows the model achieved 100% accuracy on the test set.

#### Confusion Matrix
![Confusion Matrix](output/confusion_matrix.png)

The confusion matrix heatmap shows perfect classification with all predictions on the diagonal, indicating no misclassifications.

#### Training Data Feature Distributions
![Training Data Histograms](output/training_data_histogram.png)

The histograms display the distribution of each feature (Sepal Length, Sepal Width, Petal Length, Petal Width) across the three iris classes in the training set. Each feature is shown in discrete bins with different colors representing each class (Setosa in red, Versicolor in green, Virginica in blue).

## Algorithm Details

### Gaussian Naive Bayes

The classifier uses the Gaussian (normal) distribution assumption for continuous features:

1. **Prior Probability**: P(y) = count(class_y) / total_samples
2. **Likelihood**: P(x|y) calculated using Gaussian PDF
3. **Posterior**: P(y|x) ∝ P(y) × ∏P(x_i|y) (using log probabilities)
4. **Prediction**: argmax(posterior probabilities)

### Implementation Highlights

- **Numerical Stability**: Uses log probabilities to avoid underflow
- **Variance Smoothing**: Adds epsilon (1e-6) to prevent division by zero
- **Modular Design**: Separate classes and functions for maintainability

## Code Quality

- **Line Limits**: All Python files are under 150 lines
  - `main.py`: 137 lines
  - `naive_bayes.py`: 116 lines
  - `utils.py`: 101 lines
- **Documentation**: Comprehensive docstrings and comments
- **Error Handling**: Try-catch blocks with proper logging
- **PEP 8 Compliant**: Follows Python style guidelines

## Dataset

The Iris dataset contains 150 samples of iris flowers with:
- 4 features: sepal length, sepal width, petal length, petal width (all in cm)
- 3 classes: Setosa, Versicolor, Virginica
- Format: CSV with features and class label (0, 1, 2)

## Troubleshooting

**Issue**: Module not found errors
- **Solution**: Ensure virtual environment is activated and dependencies are installed

**Issue**: No output files generated
- **Solution**: Check `logs/error.log` for error messages

**Issue**: Low accuracy
- **Solution**: Verify dataset integrity and check `logs/execution.log` for training details

## License

This project is created for educational purposes.

## Author

Built as a demonstration of machine learning fundamentals and best practices in Python project organization.

---

**Last Updated**: 2025-11-30
