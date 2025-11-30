"""Utility functions for data loading, logging, and metrics calculation."""
import numpy as np
import logging
import os
from datetime import datetime


def setup_logging():
    """Configure logging to execution.log and error.log."""
    os.makedirs('logs', exist_ok=True)

    exec_handler = logging.FileHandler('logs/execution.log', mode='w')
    exec_handler.setLevel(logging.INFO)
    exec_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    error_handler = logging.FileHandler('logs/error.log', mode='w')
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(exec_handler)
    logger.addHandler(error_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    return logger


def load_iris_data(file_path='data/iris.csv'):
    """Load Iris dataset from CSV using numpy only."""
    try:
        logging.info(f"Loading Iris dataset from {file_path}")
        data = np.loadtxt(file_path, delimiter=',')
        X = data[:, :-1]
        y = data[:, -1].astype(int)
        logging.info(f"Dataset loaded successfully: {X.shape[0]} samples, {X.shape[1]} features")
        logging.info(f"Classes: {np.unique(y)}")
        return X, y
    except Exception as e:
        logging.error(f"Failed to load dataset: {str(e)}")
        raise


def train_test_split(X, y, test_size=0.25, random_state=42):
    """Split data into training and testing sets."""
    try:
        logging.info(f"Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")
        np.random.seed(random_state)
        indices = np.random.permutation(len(X))
        test_size_count = int(len(X) * test_size)
        test_indices = indices[:test_size_count]
        train_indices = indices[test_size_count:]

        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]

        logging.info(f"Train set: {len(X_train)} samples")
        logging.info(f"Test set: {len(X_test)} samples")
        return X_train, X_test, y_train, y_test
    except Exception as e:
        logging.error(f"Failed to split data: {str(e)}")
        raise


def calculate_accuracy(y_true, y_pred):
    """Calculate accuracy score."""
    try:
        accuracy = np.mean(y_true == y_pred)
        logging.info(f"Accuracy calculated: {accuracy*100:.2f}%")
        return accuracy
    except Exception as e:
        logging.error(f"Failed to calculate accuracy: {str(e)}")
        raise


def confusion_matrix(y_true, y_pred, num_classes=3):
    """Calculate confusion matrix."""
    try:
        logging.info("Calculating confusion matrix")
        matrix = np.zeros((num_classes, num_classes), dtype=int)
        for true_label, pred_label in zip(y_true, y_pred):
            matrix[int(true_label), int(pred_label)] += 1
        logging.info("Confusion matrix calculated successfully")
        return matrix
    except Exception as e:
        logging.error(f"Failed to calculate confusion matrix: {str(e)}")
        raise


def get_feature_names():
    """Return Iris feature names."""
    return ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']


def get_class_names():
    """Return Iris class names."""
    return ['Setosa', 'Versicolor', 'Virginica']
