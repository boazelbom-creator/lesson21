"""Main execution script for Iris classification with Naive Bayes."""
import numpy as np
import matplotlib.pyplot as plt
import logging
import os
import sys

from utils import (setup_logging, load_iris_data, train_test_split,
                   calculate_accuracy, confusion_matrix, get_feature_names, get_class_names)
from naive_bayes import GaussianNaiveBayes


def plot_accuracy(accuracy):
    """Generate and save accuracy bar chart."""
    try:
        logging.info("Generating accuracy bar chart")
        plt.figure(figsize=(8, 6))
        plt.bar(['Test Accuracy'], [accuracy * 100], color='steelblue', width=0.5)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.title('Naive Bayes Classifier - Test Accuracy', fontsize=14, fontweight='bold')
        plt.ylim([0, 105])
        plt.grid(axis='y', alpha=0.3)
        for i, v in enumerate([accuracy * 100]):
            plt.text(i, v + 2, f'{v:.2f}%', ha='center', fontweight='bold')
        plt.tight_layout()
        os.makedirs('output', exist_ok=True)
        plt.savefig('output/accuracy_chart.png', dpi=300)
        plt.close()
        logging.info("Accuracy chart saved to output/accuracy_chart.png")
    except Exception as e:
        logging.error(f"Failed to generate accuracy chart: {str(e)}")
        raise


def plot_confusion_matrix(cm, class_names):
    """Generate and save confusion matrix heatmap."""
    try:
        logging.info("Generating confusion matrix heatmap")
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues', aspect='auto')

        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        for i in range(len(class_names)):
            for j in range(len(class_names)):
                text = ax.text(j, i, cm[i, j], ha="center", va="center",
                              color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight='bold')

        ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig('output/confusion_matrix.png', dpi=300)
        plt.close()
        logging.info("Confusion matrix saved to output/confusion_matrix.png")
    except Exception as e:
        logging.error(f"Failed to generate confusion matrix: {str(e)}")
        raise


def plot_histograms(X_train, y_train, feature_names, class_names):
    """Generate and save histograms of training data features."""
    try:
        logging.info("Generating training data histograms")
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        colors = ['red', 'green', 'blue']

        for idx, feature_name in enumerate(feature_names):
            ax = axes[idx]
            for class_idx, class_name in enumerate(class_names):
                class_data = X_train[y_train == class_idx, idx]
                ax.hist(class_data, bins=15, alpha=0.6, label=class_name, color=colors[class_idx], edgecolor='black')

            ax.set_xlabel(feature_name + ' (cm)', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{feature_name} Distribution', fontsize=12, fontweight='bold')
            ax.legend(loc='upper right')
            ax.grid(axis='y', alpha=0.3)

        plt.suptitle('Training Data Feature Distributions by Class', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig('output/training_data_histogram.png', dpi=300)
        plt.close()
        logging.info("Histograms saved to output/training_data_histogram.png")
    except Exception as e:
        logging.error(f"Failed to generate histograms: {str(e)}")
        raise


def main():
    """Main execution function."""
    try:
        logger = setup_logging()
        logging.info("=" * 60)
        logging.info("Starting Iris Classification with Naive Bayes")
        logging.info("=" * 60)

        X, y = load_iris_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        nb_classifier = GaussianNaiveBayes()
        nb_classifier.fit(X_train, y_train)

        y_pred = nb_classifier.predict(X_test)

        accuracy = calculate_accuracy(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, num_classes=3)

        logging.info("=" * 60)
        logging.info(f"RESULTS: Accuracy = {accuracy*100:.2f}%")
        logging.info("=" * 60)

        feature_names = get_feature_names()
        class_names = get_class_names()

        plot_accuracy(accuracy)
        plot_confusion_matrix(cm, class_names)
        plot_histograms(X_train, y_train, feature_names, class_names)

        logging.info("=" * 60)
        logging.info("Execution completed successfully!")
        logging.info("=" * 60)

    except Exception as e:
        logging.error(f"Critical error in main execution: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
