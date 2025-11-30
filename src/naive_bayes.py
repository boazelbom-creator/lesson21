"""Gaussian Naive Bayes classifier implementation from scratch."""
import numpy as np
import logging


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier using maximum likelihood estimation."""

    def __init__(self):
        """Initialize the classifier."""
        self.classes = None
        self.priors = None
        self.means = None
        self.variances = None
        logging.info("Gaussian Naive Bayes classifier initialized")

    def fit(self, X, y):
        """Train the Naive Bayes classifier.

        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training labels, shape (n_samples,)
        """
        try:
            logging.info("Training Naive Bayes classifier")
            self.classes = np.unique(y)
            n_classes = len(self.classes)
            n_features = X.shape[1]

            self.means = np.zeros((n_classes, n_features))
            self.variances = np.zeros((n_classes, n_features))
            self.priors = np.zeros(n_classes)

            for idx, c in enumerate(self.classes):
                X_c = X[y == c]
                self.means[idx, :] = X_c.mean(axis=0)
                self.variances[idx, :] = X_c.var(axis=0)
                self.priors[idx] = X_c.shape[0] / X.shape[0]

            logging.info(f"Training complete: {n_classes} classes, {n_features} features")
            for idx, c in enumerate(self.classes):
                logging.info(f"Class {int(c)}: prior={self.priors[idx]:.4f}")

        except Exception as e:
            logging.error(f"Training failed: {str(e)}")
            raise

    def _gaussian_pdf(self, x, mean, variance):
        """Calculate Gaussian probability density function.

        Args:
            x: Input value
            mean: Mean of the distribution
            variance: Variance of the distribution

        Returns:
            Probability density
        """
        eps = 1e-6
        variance = variance + eps
        coefficient = 1.0 / np.sqrt(2 * np.pi * variance)
        exponent = np.exp(-((x - mean) ** 2) / (2 * variance))
        return coefficient * exponent

    def _calculate_posterior(self, x):
        """Calculate posterior probability for each class.

        Args:
            x: Single sample, shape (n_features,)

        Returns:
            Posterior probabilities for each class
        """
        posteriors = []

        for idx, c in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            likelihood = np.sum(np.log(self._gaussian_pdf(x, self.means[idx], self.variances[idx])))
            posterior = prior + likelihood
            posteriors.append(posterior)

        return posteriors

    def predict(self, X):
        """Predict class labels for samples.

        Args:
            X: Test features, shape (n_samples, n_features)

        Returns:
            Predicted labels, shape (n_samples,)
        """
        try:
            logging.info(f"Predicting labels for {X.shape[0]} samples")
            predictions = []

            for x in X:
                posteriors = self._calculate_posterior(x)
                predicted_class = self.classes[np.argmax(posteriors)]
                predictions.append(predicted_class)

            logging.info("Prediction complete")
            return np.array(predictions)

        except Exception as e:
            logging.error(f"Prediction failed: {str(e)}")
            raise

    def get_params(self):
        """Return learned parameters."""
        return {
            'classes': self.classes,
            'priors': self.priors,
            'means': self.means,
            'variances': self.variances
        }
