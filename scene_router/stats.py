"""Four plain picture statistics and a softmax regression on them: a check on whether the sources of the classes can be
told apart without looking at what is in the picture (baseline B2)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from .prep import JPEG_QUALITY

NAMES = ("log JPEG bytes", "mean Laplacian", "mean saturation", "mean brightness")


def features(square: np.ndarray) -> np.ndarray:
    """Size in bytes (log) of the picture as JPEG at quality 75, mean absolute Laplacian of the grey picture, mean saturation
    and mean brightness (0 to 1)."""
    ok, buf = cv2.imencode(".jpg", square[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    grey = cv2.cvtColor(square, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(square, cv2.COLOR_RGB2HSV)
    return np.array([np.log(len(buf)), np.abs(cv2.Laplacian(grey, cv2.CV_32F)).mean(), hsv[:, :, 1].mean() / 255.0, hsv[:, :, 2].mean() / 255.0])


class Softmax:
    """Multinomial logistic regression with a small ridge, fitted by L-BFGS on standardised inputs."""

    def __init__(self, n_classes: int = 3, ridge: float = 1e-3):
        self.k, self.ridge = n_classes, ridge

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Softmax":
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        z = np.hstack([(x - self.mu) / self.sd, np.ones((len(x), 1))])
        onehot = np.eye(self.k)[y]

        def loss(w):
            w = w.reshape(z.shape[1], self.k)
            logits = z @ w
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(1, keepdims=True)
            value = -np.log(p[np.arange(len(y)), y] + 1e-12).mean() + self.ridge * (w[:-1] ** 2).sum()
            grad = z.T @ (p - onehot) / len(y)
            grad[:-1] += 2 * self.ridge * w[:-1]
            return value, grad.ravel()

        res = minimize(loss, np.zeros(z.shape[1] * self.k), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.w = res.x.reshape(z.shape[1], self.k)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = np.hstack([(x - self.mu) / self.sd, np.ones((len(x), 1))])
        logits = z @ self.w
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)
