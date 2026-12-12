import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return [round(x, 5) for x in X@weights]

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        return round(((1/model_prediction.shape[0]) *np.sum((model_prediction - ground_truth)**2)), 5)
