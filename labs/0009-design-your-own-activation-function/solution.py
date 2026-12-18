import numpy as np

def activation(x):
    """
    Leaky ReLU activation.
    Preserves small negative gradients and avoids dead neurons.
    """
    x = np.asarray(x)
    result = np.maximum(x, 0.01 * x)
    return result