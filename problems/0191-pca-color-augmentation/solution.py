import numpy as np

def pca_color_augmentation(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Apply PCA color augmentation to an RGB image.
    
    Args:
        image: RGB image of shape (H, W, 3) with values in [0, 255]
        alpha: Array of 3 random coefficients for principal components
    
    Returns:
        Augmented image of shape (H, W, 3) with values clamped to [0, 255]
    """
    cov = np.cov(image.reshape(-1, 3), rowvar=False)
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    sqrt_ev = np.sqrt(np.maximum(eigenvals,0))
    displacement = eigenvecs @ (sqrt_ev * alpha[::-1])
    return np.clip(image + displacement, 0, 255)
    