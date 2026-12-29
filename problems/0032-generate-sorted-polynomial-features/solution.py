import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X, degree):
    # ✏️  Your code here
    rows, columns = X.shape
    pf = []
    for r in range(rows):
        pfr = [1]
        for d in range(1,degree+1):
            combos = combinations_with_replacement(X[r].tolist(),d)
            combos = [np.prod(np.array(c)) for c in combos]
            pfr.extend(combos)
        pfr = sorted(pfr)
        pf.append(pfr)
    return np.array(pf)
        