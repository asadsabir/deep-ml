import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 numpy array
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
        - U: 2x2 orthogonal matrix
        - S: length-2 array of singular values
        - Vt: 2x2 orthogonal matrix (transpose of V)
    """
    # A = USVt, At = VSUt
    # AtA = VSqVt
    # AAt = USqUt
    def eigenvals(M):
        a = M[0,0]
        b = M[0,1]
        c = M[1,0]
        d = M[1,1]
        qb = a+d
        qc = a*d - b*c
        l1 = (qb + np.sqrt(qb**2 -(4*qc)))/2
        l2 = (qb - np.sqrt(qb**2 -(4*qc)))/2
        sq_S = np.array([l1,l2])
        ratio1 = (a - l1)/-b
        ratio2 = (a - l2)/-b
        ev1 = np.array([ratio1,1])
        ev2 = np.array([ratio2,1])
        ev1 = ev1/ (np.sqrt(np.sum(np.power(ev1,2))))
        ev2 = ev2/ (np.sqrt(np.sum(np.power(ev2,2))))
        eigvecs = np.stack((ev1,ev2))
        return sq_S, eigvecs
    
    AAt = A @ np.transpose(A)
    AtA = np.transpose(A) @ A
    sq_S, U = eigenvals(AAt)
    sq_S2, V = eigenvals(AtA)
    #print(np.transpose(U) @ np.diag(np.sqrt(sq_S)) @ V)
    # print(U)
    # print(np.sqrt(sq_S))
    # print(np.transpose(V))
    return np.transpose(U), np.sqrt(sq_S), V
    

    
    





