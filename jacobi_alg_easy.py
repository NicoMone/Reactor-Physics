'''
    Metodo di Jacobi,
    risolve un sistema lineare Ax = b mediante iterazione
    consiste nel dividere la matrice A in una matrice diagonale D e una matrice -E contenente il resto
        D = diag{a_11, a_22, ..., a_nn}
        -E = A - D
    Poi si riscrive il sistema come 
        phi = D^(-1) * (E * phi + s )
        H =  D^(-1) * E
        q = D^(-1) * s
'''
import os
import numpy as np

def jacobi(A, S):
    n = A.shape[0]
    phi = np.zeros(n)
    phi_new = np.zeros(n)
    
    # Calcolo della matrice H e del vettore q
    D_inv = np.diag(1 / np.diag(A))
    E = -A + np.diag(np.diag(A))
    H = D_inv @ E
    q = D_inv @ S

    phi = q # CONDIZIONE INIZIALE: phi^(0) = q
    
    # Iterazione fino alla convergenza
    tol = 1e-10
    max_iter = 1000
    for k in range(max_iter+1):
        phi_new = H @ phi + q
        if np.linalg.norm(phi_new - phi, ord=np.inf) < tol:
            break
        phi = phi_new.copy()

    rho = np.max(np.abs(np.linalg.eigvals(H)))
    return phi, k, rho


# Lettura del file: prime n colonne -> A, ultima colonna -> S
percorso = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jacobi_sistema.txt")
dati = np.loadtxt(percorso, dtype=float)
n = dati.shape[0] # numero di righe = equazioni
A = dati[:, :n]
S = dati[:, n]

phi, k, rho = jacobi(A, S)

print("Soluzione (Jacobi):", phi)
print("Verifica np.linalg.solve:", np.linalg.solve(A, S))

print(f"\nRaggio spettrale di H: {rho:.4f}")