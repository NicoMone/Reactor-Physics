'''
    In questo file viene implementato il metodo di Gauss-Seidel per risolvere un sistema lineare H*x = S.
    Nel metodo di Gauss-Seidel, la matrice H deve essere decomposta in due matrici: 
    una triangolare inferiore L e una triangolare superiore U. 
    
    phi(m+1) = L*phi(m+1) + U*phi(m) + q
    ->      phi(m+1) = (I-L)^-1 * [ U*phi(m) + q ]
    
    Definiamo la matrice di iterazione di Gauss-Seidel come:    Hgs = (I-L)^-1 * U
    
    La convergenza del metodo di Gauss-Seidel dipende dal raggio spettrale della matrice di iterazione Hgs.
    Se rho(Hgs) < 1, allora il metodo converge.
            rho(Hgs) = rho(Hj)^2 < 1
'''

import numpy as np
import matplotlib.pyplot as plt
import os

def gauss_seidel(H, q, tol=1e-10, max_iter=1000):
    """Metodo di Gauss-Seidel: restituisce (phi, k, rho, residui).

    phi = H*phi + q = (L + U) * phi + q

    Scomposizione H = L + U, con L = tril(H) e U = triu(H).
    Iterazione: 
    phi_new = (I-L)^-1 (q + U @ phi).
    Matrice di iterazione: H_gs = -L^-1 U. Converge se rho(H_gs) < 1.
    Per matrici tridiagonali vale rho(H_gs) = rho(H_j)^2.
    """
    n = H.shape[0]
    L = np.tril(H)  # matrice triangolare inferiore (inclusa la diagonale)
    U = np.triu(H)
    IL = np.linalg.inv(np.eye(n) - L)  # (I - L)^-1
    H_gs = IL @ U
    rho = np.max(np.abs(np.linalg.eigvals(H_gs)))
    

    phi = np.zeros(n)
    residui = []
    for k in range(1, max_iter + 1):
        phi_new = H_gs @ phi + IL @ q
        residui.append(np.max(np.abs( (np.eye(n) - H) @ phi_new - q) ) )
        if np.max(np.abs(phi_new - phi)) < tol:
            break
        phi = phi_new.copy()
    return phi_new, k, rho, residui


def jacobi(A, S, tol=1e-10, max_iter=2000): # restituisce (phi, iterazioni fatte).
    '''
    A*phi = S
    (D-E)*phi = S
    phi_new = D^-1 * E * phi + D^-1 * S
    '''
    n = A.shape[0]

    D = np.diag(np.diag(A))          # matrice diagonale
    Dinv = np.diag(1 / np.diag(A))
    E = D - A                # matrice fuori diagonale cambiata di segno
    H = Dinv @ E   # D^-1 * E (inverso di D: divisione per colonna)
    q = Dinv @ S                  # D^-1 * S

    # convergenza: raggio spettrale di H 
    rho = np.max(np.abs(np.linalg.eigvals(H)))

    phi = np.zeros(n)
    errori = []          
    for k in range(1, max_iter + 1):
        phi_new = H @ phi + q
        # l'errore ha formula err(m) = phi(m) - phi,
        # ma dato che err(m) = H @ err(m-1) = H^m @ err(0), 
        # possiamo stimare l'errore considerando 
        # err(0) = phi(0) - phi_esatta = S - 
        errori.append(np.max(np.abs(phi_new - phi_esatta)))
        if np.max(np.abs(phi_new - phi)) < tol:
            break
        phi = phi_new
    return phi_new, k, rho, errori


# ---------- main ----------
percorso= os.path.join(os.path.dirname(os.path.abspath(__file__)), "gausssiedel_sistema.txt")
dati = np.loadtxt(percorso, dtype=float)
n = dati.shape[0]
A = dati[:, :n]
S = dati[:, n]

# La soluzione esatta del sistema lineare Ax = S e' data da np.linalg.solve(A, S) 
# ma noi vogliamo confrontarla con le soluzioni approssimata di Gauss-Seidel che risolve invece (I-A)^(-1)@S.  
phi_esatta = np.linalg.solve(np.eye(n) - A, S) 
# Restituisce la soluzione "esatta" di: (I-A) @ phi_esatta = S.

# ----------- Utilizzo del metodo -----------
phi_j, k_j, rho_j, res_j = jacobi(np.eye(n) - A, S)
phi_gs, k_gs, rho_gs, res_gs = gauss_seidel(A, S)

print("Soluzione esatta (np.linalg.solve):", phi_esatta)

print(f"Jacobi:       {phi_j}  ({k_j} iterazioni, rho(H_j)  = {rho_j:.4f})")
print(f"Gauss-Seidel: {phi_gs}  ({k_gs} iterazioni, rho(H_gs) = {rho_gs:.4f})")
print(f"rho(H_j)^2 = {rho_j**2:.4f}  (teoria GS per matrici tridiagonali)")
print("Errore finale Jacobi:      ", np.max(np.abs(phi_j - phi_esatta)))
print("Errore finale Gauss-Seidel:", np.max(np.abs(phi_gs - phi_esatta)))

# ---------- Grafico: convergenza dei residui ----------

plt.figure(figsize=(8, 5))
plt.semilogy(range(1, len(res_j) + 1), res_j, "o-", label=f"Jacobi (rho = {rho_j:.3f})")
plt.semilogy(range(1, len(res_gs) + 1), res_gs, "s-", label=f"Gauss-Seidel (rho = {rho_gs:.3f})")
plt.axhline(1e-10, color="gray", linestyle="--", label="tol = 1e-10")
plt.xlabel("iterazione k")
plt.ylabel("residuo  ||(I - H)*phi - q||_inf")
plt.title("Convergenza di Jacobi vs Gauss-Seidel (scala semilog)")
plt.legend(loc="lower left")
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("convergenza.png", dpi=150)
plt.show()
