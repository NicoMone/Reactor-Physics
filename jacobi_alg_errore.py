"""
Risolve un sistema tridiagonale A*phi = S con l'algoritmo di Thomas.

Il file di testo contiene n righe, ciascuna con n+1 numeri separati
da spazi: le prime n colonne sono i coefficienti della matrice A,
la colonna n+1-esima e' il termine noto S_i.

Esempio di file "sistema.txt":

2 1 0 0 1
3 5 1 0 2
0 1 3 1 3
0 0 4 5 4
"""

import numpy as np
import matplotlib.pyplot as plt

# Lettura del file: prime n colonne -> A, ultima colonna -> S
dati = np.loadtxt("sistema.txt", dtype=float)
n = dati.shape[0]
A = dati[:, :n]
S = dati[:, n]


def thomas(A, S):
    """Algoritmo di Thomas: restituisce la soluzione phi di A*phi = S.

    v[i] : diagonale principale        (riga i, colonna i)
    w[i] : sopra-diagonale             (riga i, colonna i+1)
    u[i] : sotto-diagonale             (riga i, colonna i-1)

    Formule (indici allineati alla riga i, come in teoria):
        a[i] =        w[i]          / (v[i] - u[i]*a[i-1])
        b[i] = (S[i] - u[i]*b[i-1]) / (v[i] - u[i]*a[i-1])
    """
    n = A.shape[0]
    u, v, w = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        v[i] = A[i, i]
        if i > 0:
            u[i] = A[i, i - 1]   # coefficiente sotto la riga i
        if i < n - 1:
            w[i] = A[i, i + 1]   # coefficiente sopra la riga i

    a, b = np.zeros(n), np.zeros(n)
    a[0] = w[0] / v[0]
    b[0] = S[0] / v[0]

    for i in range(1, n):
        denom = v[i] - u[i] * a[i - 1]
        a[i] = w[i] / denom if i < n - 1 else 0.0
        b[i] = (S[i] - u[i] * b[i - 1]) / denom

    # back-substitution
    phi = np.zeros(n)
    phi[n - 1] = b[n - 1]
    for i in range(n - 2, -1, -1):
        phi[i] = b[i] - a[i] * phi[i + 1]
    return phi


def jacobi(A, S, tol=1e-10, max_iter=1000):
    """Metodo di Jacobi: restituisce (phi, iterazioni fatte).

    Scomposizione: A = D + E, con D diagonale e E = A - D (fuori diagonale).
    Iterazione: phi_new = H*phi + g, con H = D^-1 * E e g = D^-1 * S.
    Converge se il raggio spettrale di H e' < 1 (garantito se A e'
    diagonalmente dominante).
    """
    n = A.shape[0]
    diag = np.diag(A)        # termini della diagonale, vettore

    D = np.diag(diag)        # matrice diagonale
    E = A - D                # matrice fuori diagonale
    H = E / diag[:, np.newaxis]   # D^-1 * E (inverso di D: divisione per colonna)
    g = S / diag                  # D^-1 * S

    # convergenza: raggio spettrale di H (stabilita diagonal dominance -> < 1)
    rho = np.max(np.abs(np.linalg.eigvals(H)))

    phi = np.zeros(n)
    errori = []          # residuo ||A*phi - S||_inf a ogni iterazione
    for k in range(1, max_iter + 1):
        phi_new = g - H @ phi
        errori.append(np.max(np.abs(A @ phi_new - S)))
        if np.max(np.abs(phi_new - phi)) < tol:
            break
        phi = phi_new
    return phi_new, k, rho, errori


phi = thomas(A, S)
print("Soluzione (Thomas):", phi)

phi_j, k, rho, errori = jacobi(A, S)
print(f"Soluzione (Jacobi, {k} iterazioni):", phi_j)
print(f"Raggio spettrale di H: {rho:.4f}")

phi_esatta = np.linalg.solve(A, S)
print("Verifica np.linalg.solve:", phi_esatta)
print("Errore finale Jacobi:", np.max(np.abs(phi_j - phi_esatta)))

# Plot: convergenza dell'errore (residuo) in scala semilogaritmica.
# La retta con pendenza ~ log(rho) conferma la teoria: errore ~ rho^k.
plt.figure()
plt.semilogy(range(1, len(errori) + 1), errori, "o-", label="residuo ||A*phi-S||_inf")
plt.axhline(1e-10, color="gray", linestyle="--", label="tol")
plt.xlabel("iterazione k")
plt.ylabel("errore")
plt.title(f"Convergenza di Jacobi (rho(H) = {rho:.4f})")
plt.legend()
plt.grid(True, which="both")
plt.savefig("convergenza_jacobi.png", dpi=150)
plt.show()