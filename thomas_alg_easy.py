"""
Algoritmo di Thomas, 
sistema tridiagonale A*phi = S con A in forma:

Il file di testo contiene n righe, ciascuna con n+1 numeri separati
da spazi: le prime n colonne sono i coefficienti della matrice A,
la colonna n+1-esima e' il termine noto S_i.

Esempio di file "sistema.txt":
# formato dati
2 1 0 0 1       # a_12 a_12 a_13 a_14 s_1
3 5 1 0 2       # a_22 a_22 a_23 a_24 s_2
0 1 3 1 3       # a_32 a_32 a_33 a_34 s_3
0 0 4 5 4       # a_42 a_42 a_43 a_44 s_4
"""

import os
import numpy as np

"""
Formule (indici alpha e beta alla riga i, dalla teoria):
        a[i] =        w[i]          / (v[i] - u[i]*a[i-1])
        b[i] = (S[i] - u[i]*b[i-1]) / (v[i] - u[i]*a[i-1])
che usiamo per risolvere  il sistema grazie alla sostituzione all'indietro:
    phi[N]   = b[N]
    phi[N-1] = b[N-1] - a[N-1]phi[N]
        ...
    phi(2)   = b[2] - a[2]phi[3]
    phi(1)   = b[1] - a[1]phi[2]
"""
# vera e propria implementazione dell'algoritmo di Thomas
def thomas(A, S):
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


# Lettura del file: prime n colonne -> A, ultima colonna -> S
percorso = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thomas_sistema.txt")
dati = np.loadtxt(percorso, dtype=float)
n = dati.shape[0] # numero di righe = equazioni
A = dati[:, :n]
S = dati[:, n]

phi = thomas(A, S)

print("Soluzione (Thomas):", phi)
print("Verifica np.linalg.solve:", np.linalg.solve(A, S))