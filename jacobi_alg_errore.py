"""
Risolviamo un sistema in forma A*phi=s con il Metodo di Jacobi

Scomposizione: A = D - E, con D diagonale e E = D - A (fuori diagonale cambiato di segno).
Iterazione: 
    phi_new = H*phi + g; 
    H = (D^-1 * E); 
    q = (D^-1 * S).

Converge se il raggio spettrale di H e' < 1 (garantito se A e'
diagonalmente dominante).


Il file di testo contiene n righe, ciascuna con n+1 numeri separati
da spazi: le prime n colonne sono i coefficienti della matrice A,
la colonna n+1-esima e' il termine noto S_i.

Esempio di file "jacobi_sistema.txt":

8 1 -3 6 3 1       
3 9 1 -5 -2 -1      
-3 1 6 -1 1 3       
-2 9 4 7 4 4 
2 3 -1 4 5 8
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Lettura del file: prime n colonne -> A, ultima colonna -> S
percorso = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jacobi_sistema.txt")
dati = np.loadtxt(percorso, dtype=float)
n = dati.shape[0]
A = dati[:, :n]
S = dati[:, n]

phi_esatta = np.linalg.solve(A, S)

def jacobi(A, S, tol=1e-10, max_iter=2000): # restituisce (phi, iterazioni fatte).
    n = A.shape[0]

    D = np.diag(np.diag(A))          # matrice diagonale
    Dinv = np.diag(1 / np.diag(A))
    E = D - A                # matrice fuori diagonale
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


phi_j, k, rho, errori = jacobi(A, S)
print(f"Soluzione (Jacobi, {k} iterazioni):", phi_j)
print(f"Raggio spettrale di H: {rho:.4f}")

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

'''
    Nel ciclo abbiamo calcolato l'errore con la definizione err(m) = phi(m) - phi_esatta, ma in generale non conosciamo la soluzione esatta.
    Possiamo stimare l'errore usando la relazione err(m) = H @ err(m-1) = H^m @ err(0), quindi l'errore a ogni iterazione può essere stimato 
    come ||err(m)|| <= ||H||^m * ||err(0)||, 
    dove ||H|| è la norma di H e ||err(0)|| è l'errore iniziale. 
    Il limite per m -> inf di ||err(m+1)|| / ||err(m)|| = rho(H), 
    quindi il raggio spettrale di H determina la velocità di convergenza dell'algoritmo.
    Il tasso di convergenza medio dopo m iterazioni può essere stimato come 
    R(m) = - ln( |H^m| ) / m, 
    dato che si può dimostrare che |H^m| ~ rho(H)^m per m grande.
    Il tasso asintotico di convergenza è quindi 
    R = - ln(rho(H)).

    Per avere convergenza è necessario che rho(H)<<1.
    rho si avvicina a 1 se la matrice A non è diagonalmente dominante, e in tal caso l'algoritmo converge molto lentamente.
'''