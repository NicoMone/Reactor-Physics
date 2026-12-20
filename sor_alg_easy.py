'''
    In questo file viene implementato il metodo SOR per risolvere un sistema lineare A*x = S.
    Abbiamo visto come nel metodo di Jacobi si scompone la matrice A in una matrice diagonale D e una matrice fuori diagonale E,
    e si definisce la matrice di iterazione H_j = D^-1 * E e il termine noto q = D^-1 * S.
    Nel metodo di Gauss-Seidel invece una volta ottenuta la forma phi=H*phi+q, si scompone in due matrici:
    una triangolare inferiore L e una triangolare superiore U. 
    
    SOR è simile a Gauss-Seidel, ma introduce un parametro di rilassamento omega (0 < omega < 2) per accelerare la convergenza.

    phi(m+1) = L*phi(m+1) + U*phi(m) + q  -----> phi(m+1)-phi(m) = L*phi(m+1) + [U-I]*phi(m) + q
            "over-relaxation":      phi(m+1)-phi(m) = omega*[phi(m+1)-phi(m)]_GS
    ->      phi(m+1) = phi(m) + omega*{  L*phi(m+1) + [U-I]*phi(m) + q }
    ->      phi(m+1) = (I - omega*L)^-1 * { [I - omega*(I-U)]*phi(m) + omega*q }    
    
    Definiamo la matrice di iterazione di Gauss-Seidel come:    
            H_sor = (I - omega*L)^-1 * [I - omega*(I-U)]
    mentre il termine noto diventa:
            q_sor = (I - omega*L)^-1 * omega*q

    per omega=1, SOR coincide con Gauss-Seidel. Per omega>1 si parla di "over-relaxation", per omega<1 di "under-relaxation".
    La convergenza del metodo di SOR dipende dal raggio spettrale della matrice di iterazione H_sor.
    Se rho(H_sor) < 1, allora il metodo converge.
'''

import numpy as np
import matplotlib.pyplot as plt
import os

def sor(H, q, omega, tol=1e-10, max_iter=1000):
    n = H.shape[0]
    I = np.eye(n)

    L = np.tril(H)            # triangolare inferiore
    U = np.triu(H)             # triangolare superiore

    M = I - omega * L
    R = (1.0 - omega) * I + omega * U

    H_sor = np.linalg.inv(M) @ R
    q_sor = np.linalg.inv(M) @ (omega * q)

    rho = np.max(np.abs(np.linalg.eigvals(H_sor)))

    phi = np.zeros(n)
    residui = []
    scala = max(1.0, float(np.max(np.abs(q))))

    for k in range(1, max_iter + 1):
        phi_new = H_sor @ phi + q_sor
        # calcolo del residuo: r(phi_new) = (I - H) @ phi_new - q
        res = np.max(np.abs( (I-H) @ phi_new - q))
        residui.append(res)
        phi = phi_new

        if res <= tol * scala:
            break
    else:
        print(f"max_iter raggiunto: residuo = {res:.3e}")

    return phi, k, rho, residui

def gauss_seidel(H, q, tol=1e-10, max_iter=1000):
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
        # calcolo del residuo: r(phi_new) = (I - H) @ phi_new - q
        residui.append(np.max(np.abs( (np.eye(n) - H) @ phi_new - q) ) )
        if np.max(np.abs(phi_new - phi)) < tol:
            break
        phi = phi_new.copy()
    return phi_new, k, rho, residui


def jacobi(B, S, tol=1e-10, max_iter=2000): # restituisce (phi, iterazioni fatte).
    n = B.shape[0]

    D = np.diag(np.diag(B))          # matrice diagonale
    Dinv = np.diag(1 / np.diag(B))
    E = D - B                # matrice fuori diagonale cambiata di segno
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
        # err(0) = phi(0) - phi_esatta  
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
phi_s, k_s, rho_s, res_s = sor(A, S, omega=1.1)

print("Soluzione esatta (np.linalg.solve):", phi_esatta)

print(f"Jacobi:       {phi_j}  ({k_j} iterazioni, rho(H_j)  = {rho_j:.4f})")
print(f"Gauss-Seidel: {phi_gs}  ({k_gs} iterazioni, rho(H_gs) = {rho_gs:.4f})")
print(f"Successive over-relaxation: {phi_s}  ({k_s} iterazioni, rho(H_sor) = {rho_s:.4f})")
#print(f"rho(H_j)^2 = {rho_j**2:.4f}  (teoria GS per matrici tridiagonali)")
#print("Errore finale Jacobi:      ", np.max(np.abs(phi_j - phi_esatta)))
#print("Errore finale Gauss-Seidel:", np.max(np.abs(phi_gs - phi_esatta)))

# ---------- Grafico: convergenza dei residui ----------

plt.figure(figsize=(8, 5))
plt.semilogy(range(1, len(res_j) + 1), res_j, "o-", label=f"Jacobi (rho = {rho_j:.3f})")
plt.semilogy(range(1, len(res_gs) + 1), res_gs, "s-", label=f"Gauss-Seidel (rho = {rho_gs:.3f})")
plt.semilogy(range(1, len(res_s) + 1), res_s, "d-", label=f"SOR (rho = {rho_s:.3f})")
plt.axhline(1e-10, color="gray", linestyle="--", label="tol = 1e-10")
plt.xlabel("iterazione k")
plt.ylabel("residuo  ||(I - H)*phi - q||_inf")
plt.title("Convergenza di Jacobi vs Gauss-Seidel vs SOR (scala semilog)")
plt.legend(loc="lower left")
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("convergenza.png", dpi=150)
plt.show()
