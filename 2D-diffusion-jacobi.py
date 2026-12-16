"""
Diffusione stazionaria 2D risolta con il metodo di Jacobi.

Equazione:  -D * laplaciano(phi) + Sigma_a * phi = Q   su griglia Nx x Ny,
condizioni al contorno di Dirichlet phi = 0 (vuoto) sui bordi.

Discretizzazione a 5 punti (h = passo della griglia):

    -D*(phi_W + phi_E + phi_S + phi_N - 4*phi_ij)/h^2 + Sigma_a*phi_ij = Q_ij

che isolata rispetto a phi_ij da' lo schema di Jacobi (eq. 25 delle dispense):

    phi_ij^(m+1) = W*phi_W + E*phi_E + S*phi_S + N*phi_N + q_ij

con coefficienti costanti (D, Sigma_a uniformi):

    W = E = S = N = D / (4D + Sigma_a h^2)
    q_ij = Q_ij h^2 / (4D + Sigma_a h^2)

Tutti i vicini sono valutati al passo m (Jacobi puro).
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- Parametri fisici e di griglia ----------
Nx, Ny = 40, 40          # numero di nodi in x e y
Lx, Ly = 10.0, 10.0                 # lato del dominio [cm]
hx, hy = Lx / (Nx + 1), Ly / (Ny + 1)         # passo della griglia, hx=hy=h
h = hx
D = 1.0                  # coefficiente di diffusione [cm]
Sigma_a = 0.1            # sezione d'assorbimento [1/cm]
Qij = 1.0                 # sorgente uniforme [n/cm^3/s]

tol = 1e-8
max_iter = 10000

# ---------- Campi ----------
Q = np.full((Nx, Ny), Qij)          # sorgente
phi = np.zeros((Nx, Ny))           # guess iniziale phi = 0
phi_new = np.zeros((Nx, Ny))

# ---------- Coefficienti W, E, S, N e q ----------
den = Sigma_a*h**2 + 4*D 
W = E = S = N = D / den 
q = Q*h**2 / den

# ---------- Iterazione di Jacobi ----------
residui = []
for k in range(1, max_iter + 1):
    # tutti i vicini al passo m: shift del campo phi
    # per capire l'INDICIZZAZIONE pensare che in i,j 
    # il vicino OVEST è (i-1,j), EST è (i+1,j), SUD è (i,j-1), NORD è (i,j+1)
    # pad(phi, ( (1, 0), (0, 0) ) )[:-1, :] aggiunge una riga di zeri in alto e poi prende tutte le righe tranne l'ultima 
    # pad(phi, ( (0, 1), (0, 0) ) )[1:, :] aggiunge una riga di zeri in basso e poi prende tutte le righe tranne la prima 
    # pad(phi, ( (0, 0), (1, 0) ) )[:, :-1] aggiunge una colonna di zeri a sinistra e poi prende tutte le colonne tranne l'ultima 
    # pad(phi, ( (0, 0), (0, 1) ) )[:, 1:] aggiunge una colonna di zeri a destra e poi prende tutte le colonne tranne la prima 
    phi_new = (
        W * np.pad(phi, ((1, 0), (0, 0)))[:-1, :]   # vicino OVEST (i-1,j)
        + E * np.pad(phi, ((0, 1), (0, 0)))[1:, :]  # vicino EST   (i+1,j)
        + S * np.pad(phi, ((0, 0), (1, 0)))[:, :-1] # vicino SUD   (i,j-1)
        + N * np.pad(phi, ((0, 0), (0, 1)))[:, 1:]  # vicino NORD  (i,j+1)
        + q
    )
    # bordi a phi = 0 (Dirichlet, vuoto)
    phi_new[0, :] = phi_new[-1, :] = 0.0
    phi_new[:, 0] = phi_new[:, -1] = 0.0

    # residuo: (I - H) phi - q in forma nodale, cioe' quanto viola l'eq. discretizzata
    r = (-D * (np.roll(phi_new, 1, 0) + np.roll(phi_new, -1, 0)
               + np.roll(phi_new, 1, 1) + np.roll(phi_new, -1, 1)
               - 4 * phi_new) / h**2 + Sigma_a * phi_new - Q)
    residui.append(np.max(np.abs(r)))

    if np.max(np.abs(phi_new - phi)) < tol:
        phi = phi_new
        break
    phi = phi_new

print(f"Convergenza in {k} iterazioni, residuo finale = {residui[-1]:.3e}")
print(f"phi max = {phi.max():.4f} (al centro), phi ai bordi = 0")

# ---------- Grafici ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

im = ax1.imshow(phi.T, origin="lower", extent=[0, Lx, 0, Ly], cmap="hot")
ax1.set_title("Flusso neutronico $\\phi(x,y)$")
ax1.set_xlabel("x [cm]"); ax1.set_ylabel("y [cm]")
fig.colorbar(im, ax=ax1)

ax2.semilogy(range(1, len(residui) + 1), residui, "-")
ax2.axhline(tol, color="gray", linestyle="--", label="tol")
ax2.set_xlabel("iterazione k"); ax2.set_ylabel("residuo max")
ax2.set_title("Convergenza di Jacobi")
ax2.grid(True, which="both"); ax2.legend()

plt.tight_layout()
plt.savefig("diffusione_jacobi.png", dpi=150)
plt.show()