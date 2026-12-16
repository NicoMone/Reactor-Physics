"""
Diffusione stazionaria 3D con metodo di Jacobi.

Equazione:  -D * laplaciano(phi) + Sigma_a * phi = Q  su griglia Nx x Ny x Nz,
Dirichlet phi = 0 (vuoto) sulle 6 facce.

Discretizzazione a 7 punti (h uniforme):

    -D*(phi_W+phi_E+phi_S+phi_N+phi_B+phi_T - 6*phi_ijk)/h^2 + Sigma_a*phi_ijk = Q_ijk

isolando phi_ijk (schema di Jacobi, eq. 25 dispense generalizzata):

    phi_ijk^(m+1) = W*phi_W + E*phi_E + S*phi_S + N*phi_N + B*phi_B + T*phi_T + q_ijk

    W=E=S=N=B=T = D / (6D + Sigma_a h^2)
    q_ijk = Q_ijk h^2 / (6D + Sigma_a h^2)

Tutti i vicini al passo m (Jacobi puro).

NOTA MEMORIA: si usano solo DUE array (phi e phi_new) e si scambiano i
riferimenti a ogni iterazione (phi, phi_new = phi_new, phi): mai copie.
Con N=30 -> 27000 nodi * 8 byte * 2 array = ~0.4 MB. Anche N=60
(216000 nodi) resta sotto i 4 MB.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- Parametri ----------
N = 30                   # nodi per lato (griglia N x N x N)
L = 10.0                 # lato del dominio [cm]
h = L / (N + 1)
D = 1.0                  # [cm]
Sigma_a = 0.1            # [1/cm]
Q0 = 1.0                 # sorgente uniforme

tol = 1e-8
max_iter = 20000

# ---------- Campi (solo 2 array, dtype float64 di default; float32 dimezza) ----------
Q = np.full((N, N, N), Q0)
phi = np.zeros((N, N, N))
phi_new = np.zeros((N, N, N))

# ---------- Coefficienti ----------
den = 6 * D + Sigma_a * h**2
W = D / den              # stesso valore per tutti e 6 i vicini
q = Q * h**2 / den

# ---------- Jacobi ----------
residui = []
for k in range(1, max_iter + 1):
    phi_new = (
          W * np.pad(phi, ((1, 0), (0, 0), (0, 0)))[:-1, :, :]   # OVEST (i-1)
        + W * np.pad(phi, ((0, 1), (0, 0), (0, 0)))[1:, :, :]    # EST   (i+1)
        + W * np.pad(phi, ((0, 0), (1, 0), (0, 0)))[:, :-1, :]   # SUD   (j-1)
        + W * np.pad(phi, ((0, 0), (0, 1), (0, 0)))[:, 1:, :]    # NORD  (j+1)
        + W * np.pad(phi, ((0, 0), (0, 0), (1, 0)))[:, :, :-1]   # BACK  (k-1)
        + W * np.pad(phi, ((0, 0), (0, 0), (0, 1)))[:, :, 1:]    # TOP   (k+1)
        + q
    )
    # facce a phi = 0
    phi_new[0, :, :] = phi_new[-1, :, :] = 0.0
    phi_new[:, 0, :] = phi_new[:, -1, :] = 0.0
    phi_new[:, :, 0] = phi_new[:, :, -1] = 0.0

    # residuo max sui nodi interni (evita i bordi dove roll ricicla)
    r = (-D * (np.roll(phi_new, 1, 0) + np.roll(phi_new, -1, 0)
               + np.roll(phi_new, 1, 1) + np.roll(phi_new, -1, 1)
               + np.roll(phi_new, 1, 2) + np.roll(phi_new, -1, 2)
               - 6 * phi_new) / h**2 + Sigma_a * phi_new - Q)
    r[0, :, :] = r[-1, :, :] = 0.0
    r[:, 0, :] = r[:, -1, :] = 0.0
    r[:, :, 0] = r[:, :, -1] = 0.0
    residui.append(np.max(np.abs(r)))

    if np.max(np.abs(phi_new - phi)) < tol:
        phi, phi_new = phi_new, phi     # swap dei riferimenti, nessuna copia
        break
    phi, phi_new = phi_new, phi         # swap: la vecchia phi diventa il buffer

print(f"Convergenza in {k} iterazioni, residuo finale = {residui[-1]:.3e}")
print(f"phi max = {phi.max():.4f} (al centro del dominio)")

# ---------- Grafici: sezione centrale + convergenza ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

im = ax1.imshow(phi[N // 2, :, :].T, origin="lower",
                extent=[0, L, 0, L], cmap="hot")
ax1.set_title(f"Sezione x = centro: $\\phi(y,z)$, N={N}")
ax1.set_xlabel("y [cm]"); ax1.set_ylabel("z [cm]")
fig.colorbar(im, ax=ax1)

ax2.semilogy(range(1, len(residui) + 1), residui, "-")
ax2.axhline(tol, color="gray", linestyle="--", label="tol")
ax2.set_xlabel("iterazione k"); ax2.set_ylabel("residuo max")
ax2.set_title("Convergenza di Jacobi 3D")
ax2.grid(True, which="both"); ax2.legend()

plt.tight_layout()
plt.savefig("diffusione_jacobi_3d.png", dpi=150)
plt.show()