"""
Transmisión de una carga uniforme (placa rígida) en (a) una red cristalina
ideal y (b) un empaquetamiento granular desordenado (modelo q escalar).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import PowerNorm, LinearSegmentedColormap
from scipy.spatial import cKDTree

plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
})

# ----------------------------- parámetros -----------------------------
W = 12.0            # ancho de la caja (en diámetros de grano)
N = 12              # granos por fila
SEED = 7            # cambia la realización del desorden
TOL = 0.03          # separación máxima para considerar contacto
F_MIN = 0.10        # (en unidades de f0) contactos más débiles no se dibujan
TOL_PLACA = 0.10    # holgura para considerar que un grano toca la placa
ANCHO = 3.4         # ancho de la figura en pulgadas (una columna)
PLACA = 0.55        # espesor de la placa
CMAP = LinearSegmentedColormap.from_list(
    'fuerza', ['#9ecae1', '#3182bd', '#08306b', '#1a0a3c'])


# ----------------------------- geometría ------------------------------
def red_cuadrada(n_x=N, n_y=12):
    pos = [[0.5 + i, 0.5 + j] for j in range(n_y) for i in range(n_x)]
    return np.array(pos, float), np.full(n_x * n_y, 0.5), float(n_y)


def empaquetamiento_granular(rng, n_x=N, n_y=15):
    """Granos polidispersos depositados bajo gravedad y luego comprimidos
    por una placa plana. Devuelve posiciones, radios y altura de la placa."""
    pos = np.array([[0.5 + i + (0.5 if j % 2 else 0), 0.5 + 1.0 * j]
                    for j in range(n_y) for i in range(n_x)], float)
    pos += rng.uniform(-0.2, 0.2, pos.shape)
    rad = rng.uniform(0.36, 0.50, len(pos))

    def resolver(pos, n_iter, techo=None):
        for _ in range(n_iter):
            pares = np.array(list(cKDTree(pos).query_pairs(2 * rad.max())))
            i, j = pares[:, 0], pares[:, 1]
            d = pos[j] - pos[i]
            dist = np.linalg.norm(d, axis=1) + 1e-12
            sol = rad[i] + rad[j] - dist
            m = sol > 0
            emp = (0.5 * sol[m] / dist[m])[:, None] * d[m]
            np.add.at(pos, i[m], -emp)
            np.add.at(pos, j[m], emp)
            pos[:, 0] = np.clip(pos[:, 0], rad, W - rad)
            pos[:, 1] = np.maximum(pos[:, 1], rad)
            if techo is not None:
                pos[:, 1] = np.minimum(pos[:, 1], techo - rad)
        return pos

    for _ in range(1500):                         # deposición por gravedad
        pos[:, 1] -= 0.004
        pos = resolver(pos, 3)
    pos = resolver(pos, 1500)                     # relajación sin gravedad
    techo = (pos[:, 1] + rad).max()
    for _ in range(1500):                          # la placa baja y nivela la superficie
        techo -= 0.0002
        pos = resolver(pos, 10, techo)
    pos = resolver(pos, 3000, techo)              # relajación final
    return pos, rad, techo


def contactos(pos, rad):
    pares = np.array(list(cKDTree(pos).query_pairs(2 * rad.max() + TOL)))
    gap = np.linalg.norm(pos[pares[:, 0]] - pos[pares[:, 1]], axis=1) \
        - rad[pares[:, 0]] - rad[pares[:, 1]]
    return pares[gap < TOL]


# ------------------------ propagación de fuerza -----------------------
def propagar(pos, rad, pares, techo, rng=None):
    """Modelo q: la placa reparte F por igual entre los granos que toca y cada
    grano reparte su carga entre sus contactos inferiores.
    Fuerzas en unidades de f0 = F/N. rng=None -> reparto determinista."""
    vecinos = [[] for _ in pos]
    for i, j in pares:
        vecinos[i].append(j)
        vecinos[j].append(i)

    bajo_placa = techo - (pos[:, 1] + rad) < TOL_PLACA
    F = np.zeros(len(pos))
    F[bajo_placa] = N / bajo_placa.sum()
    en_base = pos[:, 1] - rad < TOL
    f_contacto = {}
    for i in np.argsort(-pos[:, 1]):
        if F[i] <= 0 or en_base[i]:
            continue
        inf = [j for j in vecinos[i] if pos[i, 1] - pos[j, 1] > 0.05]
        if not inf:
            continue                       # carga soportada por la pared lateral
        d = pos[inf] - pos[i]
        q = -d[:, 1] / np.linalg.norm(d, axis=1)   # componente vertical del contacto
        if rng is not None:
            q = q * rng.uniform(0.05, 1.0, len(inf)) ** 3
        q /= q.sum()
        for j, qj in zip(inf, q):
            F[j] += F[i] * qj
            f_contacto[(i, j)] = F[i] * qj
    return F, f_contacto, en_base, bajo_placa


# ------------------------------- dibujo -------------------------------
def dibujar(ax, pos, rad, techo, F, f_contacto, en_base, bajo_placa,
            etiqueta, norm, f_base_max, ylabel=True):
    # granos
    ax.add_collection(PatchCollection(
        [Circle(p, r) for p, r in zip(pos, rad)],
        facecolor='#e6e6e6', edgecolor='#8c8c8c', lw=0.3, zorder=1))

    # cadenas de fuerza (grosor y color ~ fuerza de contacto)
    items = sorted(((f, k) for k, f in f_contacto.items() if f > F_MIN))
    segs = [[pos[i], pos[j]] for _, (i, j) in items]
    fs = [f for f, _ in items]
    # tramos placa-grano y grano-base, para que las cadenas lleguen a los bordes
    for i in np.where(bajo_placa)[0]:
        segs.append([[pos[i, 0], techo], pos[i]]); fs.append(F[i])
    for i in np.where(en_base & (F > F_MIN))[0]:
        segs.append([pos[i], [pos[i, 0], 0]]); fs.append(F[i])
    fs = np.array(fs)
    orden = np.argsort(fs)
    lc = LineCollection([segs[k] for k in orden], array=fs[orden], cmap=CMAP, norm=norm,
                        linewidths=0.35 + 2.3 * np.sqrt(fs[orden] / norm.vmax),
                        capstyle='round', zorder=3)
    ax.add_collection(lc)

    # paredes y placa
    ax.plot([0, 0, W, W], [techo + PLACA + 0.4, 0, 0, techo + PLACA + 0.4],
            color='k', lw=0.7, zorder=4)
    ax.add_patch(Rectangle((0.04, techo), W - 0.08, PLACA, facecolor='#4d4d4d',
                           edgecolor='k', lw=0.5, zorder=5))
    ax.add_patch(FancyArrowPatch((W / 2, techo + PLACA + 1.9), (W / 2, techo + PLACA),
                                 arrowstyle='-|>', mutation_scale=8, lw=0.9,
                                 color='k', zorder=6))
    ax.text(W / 2 + 0.45, techo + PLACA + 1.15, r'$F$', fontsize=15, va='center')

    # perfil de fuerza normal sobre la base
    y_b, h_max = -3.6, 2.8
    b = np.where(en_base)[0]
    ax.bar(pos[b, 0], F[b] / f_base_max * h_max, width=2 * rad[b] * 0.9, bottom=y_b,
           color='#3182bd', edgecolor='#08306b', lw=0.3, zorder=2)
    ax.plot([0, W], [y_b, y_b], color='k', lw=0.5)
    ax.plot([0, 0], [y_b, y_b + h_max], color='k', lw=0.5)
    for val in (0, 1, f_base_max):
        y = y_b + val / f_base_max * h_max
        ax.plot([-0.25, 0], [y, y], color='k', lw=0.5)
        if val > 0:
            ax.text(-0.45, y, f'{val:g}', ha='right', va='center', fontsize=10)
    ax.plot([0, W], [y_b + h_max / f_base_max] * 2, color='0.5', lw=0.5, ls='--', zorder=1)
    if ylabel:
        ax.text(-2.0, y_b + h_max / 2, r'$f_{\mathrm{base}}/f_0$', rotation=90,
                ha='center', va='center', fontsize=15)

    ax.text(0, 15.4, etiqueta, fontsize=15, ha='left', va='center')
    ax.set_xlim(-2.7 if ylabel else -1.5, W + 0.3)
    ax.set_ylim(y_b - 0.3, 16.2)
    ax.set_aspect('equal')
    ax.axis('off')
    return lc


# ------------------------------- figura -------------------------------
rng = np.random.default_rng(SEED)

pos_c, rad_c, techo_c = red_cuadrada()
res_c = propagar(pos_c, rad_c, contactos(pos_c, rad_c), techo_c)

pos_g, rad_g, techo_g = empaquetamiento_granular(rng)
res_g = propagar(pos_g, rad_g, contactos(pos_g, rad_g), techo_g, rng)

# escalas comunes a ambos paneles
f_max = np.ceil(max(max(res_c[1].values()), max(res_g[1].values()), res_g[0].max()))
norm = PowerNorm(0.5, vmin=0, vmax=f_max)
f_base_max = np.ceil(max(res_c[0][res_c[2]].max(), res_g[0][res_g[2]].max()))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ANCHO, 0.60 * ANCHO))
dibujar(ax1, pos_c, rad_c, techo_c, *res_c, '(a)  Sólido cristalino', norm, f_base_max)
lc = dibujar(ax2, pos_g, rad_g, techo_g, *res_g, '(b)  Medio granular', norm, f_base_max,
             ylabel=False)
ax2.set_xlim(ax1.get_xlim())
fig.subplots_adjust(left=0.0, right=0.89, top=1.0, bottom=0.0, wspace=0.0)

# barra de color vertical, alineada con la caja del panel (b)
fig.canvas.draw()
a_fig = fig.transFigure.inverted()
y0 = a_fig.transform(ax2.transData.transform((0, 0)))[1]
y1 = a_fig.transform(ax2.transData.transform((0, techo_g + PLACA + 0.4)))[1]
cax = fig.add_axes([0.905, y0, 0.014, y1 - y0])
cb = fig.colorbar(lc, cax=cax, orientation='vertical',
                  ticks=[t for t in (0, 1, 4, 8) if t <= f_max])
cb.set_label(r'$f/f_0$', fontsize=15, labelpad=3)
cb.ax.tick_params(labelsize=10, width=0.5, length=2)
cb.outline.set_linewidth(0.5)

fig.savefig('cadenas_de_fuerza_placa2.png', dpi=600, bbox_inches='tight')
#fig.savefig('cadenas_de_fuerza_placa.pdf', bbox_inches='tight')
plt.show()
