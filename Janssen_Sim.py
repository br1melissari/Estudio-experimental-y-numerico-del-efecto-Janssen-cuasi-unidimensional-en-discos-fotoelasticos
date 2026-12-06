# =========================================================================
# Ilustración del Efecto Janssen en una Columna 1D (traducción a Python)
# Requiere: numpy, matplotlib
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable

# Tipografía estilo LaTeX (sin requerir instalación externa de TeX)
plt.rcParams.update({
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
})


def obtener_color(val, cmap_arr):
    norm_val = np.clip(val, 0.0, 1.0)
    idx = int(np.clip(round(norm_val * (len(cmap_arr) - 1)), 0, len(cmap_arr) - 1))
    return cmap_arr[idx]


def trazar_linea(ax, x, y, f, cmap_arr):
    norm_val = np.clip(f, 0.0, 1.0)
    color = obtener_color(norm_val, cmap_arr)
    lw = 1.0 + 4.2 * norm_val
    ax.plot(x, y, color=color, linewidth=lw, solid_capstyle="butt", zorder=2)


def dibujar_columna(ax, N, D, R, PLACA, f_v, f_l, titulo, cmap_arr, caso, alpha_inf, show_ylabel):
    techo = N * D

    # Discos granulares
    for i in range(N):
        yc = techo - R - i * D
        disco = Circle(
            (0, yc),
            radius=R,
            facecolor=(0.94, 0.94, 0.94),
            edgecolor=(0.4, 0.4, 0.4),
            linewidth=0.6,
            zorder=1,
        )
        ax.add_patch(disco)

    # Líneas de transmisión de fuerza vertical y lateral
    for i in range(N):
        yc = techo - R - i * D
        trazar_linea(ax, [0, 0], [yc, yc + R], f_v[i], cmap_arr)
        trazar_linea(ax, [0, 0], [yc, yc - R], f_v[i + 1], cmap_arr)
        if f_l[i] > 1e-4:
            trazar_linea(ax, [0, -R], [yc, yc], f_l[i], cmap_arr)
            trazar_linea(ax, [0, R], [yc, yc], f_l[i], cmap_arr)

    # Paredes laterales del canal
    ax.plot([-R, -R], [0, techo + PLACA + 0.2], color="k", linewidth=1.2, zorder=3)
    ax.plot([R, R], [0, techo + PLACA + 0.2], color="k", linewidth=1.2, zorder=3)

    # Base rígida
    ax.plot([-R - 0.25, R + 0.25], [0, 0], color="k", linewidth=2.2, zorder=4)
    base_rect = Rectangle(
        (-R - 0.25, -0.15),
        2 * R + 0.5,
        0.15,
        facecolor=(0.8, 0.8, 0.8),
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(base_rect)

    # Pistón superior
    piston = Rectangle(
        (-R + 0.02, techo),
        D - 0.04,
        PLACA,
        facecolor=(0.3, 0.3, 0.3),
        edgecolor="k",
        linewidth=0.6,
        zorder=3,
    )
    ax.add_patch(piston)

    # Flecha y etiqueta de carga aplicada F
    ax.annotate(
        "",
        xy=(0, techo + PLACA + 0.05),
        xytext=(0, techo + PLACA + 0.8),
        arrowprops=dict(arrowstyle="->", color="k", lw=1.2, mutation_scale=12),
        zorder=4,
    )
    ax.text(0.2, techo + PLACA + 0.4, r"$F$", fontsize=10, va="center", ha="left")

    # Indicador inferior de fuerza transmitida a la base (f_base / f_0)
    y_b = -1.6
    h_max = 0.9
    f_base = f_v[-1]
    bar_base = Rectangle(
        (-R * 0.85, y_b),
        D * 0.85,
        f_base * h_max,
        facecolor=obtener_color(f_base, cmap_arr),
        edgecolor=(0.03, 0.19, 0.42),
        linewidth=0.5,
        zorder=2,
    )
    ax.add_patch(bar_base)

    ax.plot([-0.75, 0.75], [y_b, y_b], color="k", linewidth=0.8, zorder=3)
    ax.plot([-0.75, -0.75], [y_b, y_b + h_max], color="k", linewidth=0.8, zorder=3)
    ax.plot(
        [-0.75, 0.75],
        [y_b + h_max, y_b + h_max],
        color=(0.5, 0.5, 0.5),
        linestyle="--",
        linewidth=0.8,
        zorder=3,
    )

    ax.text(-0.90, y_b + h_max, r"$1$", fontsize=8, ha="right", va="center")
    ax.text(-0.90, y_b + 0.5 * h_max, r"$0.5$", fontsize=8, ha="right", va="center")

    if caso == "janssen":
        y_asintota = y_b + alpha_inf * h_max
        ax.plot(
            [-0.75, 0.75],
            [y_asintota, y_asintota],
            color=(0.17, 0.64, 0.37),
            linestyle=":",
            linewidth=1.8,
            zorder=4,
        )

    if show_ylabel:
        ax.text(
            -1.6,
            y_b + h_max / 2,
            r"$f_{\mathrm{base}}/f_0$",
            fontsize=10,
            rotation=90,
            ha="center",
            va="center",
        )

    ax.set_title(titulo, fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.7, 1.2)
    ax.set_ylim(y_b - 0.25, techo + PLACA + 1.1)
    ax.axis("off")


# =========================================================================
# Parámetros físicos
# =========================================================================
N = 5
D = 1.0
R = D / 2.0
F0 = 1.0
PLACA = 0.40
ALPHA_INF = 0.512
GAMMA = 1.418

f_v_ideal = F0 * np.ones(N + 1)
f_l_ideal = np.zeros(N)

f_v_janssen = F0 * (ALPHA_INF + (1.0 - ALPHA_INF) * np.exp(-GAMMA * np.arange(N + 1)))
f_l_janssen = (f_v_janssen[:-1] - f_v_janssen[1:]) / 2.0

cmap_arr = np.column_stack([
    np.linspace(0.62, 0.03, 256),
    np.linspace(0.79, 0.04, 256),
    np.linspace(0.88, 0.24, 256),
])
cmap = ListedColormap(cmap_arr)

fig = plt.figure(figsize=(10.2, 4.6), facecolor="white")

# PANEL (a)
ax1 = fig.add_axes([0.06, 0.12, 0.15, 0.78])
dibujar_columna(
    ax1, N, D, R, PLACA, f_v_ideal, f_l_ideal,
    r"(a) Sólido 1D ideal", cmap_arr, "ideal", ALPHA_INF, True
)

# PANEL (b)
ax2 = fig.add_axes([0.24, 0.12, 0.15, 0.78])
dibujar_columna(
    ax2, N, D, R, PLACA, f_v_janssen, f_l_janssen,
    r"(b) Efecto Janssen", cmap_arr, "janssen", ALPHA_INF, False
)

# BARRA DE COLOR
cax = fig.add_axes([0.42, 0.22, 0.018, 0.55])
sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
sm.set_array([])
cb = fig.colorbar(sm, cax=cax, orientation="vertical")
cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
cb.set_ticklabels([r"$0$", r"$0.25$", r"$0.5$", r"$0.75$", r"$1$"])
cb.ax.tick_params(labelsize=9)
cb.set_label(r"$f/f_0$", fontsize=9)

# PANEL (c): HISTOGRAMA
ax3 = fig.add_axes([0.56, 0.14, 0.38, 0.74])
ax3.set_axisbelow(True)

x_bars = np.arange(1, N + 1)
y_bars = f_v_janssen[:-1] * 100.0

bar_handles = []
for i in range(N):
    val_norm = f_v_janssen[i] / F0
    b = ax3.bar(
        x_bars[i],
        y_bars[i],
        width=0.5,
        color=obtener_color(val_norm, cmap_arr),
        edgecolor="k",
        linewidth=0.6,
        zorder=2,
    )
    bar_handles.append(b[0])

# Ajuste teórico y líneas de referencia
z_fit = np.linspace(0, 4, 100)
alpha_fit = (ALPHA_INF + (1.0 - ALPHA_INF) * np.exp(-GAMMA * z_fit)) * 100.0
(line_fit,) = ax3.plot(
    z_fit + 1.0,
    alpha_fit,
    "--",
    color=(0.17, 0.64, 0.37),
    linewidth=2.5,
    zorder=3,
)

(line_100,) = ax3.plot(
    [0.4, 5.6],
    [100, 100],
    color="k",
    linestyle=":",
    linewidth=1.8,
    zorder=3,
)
ax3.plot(
    [0.4, 5.6],
    [ALPHA_INF * 100.0, ALPHA_INF * 100.0],
    color=(0.17, 0.64, 0.37),
    linestyle=":",
    linewidth=1.8,
    zorder=3,
)

ax3.set_title(r"(c) Atenuación de fuerza (Fig. 6)", fontsize=10)
ax3.set_xlabel(r"Disco (1: Superior $\rightarrow$ 5: Inferior)", fontsize=10)
ax3.set_ylabel(r"Transmisión de Carga $\alpha_j$ [%]", fontsize=10)
ax3.set_ylim(0, 110)
ax3.set_xlim(0.4, 5.6)
ax3.set_xticks(np.arange(1, N + 1))
ax3.tick_params(labelsize=9)
ax3.yaxis.grid(True, linestyle="--", alpha=0.4)
ax3.xaxis.grid(False)

ax3.legend(
    handles=[bar_handles[0], line_fit, line_100],
    labels=[r"Fuerza aplicada", r"Ajuste de Janssen", r"$100\%$ Sin fricción"],
    fontsize=9,
    loc="upper right",
)

# Descomentar para guardar en alta resolución:
# plt.savefig("Simulacion_Janssen.png", dpi=300, bbox_inches="tight")
plt.show()