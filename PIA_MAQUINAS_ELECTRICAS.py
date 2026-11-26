# PIA_MAQUINAS_ELECTRICAS.py
# Aplicación web Streamlit: ondas y estator lado a lado, tema negro/verde oscuro.
# Instalar: py -m pip install streamlit numpy matplotlib pillow
# Ejecutar: py -m streamlit run PIA_MAQUINAS_ELECTRICAS.py

import csv
import io
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

st.set_page_config(page_title="Campo magnético giratorio", layout="wide")

# Paleta visual
BG = "#050805"
PANEL = "#0d1710"
GRID = "#294233"
TEXT = "#e5f3e8"
MUTED = "#a8c5ad"
GREEN = "#1e5631"
PHASE_COLORS = ["#39a9ff", "#ff5b65", "#55d67e"]  # A, B, C
ORANGE = "#f5a623"
BLACK_ARROW = "#e7f0e8"

# Tema oscuro con acentos verde bosque
st.markdown(f"""
<style>
.stApp {{ background: {BG}; color: {TEXT}; }}
[data-testid="stHeader"] {{ background: {BG}; }}
[data-testid="stSidebar"] {{ background: {PANEL}; }}
[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {GREEN};
    padding: 12px; border-radius: 10px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {GREEN}; border-radius: 8px; }}
div.stButton > button, div.stDownloadButton > button {{
    background: {GREEN}; color: {TEXT}; border: 1px solid #3b8050;
    border-radius: 8px; }}
div.stButton > button:hover, div.stDownloadButton > button:hover {{
    background: #28733f; color: white; border-color: #68b77b; }}
hr {{ border-color: {GRID}; }}
</style>
""", unsafe_allow_html=True)

ANGLES = np.arange(0, 361, 30)
PHASES = ["A", "B", "C"]
# Ranuras: A, B′, C, A′, B, C′; disposición para ABC horario
SLOT_DEG = {"A": 90.0, "B": 330.0, "C": 210.0}
# Eje magnético de cada fase: posición de ranura + 90°
AXES = np.deg2rad([SLOT_DEG[p] + 90.0 for p in PHASES])
SLOTS = []
for phase_index, phase in enumerate(PHASES):
    SLOTS.append((phase, SLOT_DEG[phase] % 360, phase_index))
    SLOTS.append((phase + "′", (SLOT_DEG[phase] + 180) % 360, phase_index))
MODES = [
    "ABC normal",
    "Invertir terminales del estator B ↔ C",
    "Invertir líneas de alimentación L2 ↔ L3",
]


def currents(theta_deg, reverse=False):
    """Corrientes normalizadas; reverse permuta B y C y representa secuencia ACB."""
    theta = np.deg2rad(theta_deg)
    values = np.array([
        np.sin(theta),
        np.sin(theta - 2*np.pi/3),
        np.sin(theta - 4*np.pi/3),
    ])
    if reverse:
        values = values[[0, 2, 1]]
    return values


def calculate_field(theta_deg, reverse=False):
    phase_current = currents(theta_deg, reverse)
    bx = float(np.sum(phase_current * np.cos(AXES)))
    by = float(np.sum(phase_current * np.sin(AXES)))
    vector = np.array([bx, by])
    beta = float(np.degrees(np.arctan2(by, bx)) % 360)
    magnitude = float(np.linalg.norm(vector))
    return vector, phase_current, beta, magnitude


def step_angle(reverse=False):
    a0 = calculate_field(0, reverse)[2]
    a30 = calculate_field(30, reverse)[2]
    return (a30 - a0 + 180) % 360 - 180


def rotation_sense(reverse=False):
    return "antihorario" if step_angle(reverse) > 0 else "horario"


def check_model():
    for reverse in (False, True):
        magnitudes = [calculate_field(t, reverse)[3] for t in ANGLES]
        assert np.allclose(magnitudes, 1.5), "|B_neto| debe ser 1.5 p.u."
        assert np.isclose(abs(step_angle(reverse)), 30), "El campo debe girar 30° por paso."

check_model()


def style_axes(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, alpha=0.55)


def draw_waves(ax, theta, reverse=False):
    t = np.linspace(0, 360, 721)
    vals = currents(t, reverse)
    for idx, phase in enumerate(PHASES):
        ax.plot(t, vals[idx], color=PHASE_COLORS[idx], lw=2.1, label=f"Fase {phase}")
    for mark in ANGLES:
        ax.axvline(mark, color=GRID, lw=0.55, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    instant = currents(theta, reverse)
    ax.scatter([theta]*3, instant, c=PHASE_COLORS, s=46,
               edgecolors=TEXT, linewidths=0.65, zorder=4)
    ax.axvline(theta, color=TEXT, ls="--", lw=1.1)
    ax.set_xlim(0, 360)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xticks(ANGLES)
    ax.set_xlabel("Ángulo eléctrico θ (°)")
    ax.set_ylabel("Corriente (p.u.)")
    ax.set_title(f"Ondas trifásicas · secuencia {'ACB' if reverse else 'ABC'}",
                 loc="left", fontsize=12, fontweight="bold", pad=10)
    style_axes(ax)
    leg = ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper right")
    for item in leg.get_texts():
        item.set_color(TEXT)


def draw_stator(ax, theta, reverse=False, compact=False):
    vector, phase_current, beta, magnitude = calculate_field(theta, reverse)
    scale = 0.34 if compact else 0.45
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.18, fill=False, ec="#79a889", lw=1.7))

    # Seis ranuras. Lados primados llevan corriente de sentido opuesto.
    for label, degrees, phase_index in SLOTS:
        rad = np.deg2rad(degrees)
        x, y = np.cos(rad), np.sin(rad)
        radius = 0.13 if compact else 0.16
        ax.add_patch(Circle((x, y), radius, fc=PANEL,
                            ec=PHASE_COLORS[phase_index], lw=1.4, zorder=3))
        signed = phase_current[phase_index]
        if label.endswith("′"):
            signed = -signed
        symbol = "" if abs(signed) < 1e-8 else ("⊗" if signed > 0 else "⊙")
        ax.text(x, y, symbol, ha="center", va="center",
                color=PHASE_COLORS[phase_index], fontsize=10 if compact else 14,
                fontweight="bold", zorder=4)
        label_radius = 1.31
        ax.text(label_radius*x, label_radius*y, label,
                ha="center", va="center", fontsize=7.5 if compact else 10,
                fontweight="bold", color=TEXT)

    # Rotor ideal, alineado con el campo neto
    beta_rad = np.deg2rad(beta)
    dx, dy = 0.29*np.cos(beta_rad), 0.29*np.sin(beta_rad)
    ax.add_patch(Circle((0, 0), 0.34, fc="#162318", ec=ORANGE, lw=1.2, zorder=1))
    ax.plot([-dx, dx], [-dy, dy], color=ORANGE,
            lw=4 if compact else 6, solid_capstyle="round", zorder=3)
    ax.plot([dx], [dy], "o", color="#ffcf70", ms=5 if compact else 8, zorder=4)

    # Vectores de cada fase
    for idx in range(3):
        ax.arrow(0, 0,
                 scale*phase_current[idx]*np.cos(AXES[idx]),
                 scale*phase_current[idx]*np.sin(AXES[idx]),
                 width=0.008 if compact else 0.011,
                 head_width=0.07 if compact else 0.09,
                 head_length=0.08 if compact else 0.10,
                 length_includes_head=True,
                 color=PHASE_COLORS[idx], zorder=2)

    # Campo neto con la misma escala vectorial que los campos de fase
    ax.arrow(0, 0, scale*vector[0], scale*vector[1],
             width=0.018 if compact else 0.025,
             head_width=0.10 if compact else 0.14,
             head_length=0.12 if compact else 0.16,
             length_includes_head=True, color=BLACK_ARROW, zorder=5)

    # Flecha curva del sentido de giro
    direction = 1 if step_angle(reverse) > 0 else -1
    arc_radius = 0.76 if compact else 0.82
    arc = np.deg2rad(np.linspace(beta + direction*12, beta + direction*62, 40))
    ax.plot(arc_radius*np.cos(arc), arc_radius*np.sin(arc), color=ORANGE,
            lw=1.7 if compact else 2.4, zorder=6)
    ax.annotate("",
        xy=(arc_radius*np.cos(arc[-1]), arc_radius*np.sin(arc[-1])),
        xytext=(arc_radius*np.cos(arc[-4]), arc_radius*np.sin(arc[-4])),
        arrowprops=dict(arrowstyle="-|>", color=ORANGE,
                       lw=1.7 if compact else 2.4,
                       mutation_scale=10 if compact else 16), zorder=7)

    if compact:
        ax.set_title(f"{theta}° · |B|={magnitude:.2f} · ∠{beta:.0f}°",
                     fontsize=8, color=TEXT, fontweight="bold", pad=3)
        ax.text(0, -1.55,
                f"iA={phase_current[0]:+.2f}  iB={phase_current[1]:+.2f}  iC={phase_current[2]:+.2f}",
                ha="center", fontsize=7, color=MUTED)
    else:
        ax.set_title(f"Estator · θ = {theta}°",
                     loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=10)
        ax.text(-1.60, 1.49,
                f"∠B_neto={beta:.1f}°   |B_neto|={magnitude:.3f} p.u.",
                fontsize=8.7, color=TEXT, fontweight="bold")
        ax.text(-1.60, -1.53, "⊗ entra  ·  ⊙ sale  ·  vacío = cero",
                fontsize=8, color=MUTED)


def create_plot(theta, reverse, which):
    if which == "waves":
        fig, ax = plt.subplots(figsize=(7.0, 3.8), facecolor=BG)
        fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.20)
        draw_waves(ax, theta, reverse)
    else:
        fig, ax = plt.subplots(figsize=(5.4, 4.5), facecolor=BG)
        fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.08)
        draw_stator(ax, theta, reverse)
    return fig


def overview_figure(reverse):
    fig, axes = plt.subplots(4, 4, figsize=(14, 12), facecolor=BG)
    sequence = "ACB" if reverse else "ABC"
    fig.suptitle(f"13 diagramas del estator · secuencia {sequence}",
                 fontsize=17, color=TEXT, fontweight="bold")
    for idx, ax in enumerate(axes.flat):
        if idx < len(ANGLES):
            draw_stator(ax, int(ANGLES[idx]), reverse, compact=True)
        elif idx == len(ANGLES):
            ax.axis("off")
            ax.text(0.04, 0.94,
                    "LEYENDA\n\n⊗ corriente entrando\n⊙ corriente saliendo\n"
                    "vacío corriente cero\n\nAzul: A\nRojo: B\nVerde: C\n"
                    "Blanco: B_neto\nNaranja: rotor/giro",
                    color=TEXT, va="top", fontsize=10, linespacing=1.5)
        else:
            ax.axis("off")
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    return fig


def make_gif(reverse, mode):
    fig = plt.figure(figsize=(8.5, 7), facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.2], hspace=0.48,
                          left=0.09, right=0.97, top=0.90, bottom=0.08)
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_stator = fig.add_subplot(gs[1, 0])

    def update(frame):
        ax_wave.clear()
        ax_stator.clear()
        theta = int(ANGLES[frame])
        draw_waves(ax_wave, theta, reverse)
        draw_stator(ax_stator, theta, reverse)
        fig.suptitle(f"{mode} · {theta}° · {'ACB' if reverse else 'ABC'}",
                     fontsize=13, color=TEXT, fontweight="bold")
        return []

    animation = FuncAnimation(fig, update, frames=len(ANGLES), interval=650,
                              repeat=True, blit=False, cache_frame_data=False)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as temp:
            temp_path = temp.name
        animation.save(temp_path, writer=PillowWriter(fps=1.5))
        with open(temp_path, "rb") as gif_file:
            return gif_file.read()
    finally:
        plt.close(fig)
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def make_csv(reverse):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Ángulo (°)", "i_A (p.u.)", "i_B (p.u.)", "i_C (p.u.)",
                     "Ángulo B_neto (°)", "Magnitud B_neto (p.u.)"])
    for theta in ANGLES:
        _, values, beta, magnitude = calculate_field(theta, reverse)
        writer.writerow([int(theta), *[f"{v:.6f}" for v in values],
                         f"{beta:.1f}", f"{magnitude:.6f}"])
    return output.getvalue().encode("utf-8-sig")


# --------------------------- Interfaz Streamlit ---------------------------
st.title("Simulación del campo magnético giratorio")
st.caption("Proyecto de Máquinas Eléctricas · Hecho por Guillermo Amador")
st.write("Tres corrientes desfasadas 120° producen un campo resultante de magnitud constante.")
st.divider()

st.subheader("1 · Secuencia y sentido de giro")
mode = st.radio("Modo de operación:", MODES, horizontal=True)
reverse = mode != MODES[0]
sequence = "ACB" if reverse else "ABC"

st.subheader("2 · Selecciona el instante")
theta = st.select_slider("Ángulo eléctrico θ", options=[int(x) for x in ANGLES], value=0)
vector, phase_current, beta, magnitude = calculate_field(theta, reverse)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Secuencia", sequence)
m2.metric("Sentido de giro", rotation_sense(reverse))
m3.metric("Ángulo de B_neto", f"{beta:.1f}°")
m4.metric("Magnitud de B_neto", f"{magnitude:.3f} p.u.")

st.subheader("3 · Ondas y estator")
wave_col, stator_col = st.columns([1.15, 1], gap="medium")
with wave_col:
    wave_fig = create_plot(theta, reverse, "waves")
    st.pyplot(wave_fig, use_container_width=True)
    plt.close(wave_fig)
with stator_col:
    stator_fig = create_plot(theta, reverse, "stator")
    st.pyplot(stator_fig, use_container_width=True)
    plt.close(stator_fig)

st.caption("⊗ corriente entra · ⊙ corriente sale · espacio vacío = corriente cero. "
           "Flecha clara: B_neto · rotor y arco naranja: posición y sentido de giro.")

value_col, explanation_col = st.columns([1, 1], gap="medium")
with value_col:
    st.markdown(f"#### Corrientes a {theta}°")
    st.dataframe({"Fase": PHASES,
                  "Corriente (p.u.)": [round(float(x), 3) for x in phase_current]},
                 hide_index=True, use_container_width=True)
with explanation_col:
    st.markdown("#### Lectura del modelo")
    st.write("El campo neto es la suma vectorial de los tres campos de fase. "
             "El rotor ideal naranja sigue la orientación del campo.")

st.subheader("4 · Tabla de los 13 instantes")
rows = []
for angle in ANGLES:
    _, cur, ang, mag = calculate_field(angle, reverse)
    rows.append({"Ángulo (°)": int(angle), "i_A": round(float(cur[0]), 3),
                 "i_B": round(float(cur[1]), 3), "i_C": round(float(cur[2]), 3),
                 "Ángulo B_neto (°)": round(float(ang), 1),
                 "Magnitud (p.u.)": round(float(mag), 3)})
st.dataframe(rows, hide_index=True, use_container_width=True)
st.success(f"Verificación: |B_neto| = 1.500 p.u. en los 13 puntos; "
           f"giro de 30° por paso, sentido {rotation_sense(reverse)}.")

st.subheader("5 · Descargas")
d1, d2, d3 = st.columns(3)
with d1:
    if st.button("Generar GIF", use_container_width=True):
        with st.spinner("Creando animación de 13 cuadros…"):
            st.session_state["gif_data"] = make_gif(reverse, mode)
            st.session_state["gif_name"] = f"campo_{sequence}.gif"
    if "gif_data" in st.session_state:
        st.download_button("Descargar GIF", st.session_state["gif_data"],
                           file_name=st.session_state["gif_name"], mime="image/gif",
                           use_container_width=True)
with d2:
    st.download_button("Descargar CSV", make_csv(reverse),
                       file_name=f"tabla_{sequence}.csv", mime="text/csv",
                       use_container_width=True)
with d3:
    if st.button("Mostrar los 13 diagramas", use_container_width=True):
        st.session_state["show_overview"] = True

if st.session_state.get("show_overview", False):
    overview = overview_figure(reverse)
    st.pyplot(overview, use_container_width=True)
    image_buffer = io.BytesIO()
    overview.savefig(image_buffer, format="png", dpi=160, bbox_inches="tight",
                     facecolor=BG)
    st.download_button("Descargar lámina PNG", image_buffer.getvalue(),
                       file_name=f"13_diagramas_{sequence}.png", mime="image/png")
    plt.close(overview)

with st.expander("Fundamento y velocidad síncrona"):
    st.latex(r"i_A=\sin\theta,\quad i_B=\sin(\theta-120^\circ),\quad i_C=\sin(\theta-240^\circ)")
    st.latex(r"|B_{\mathrm{neto}}|=\frac{3}{2}B_{\max}=1.5\;\mathrm{p.u.}")
    st.latex(r"n_s=\frac{120f}{P}=\frac{120(60)}{4}=1800\;\mathrm{rpm}")
    st.write("ABC es horario con esta disposición; al intercambiar B y C se obtiene ACB y el giro contrario. "
             "La magnitud ideal del campo permanece constante. En un motor de inducción real, "
             "el rotor gira algo más lento por el deslizamiento.")
