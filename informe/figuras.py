"""Figuras del informe en PDF.

Las figuras de Plotly se redibujan con matplotlib a partir de los datos guardados en las salidas de los
notebooks (mismos números que el notebook ejecutado). Las de ACF/PACF, residuos y supuestos se recalculan
desde la serie con el mismo código del notebook. Ejecutar desde la carpeta del parcial:

    python informe/figuras.py
"""
import base64
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.ar_model import AutoReg

matplotlib.use("Agg")
# Latin Modern: la tipografía del documento LaTeX (viene con texlive-fonts-recommended)
for archivo in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lm*10-*.otf"):
    font_manager.fontManager.addfont(str(archivo))
plt.rcParams.update({
    "font.family": "Latin Modern Roman",
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

ANCHO = 6.5                                  # ancho de texto con márgenes de 2.5 cm (pulgadas)
SALIDA = Path("informe/figuras")
SALIDA.mkdir(parents=True, exist_ok=True)
ROJO, AZUL, GRIS, VERDE = "#c0392b", "#2c6fbb", "#7f7f7f", "#2e8b57"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
H, N_BLOQUES, P_DIN = 4, 13, 7               # protocolo y orden elegido en el notebook


def figura_plotly(notebook, titulo):
    """Datos de la figura de Plotly de un notebook cuyo título empieza por 'titulo'."""
    nb = json.load(open(notebook))
    for celda in nb["cells"]:
        for salida in celda.get("outputs", []):
            fig = salida.get("data", {}).get("application/vnd.plotly.v1+json")
            if fig and str(fig["layout"].get("title", {}).get("text", "")).startswith(titulo):
                return fig["data"]
    raise KeyError(titulo)


def valores(v):
    """Arreglo de Plotly: lista o binario en base64 ('bdata')."""
    if isinstance(v, dict):
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"])
    return np.asarray(v)


def fechas(v):
    return pd.to_datetime(valores(v))


def guardar(fig, nombre):
    fig.savefig(SALIDA / f"{nombre}.pdf")
    plt.close(fig)


# Serie de Andalucía y regresión con dummies (igual que en el notebook)
y = pd.read_csv("series/Andalucía.csv", parse_dates=["fecha"], index_col="fecha")["tmax"].asfreq("W-SUN")
y_val = y.iloc[:-H * N_BLOQUES]


def dummies_mes(f):
    meses = pd.Categorical(f.month, categories=range(1, 13))
    return pd.get_dummies(meses, prefix="mes", drop_first=True, dtype=float).set_axis(f)


# 1. Descomposición STL ------------------------------------------------------------------------------
trazas = figura_plotly("parcial_andalucia.ipynb", "Descomposición STL")
fig, ejes = plt.subplots(4, 1, figsize=(ANCHO, 2.75), sharex=True)
for eje, traza, nombre in zip(ejes, trazas, ["Observada", "Tendencia", "Estacional", "Residuo"]):
    eje.plot(fechas(traza["x"]), valores(traza["y"]), color="black", lw=0.6)
    eje.set_ylabel(nombre)
ejes[0].set_title("Descomposición STL de tmax (°C), periodo 52")
fig.align_ylabels(ejes)
guardar(fig, "stl")

# 2. Identificación: ACF y PACF de la serie, PACF de los residuos de la regresión con dummies --------
X = sm.add_constant(dummies_mes(y_val.index))
residuos = sm.OLS(y_val.values, X).fit().resid
fig, ejes = plt.subplots(1, 3, figsize=(ANCHO, 1.7))
plot_acf(y, lags=104, ax=ejes[0], markersize=2, title=r"ACF de tmax")
plot_pacf(y, lags=26, ax=ejes[1], method="ywm", markersize=2, title=r"PACF de tmax")
plot_pacf(residuos, lags=26, ax=ejes[2], method="ywm", markersize=2, title="PACF de los residuos\nde la regresión con dummies")
for eje in ejes:
    eje.set_xlabel("rezago (semanas)")
    eje.set_ylim(-0.3, 1.05)
fig.tight_layout(w_pad=0.6)
guardar(fig, "acf_pacf")

# 3. Año de prueba: real frente a los modelos ---------------------------------------------------------
trazas = {t["name"]: t for t in figura_plotly("parcial_andalucia.ipynb", "Año de prueba: regresión dinámica")}
estilos = {
    "Real": ("Real", "black", "-", 1.6),
    "Regresión dinámica: AR(7) + dummies": ("Regresión dinámica AR(7) + dummies", ROJO, "-", 1.1),
    "ETS: Estacional sin tendencia": ("ETS(A,N,A)", AZUL, "--", 1.0),
    "Regresión: Dummies de mes": ("Regresión con dummies de mes", GRIS, ":", 1.1),
}
fig, eje = plt.subplots(figsize=(ANCHO, 1.9))
for nombre, (etiqueta, color, linea, grosor) in estilos.items():
    t = trazas[nombre]
    eje.plot(fechas(t["x"]), valores(t["y"]), color=color, ls=linea, lw=grosor, label=etiqueta)
for origen in fechas(trazas["Real"]["x"])[::H][1:]:
    eje.axvline(origen, color="0.85", lw=0.5, zorder=0)
eje.set_ylabel(r"°C")
eje.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.5)
guardar(fig, "prueba")

# 4. RMSE por horizonte ------------------------------------------------------------------------------
trazas = {t["name"]: t for t in figura_plotly("parcial_andalucia.ipynb", "RMSE por horizonte (año de prueba)")}
estilos = {
    "Regresión dinámica: AR(7) + dummies": ("Regresión dinámica", ROJO, "o"),
    "ETS: Estacional sin tendencia": ("ETS(A,N,A)", AZUL, "s"),
    "Prophet: búsqueda bayesiana": ("Prophet (Optuna)", VERDE, "^"),
    "Regresión: Dummies de mes": ("Regresión con dummies", GRIS, "v"),
    "ARIMAX: Dummies + errores AR(7)": ("ARIMAX con errores AR(7)", "#8e44ad", "D"),
    "Ingenuo": ("Ingenuo", "black", "x"),
}
fig, eje = plt.subplots(figsize=(ANCHO * 0.62, 1.9))
for nombre, (etiqueta, color, marca) in estilos.items():
    t = trazas[nombre]
    eje.plot(valores(t["x"]), valores(t["y"]), color=color, marker=marca, ms=3, label=etiqueta)
eje.set_xticks([1, 2, 3, 4])
eje.set_xlabel("semanas adelante")
eje.set_ylabel(r"RMSE (°C)")
eje.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
guardar(fig, "horizonte")

# 5. Pronóstico final --------------------------------------------------------------------------------
trazas = figura_plotly("parcial_andalucia.ipynb", "Andalucía: tmax semanal y pronóstico")
observado, superior, inferior, pronostico = trazas
fig, eje = plt.subplots(figsize=(ANCHO, 1.8))
eje.plot(fechas(observado["x"]), valores(observado["y"]), color="black", lw=0.8, label="Observado")
eje.fill_between(fechas(inferior["x"]), valores(inferior["y"]), valores(superior["y"]), color=ROJO, alpha=0.2,
                 lw=0, label=r"Intervalo 95 %")
eje.plot(fechas(pronostico["x"]), valores(pronostico["y"]), color=ROJO, marker="o", ms=2.5, label="Pronóstico")
eje.set_ylabel(r"°C")
eje.legend(ncol=3, frameon=False, loc="upper left")
eje.set_ylim(top=eje.get_ylim()[1] + 0.5)
guardar(fig, "pronostico")

# 6. Supuestos: Q-Q y varianza del residuo por mes (modelo ajustado con todos los datos) ---------------
r = AutoReg(y, lags=P_DIN, trend="c", exog=dummies_mes(y.index)).fit().resid
fig, (eje1, eje2) = plt.subplots(1, 2, figsize=(ANCHO, 1.8))
sm.qqplot(r, line="s", ax=eje1, markersize=1.5, alpha=0.6)
eje1.set_title("Q-Q frente a la normal")
eje1.set_xlabel("cuantiles teóricos")
eje1.set_ylabel("cuantiles de los residuos")
varianza = r.groupby(r.index.month).var()
eje2.bar(MESES, varianza.values, color=GRIS)
eje2.axhline(r.var(), color="black", ls="--", lw=0.8, label="varianza total")
eje2.set_title(r"Varianza del residuo por mes (°C$^2$)")
eje2.tick_params(axis="x", rotation=90)
eje2.legend(frameon=False)
fig.tight_layout(w_pad=1.5)
guardar(fig, "supuestos")

# 7. Bono: forma del ciclo de cada grupo y ciclo en °C -------------------------------------------------
trazas = figura_plotly("bono_clustering.ipynb", "Forma del ciclo anual en cada grupo")
centroides = [t for t in trazas if t.get("name") == "centroide DBA"]
ciclos = {t["name"]: t for t in figura_plotly("bono_clustering.ipynb", "Ciclo anual promedio de cada grupo")}
colores = {1: AZUL, 2: ROJO, 3: VERDE}
fig, (eje1, eje2) = plt.subplots(1, 2, figsize=(ANCHO, 1.9))
for g, t in enumerate(centroides, start=1):
    eje1.plot(valores(t["x"]), valores(t["y"]), color=colores[g], label=f"grupo {g}")
eje1.set_title("Centroides DBA (perfil normalizado)")
eje1.set_ylabel("z")
for g in (1, 2, 3):
    t = ciclos[f"grupo {g}"]
    eje2.plot(valores(t["x"]), valores(t["y"]), color=colores[g], label=f"grupo {g}")
t = ciclos["Andalucía"]
eje2.plot(valores(t["x"]), valores(t["y"]), color="black", ls="--", lw=1.2, label="Andalucía")
eje2.set_title(r"Ciclo anual promedio (°C)")
for eje in (eje1, eje2):
    eje.set_xlabel("semana del año")
eje1.legend(frameon=False, fontsize=6)
eje2.legend(frameon=False, fontsize=6, ncol=2)
fig.tight_layout(w_pad=1.5)
guardar(fig, "grupos")

# 8. Bono: backtesting del experimento en 960 municipios (interacción + duelo por municipio) -----------
trazas_int = {t["name"]: t for t in figura_plotly("experimento_global.ipynb", "MASE medio en 960 municipios")}
trazas_disp = {t["name"]: t for t in figura_plotly("experimento_global.ipynb", "MASE de cada municipio: sobre la diagonal")}

fig, (eje_izq, eje_der) = plt.subplots(1, 2, figsize=(ANCHO, 2.35))

# Panel izquierdo: interacción algoritmo × alcance (ciclo anual con mes)
xs = np.arange(3)
etiquetas_x = ["Local\n(960)", "Grupo DTW\n(3)", "Global único\n(1)"]
for clave, etiqueta, color, marca, pos_va in [
    ("Lineal, mes", "Regresión con rezagos", ROJO, "o", ["top", "bottom", "bottom"]),
    ("LightGBM, mes", "LightGBM", VERDE, "s", ["bottom", "top", "top"]),
]:
    ys = valores(trazas_int[clave]["y"])
    eje_izq.plot(xs, ys, color=color, marker=marca, ms=3.5, lw=1.2, label=etiqueta)
    for x_i, y_i, va in zip(xs, ys, pos_va):
        dy = 0.005 if va == "bottom" else -0.006
        eje_izq.text(x_i, y_i + dy, f"{y_i:.3f}", ha="center", va=va, fontsize=6.5, color=color)
eje_izq.axhline(0.948, color=AZUL, ls=":", lw=1.0)
eje_izq.text(2.22, 0.953, "ETS(A,N,A) local (0.948)", ha="right", va="bottom", fontsize=6.2, color=AZUL)
eje_izq.set_xticks(xs)
eje_izq.set_xticklabels(etiquetas_x)
eje_izq.set_ylabel("MASE medio (960 municipios)")
eje_izq.set_ylim(0.82, 0.995)
eje_izq.set_xlim(-0.25, 2.25)
eje_izq.set_title("Interacción algoritmo × alcance")
eje_izq.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.78), ncol=1)

# Panel derecho: dispersión municipio a municipio (Regresión con rezagos local vs LightGBM DTW)
todos_xy = []
for g_str, color in [("1", AZUL), ("2", ROJO), ("3", VERDE)]:
    t = trazas_disp[g_str]
    x_v, y_v = valores(t["x"]), valores(t["y"])
    todos_xy.extend(x_v)
    todos_xy.extend(y_v)
    eje_der.scatter(x_v, y_v, s=5, alpha=0.42, color=color, edgecolors="none", label=f"grupo {g_str}")
lo, hi = np.percentile(todos_xy, [0.5, 99.5])
eje_der.plot([lo, hi], [lo, hi], color="black", ls="--", lw=0.8)
ta = trazas_disp["Andalucía"]
eje_der.scatter(valores(ta["x"]), valores(ta["y"]), marker="*", s=55, color="black", zorder=5, label="Andalucía")
eje_der.set_xlim(lo, hi)
eje_der.set_ylim(lo, hi)
eje_der.set_xlabel("MASE Regresión con rezagos local")
eje_der.set_ylabel("MASE LightGBM DTW")
eje_der.set_title("Duelo por municipio (sobre diagonal gana local)")
eje_der.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1, markerscale=1.2)

fig.tight_layout(w_pad=2.0)
guardar(fig, "backtesting_global")

print("Figuras en", SALIDA)
