"""Genera recursivo_vs_directo.html: cómo funcionan el pronóstico recursivo y el directo, y cómo les fue.
Lee la caché de experimento_global.ipynb (resultados_exploracion/). Uso: python recursivo_vs_directo.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

H, N, MUNICIPIO = 4, 13, "Andalucía"
COLOR = {"Real": "#191919", "Recursiva": "#ee7fac", "Directa": "#f2a600", "Historia": "#b0b0b0"}
LAYOUT = dict(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=13, color="#191919"),
              margin=dict(l=60, r=20, t=60, b=50), legend=dict(orientation="h", y=-0.18, x=0))
CFG = {"displayModeBar": False, "responsive": True}

grupos = pd.read_csv("grupos_dtw.csv", index_col="municipio")["grupo"]
series = {m: pd.read_csv(Path("series") / f"{m}.csv", parse_dates=["fecha"]).set_index("fecha")["tmax"] for m in grupos.index}
leer = lambda n: pd.read_parquet(Path("resultados_exploracion") / f"{n}.parquet").set_index(["unique_id", "ds"])["pronostico"]
T = pd.DataFrame({"Recursiva": leer("regresion_recursiva_26"), "Directa": leer("regresion_directa_26")})
T["y"] = pd.read_parquet(Path("resultados_exploracion") / "ets_26.parquet").set_index(["unique_id", "ds"])["y"]
T = T.sort_index()
T["bloque"] = T.groupby(level="unique_id").cumcount() // H
T["h"] = T.groupby(level="unique_id").cumcount() % H + 1
escala_pru = pd.Series({m: s.iloc[:-H * N].diff().abs().mean() for m, s in series.items()})
escala_val = pd.Series({m: s.iloc[:-2 * H * N].diff().abs().mean() for m, s in series.items()})

# ---------- 1. Explorador: un origen de Andalucía a la vez ----------
s = series[MUNICIPIO]
anda = T.xs(MUNICIPIO, level="unique_id")
pru = anda[anda["bloque"] >= N]
origenes = pru.index[::H]
f1 = go.Figure()
for i, o in enumerate(origenes):
    bloque = pru.loc[o:].iloc[:H]
    entradas = s.loc[:o].iloc[:-1].iloc[-4:]          # las 4 semanas observadas que usan los modelos
    contexto = s.loc[:o].iloc[:-1].iloc[-10:]
    v = i == 0
    f1.add_scatter(x=contexto.index, y=contexto, name="Historia observada", line=dict(color=COLOR["Historia"], width=2), visible=v)
    f1.add_scatter(x=entradas.index, y=entradas, name="Entradas: últimas 4 semanas reales", mode="markers",
                   marker=dict(color="#191919", size=11, symbol="square-open", line=dict(width=2)), visible=v)
    f1.add_scatter(x=[entradas.index[-1], *bloque.index], y=[entradas.iloc[-1], *bloque["y"]], name="Real",
                   line=dict(color=COLOR["Real"], width=2.5), mode="lines+markers", marker=dict(size=7), visible=v)
    for modelo in ["Recursiva", "Directa"]:
        err = (bloque[modelo] - bloque["y"]).abs()
        f1.add_scatter(x=[entradas.index[-1], *bloque.index], y=[entradas.iloc[-1], *bloque[modelo]], name=modelo,
                       line=dict(color=COLOR[modelo], width=3, dash="dash" if modelo == "Recursiva" else "solid"),
                       mode="lines+markers", marker=dict(size=9), visible=v,
                       customdata=np.r_[np.nan, err.values], hovertemplate="%{y:.2f} °C · error %{customdata:.2f} °C")
POR = 5
botones = [dict(label=f"{o:%d-%b-%y}", method="update",
                args=[{"visible": [j // POR == i for j in range(POR * len(origenes))]}])
           for i, o in enumerate(origenes)]
f1.update_layout(**LAYOUT, height=470, hovermode="x unified", yaxis_title="tmax semanal (°C)",
                 title=f"{MUNICIPIO}: los dos pronósticos desde un mismo origen (elige el origen)",
                 updatemenus=[dict(type="dropdown", buttons=botones, x=1, xanchor="right", y=1.17, showactive=True)])

# ---------- 2. Error según el horizonte, en los dos años ----------
def mase_por_h(sel, escala):
    t = T[sel]
    e = t[["Recursiva", "Directa"]].sub(t["y"], axis=0).abs()
    e = e.div(escala.reindex(t.index.get_level_values("unique_id")).values, axis=0)
    return e.groupby(t["h"]).mean()

por_h = {"Año de prueba (abr-2025 a abr-2026)": mase_por_h(T["bloque"] >= N, escala_pru),
         "Año de validación (abr-2024 a abr-2025)": mase_por_h(T["bloque"] < N, escala_val)}
f2 = go.Figure()
for k, (anio, tabla) in enumerate(por_h.items()):
    for modelo in ["Recursiva", "Directa"]:
        f2.add_scatter(x=[f"semana {h}" for h in tabla.index], y=tabla[modelo], name=modelo, visible=k == 0,
                       line=dict(color=COLOR[modelo], width=3, dash="dash" if modelo == "Recursiva" else "solid"),
                       mode="lines+markers", marker=dict(size=10), hovertemplate="MASE %{y:.3f}")
f2.update_layout(**LAYOUT, height=420, hovermode="x unified", yaxis_title="MASE medio (960 municipios)",
                 title="¿Cómo crece el error al alejarse del origen?",
                 updatemenus=[dict(type="buttons", direction="right", x=1, xanchor="right", y=1.17, buttons=[
                     dict(label="Prueba", method="update", args=[{"visible": [True, True, False, False]}]),
                     dict(label="Validación", method="update", args=[{"visible": [False, False, True, True]}])])])

# ---------- 3. ¿En cuántos municipios gana cada una, por horizonte? ----------
p = T[T["bloque"] >= N]
mae = p[["Recursiva", "Directa"]].sub(p["y"], axis=0).abs().groupby([p.index.get_level_values("unique_id"), p["h"]]).mean()
gana = (mae["Directa"] < mae["Recursiva"]).groupby(level=1).mean() * 100
iguales = pd.Series(np.isclose(mae["Directa"], mae["Recursiva"]), index=mae.index).groupby(level=1).mean() == 1   # semana 1: es el mismo modelo
f3 = go.Figure(go.Bar(x=[f"semana {h}" for h in gana.index], y=gana.where(~iguales, 0), marker_color=COLOR["Directa"],
                      text=["idénticas" if iguales[h] else f"{v:.0f} %" for h, v in gana.items()], textposition="outside",
                      hovertemplate="%{y:.1f} %"))
f3.add_hline(y=50, line=dict(color="#8a8a8a", dash="dash"), annotation_text="empate (50 %)", annotation_position="top left")
f3.update_layout(**LAYOUT, height=380, yaxis=dict(title="% de municipios", range=[0, 100]),
                 title="Año de prueba: % de municipios en que la directa le gana a la recursiva")

resumen = {anio: tabla.mean() for anio, tabla in por_h.items()}
html = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False, config=CFG) for i, f in enumerate([f1, f2, f3])]
pru_r, pru_d = resumen["Año de prueba (abr-2025 a abr-2026)"]
val_r, val_d = resumen["Año de validación (abr-2024 a abr-2025)"]

pagina = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Pronóstico recursivo vs. directo</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;color:#191919;max-width:1100px;margin:32px auto;padding:0 20px;background:#fafafa;line-height:1.5}}
h1{{font-size:26px;margin-bottom:4px}} h2{{font-size:20px;margin-top:36px;border-bottom:1px solid #e5e5e5;padding-bottom:6px}}
.sub{{color:#5c5c5c}} .card{{background:white;border:1px solid #ececec;border-radius:10px;padding:16px;margin:16px 0}}
.flujo{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
.paso{{display:flex;align-items:center;gap:6px;margin:8px 0;flex-wrap:wrap}}
.caja{{padding:6px 10px;border-radius:6px;font-size:13px;white-space:nowrap}}
.real{{background:#eeeeee;border:1px solid #c9c9c9}} .rec{{background:#fde7f0;border:1px solid #ee7fac}}
.dir{{background:#fdf1d6;border:1px solid #f2a600}} .mod{{background:#191919;color:white}}
.flecha{{color:#8a8a8a}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:8px 10px;border-bottom:1px solid #eee;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}}
</style></head><body>
<h1>Pronóstico recursivo vs. directo</h1>
<p class="sub">Regresión lineal local (rezagos 1–4 y 52 + mes), {MUNICIPIO} y 960 municipios, horizonte de 4 semanas.</p>

<h2>1. Cómo funciona cada uno</h2>
<div class="card flujo">
<div><b>Recursivo: un modelo, 4 pasos</b>
<div class="paso"><span class="caja real">4 semanas reales</span><span class="flecha">→</span><span class="caja mod">modelo</span><span class="flecha">→</span><span class="caja rec">sem 1</span></div>
<div class="paso"><span class="caja real">3 reales</span><span class="caja rec">+ sem 1 pronosticada</span><span class="flecha">→</span><span class="caja mod">modelo</span><span class="flecha">→</span><span class="caja rec">sem 2</span></div>
<div class="paso"><span class="caja real">2 reales</span><span class="caja rec">+ sem 1 y 2 pronosticadas</span><span class="flecha">→</span><span class="caja mod">modelo</span><span class="flecha">→</span><span class="caja rec">sem 3</span></div>
<div class="paso"><span class="caja real">1 real</span><span class="caja rec">+ sem 1, 2 y 3 pronosticadas</span><span class="flecha">→</span><span class="caja mod">modelo</span><span class="flecha">→</span><span class="caja rec">sem 4</span></div>
<p class="sub">Cada paso usa los pronósticos anteriores como si fueran datos: si el modelo tiene un error sistemático, se acumula.</p></div>
<div><b>Directo: 4 modelos, 1 paso cada uno</b>
<div class="paso"><span class="caja real">4 semanas reales</span><span class="flecha">→</span><span class="caja mod">modelo 1</span><span class="flecha">→</span><span class="caja dir">sem 1</span></div>
<div class="paso"><span class="caja real">4 semanas reales</span><span class="flecha">→</span><span class="caja mod">modelo 2</span><span class="flecha">→</span><span class="caja dir">sem 2</span></div>
<div class="paso"><span class="caja real">4 semanas reales</span><span class="flecha">→</span><span class="caja mod">modelo 3</span><span class="flecha">→</span><span class="caja dir">sem 3</span></div>
<div class="paso"><span class="caja real">4 semanas reales</span><span class="flecha">→</span><span class="caja mod">modelo 4</span><span class="flecha">→</span><span class="caja dir">sem 4</span></div>
<p class="sub">Los 4 modelos reciben la misma entrada real; cada uno aprendió a mirar a una distancia distinta. El pronóstico final es la lista de sus 4 salidas. En la semana 1 los dos métodos son <b>idénticos</b>: el modelo 1 es el mismo modelo de 1 paso de la recursiva; se separan desde la semana 2.</p></div>
</div>

<h2>2. Un origen a la vez</h2>
<p>Los cuadrados son las 4 semanas reales que entran a los modelos. La recursiva (rosa, discontinua) y la directa (amarilla) parten del mismo punto; pasa el cursor para ver el error de cada semana.</p>
<div class="card">{html[0]}</div>

<h2>3. ¿Qué pasó en los datos?</h2>
<div class="card">{html[1]}</div>
<div class="card">{html[2]}</div>
<div class="card"><table>
<tr><th></th><th>MASE medio recursiva</th><th>MASE medio directa</th><th>Diferencia</th></tr>
<tr><td>Año de prueba</td><td>{pru_r:.3f}</td><td>{pru_d:.3f}</td><td>{(pru_d / pru_r - 1) * 100:+.1f} %</td></tr>
<tr><td>Año de validación</td><td>{val_r:.3f}</td><td>{val_d:.3f}</td><td>{(val_d / val_r - 1) * 100:+.1f} %</td></tr>
</table></div>

<h2>4. ¿Cuándo usar cada uno?</h2>
<div class="card"><table>
<tr><th></th><th>Recursivo</th><th>Directo</th></tr>
<tr><td><b>Ventaja</b></td><td>Un solo modelo, entrenado con el objetivo más fácil (la semana siguiente). Pronósticos coherentes entre sí.</td>
<td>El error de una semana no contamina las otras. Cada modelo se optimiza para su horizonte.</td></tr>
<tr><td><b>Desventaja</b></td><td>Un error sistemático del modelo se acumula paso a paso.</td>
<td>Cada modelo usa información más vieja respecto a lo que predice, y hay 4 veces más parámetros que estimar.</td></tr>
<tr><td><b>Conviene cuando</b></td><td>El modelo está bien especificado, el horizonte es corto o hay pocos datos.</td>
<td>El modelo es una simplificación (mal especificado), el horizonte es largo y hay datos suficientes.</td></tr>
<tr><td><b>En este trabajo</b></td><td>Mejor para LightGBM (0.851 contra 0.882 directo): al ser flexible, se equivoca poco en cada paso.</td>
<td>Mejor para la regresión lineal en el año de prueba, pero no en el de validación: la ventaja es pequeña y depende del año.</td></tr>
</table>
<p class="sub">Que el error se propague no es malo en sí: si el modelo es correcto, la incertidumbre de la semana 1 <i>debe</i> pasar a la semana 2, porque el futuro sí depende de ella. El problema es propagar un error sistemático.</p></div>
</body></html>"""
Path("recursivo_vs_directo.html").write_text(pagina, encoding="utf-8")
print("ok", {k: v.round(3).to_dict() for k, v in por_h.items()}, "gana directa %:", gana.round(0).to_dict())
