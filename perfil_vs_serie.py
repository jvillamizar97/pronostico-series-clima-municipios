"""Genera perfil_vs_serie.html: por qué el bono agrupa por perfil anual y no por la serie completa.
Una serie = ciclo anual (clima) + anomalía (tiempo). Las anomalías son comunes a todo el país, así que comparar series
completas hace parecer similares a municipios con ciclos opuestos. Uso: python perfil_vs_serie.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

H, N, MUNICIPIO = 4, 13, "Andalucía"
EJEMPLOS = ["Santa Marta", "Neiva", "Montería", "Valledupar", "Villavicencio", "Yopal"]

grupos = pd.read_csv("grupos_dtw.csv", index_col="municipio")["grupo"]
tmax = pd.DataFrame({m: pd.read_csv(Path("series") / f"{m}.csv", parse_dates=["fecha"]).set_index("fecha")["tmax"]
                     for m in grupos.index}).asfreq("W-SUN").iloc[:-H * N]          # sin el año de prueba, como el bono
semana = np.minimum(tmax.index.isocalendar().week.values, 52)
perfil = tmax.groupby(semana).mean()
anomalia = tmax - perfil.loc[semana].set_axis(tmax.index)
z = lambda d: (d - d.mean()) / d.std()
serie_z, perfil_z = z(tmax), z(perfil)

# Correlación de cada municipio con Andalucía: serie completa, perfil y anomalías
corr = pd.DataFrame({"serie": serie_z.corrwith(serie_z[MUNICIPIO]), "perfil": perfil_z.corrwith(perfil_z[MUNICIPIO]),
                     "anomalia": anomalia.corrwith(anomalia[MUNICIPIO]), "grupo": grupos}).drop(MUNICIPIO)
print(corr.loc[EJEMPLOS].round(2))

ventana = tmax.index[-156:]                                                      # últimos 3 años de la historia
fechas = [f"{d:%Y-%m-%d}" for d in ventana]
def municipio(m):
    """Lo que el HTML necesita de un municipio. El ciclo va en la misma escala z que la serie, para que se vea que
    serie = ciclo + anomalía; la anomalía va en °C."""
    ciclo = (perfil.loc[semana[-156:], m].values - tmax[m].mean()) / tmax[m].std()
    datos_m = {"grupo": int(grupos[m]), "serie": serie_z.loc[ventana, m].round(3).tolist(), "ciclo": ciclo.round(3).tolist(),
               "anomalia": anomalia.loc[ventana, m].round(3).tolist(), "perfil": perfil_z[m].round(3).tolist()}
    if m != MUNICIPIO:
        datos_m |= corr.loc[m, ["serie", "perfil", "anomalia"]].astype(float).round(2).to_dict()
    return datos_m

datos = {"fechas": fechas, "municipio": MUNICIPIO, "ejemplos": EJEMPLOS,
         "series": {m: municipio(m) for m in [MUNICIPIO, *EJEMPLOS]},
         "todos": {"serie": corr["serie"].round(3).tolist(), "perfil": corr["perfil"].round(3).tolist(),
                   "grupo": corr["grupo"].tolist(), "nombre": corr.index.tolist()}}

HTML = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>¿Por qué agrupar por perfil anual y no por la serie completa?</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--anda:#d6336c;--otro:#257de0;--txt:#191919;--sub:#5a5a5a;--bg:#fafaf8;--line:#e4e4e0}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;color:var(--txt);background:var(--bg);line-height:1.5}
main{max-width:1100px;margin:auto;padding:32px 24px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:36px 0 6px}p.sub{color:var(--sub);margin:0 0 16px}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px;margin:12px 0}
.botones{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 4px}
button{font:inherit;font-size:14px;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 14px;cursor:pointer}
button.on{background:var(--txt);color:#fff;border-color:var(--txt)}
.ecuacion{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:8px;align-items:center}
.ecuacion .op{font-size:28px;color:var(--sub);text-align:center}
.titulo{font-size:14px;font-weight:600;margin-bottom:2px}.titulo span{font-weight:400;color:var(--sub)}
.corr{display:inline-block;font-size:13px;font-weight:600;border-radius:999px;padding:2px 10px;margin-top:4px;color:#fff}
.tres{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.tres .card{margin:0}
.idea{border-left:4px solid var(--txt);font-size:15px}
.grupo1{color:#f2a600}.grupo2{color:#d6336c}.grupo3{color:#257de0}
@media(max-width:850px){.ecuacion,.tres{grid-template-columns:1fr}.ecuacion .op{display:none}}
</style></head><body><main>

<h1>¿Por qué agrupar por perfil anual y no por la serie completa?</h1>
<p class="sub">Bono: clustering DTW de 960 municipios. Datos reales de <code>tmax</code> semanal, sin el año de prueba.</p>

<div class="card idea"><b>La idea en una línea:</b> cada serie es <b>ciclo anual</b> (el clima, propio de cada región) + <b>anomalía</b> (el tiempo: El Niño, olas de calor, <i>común a todo el país</i>). Si se comparan las series completas, las anomalías compartidas hacen parecer similares a municipios con climas opuestos.</div>

<h2>1. Una serie = ciclo + anomalía</h2>
<p class="sub">Elige un municipio para compararlo con <b style="color:var(--anda)">Andalucía</b> (últimos 3 años de la historia).</p>
<div class="botones" id="botones"></div>
<div class="ecuacion">
  <div><div class="titulo">Serie completa <span>(z)</span></div><div id="gSerie" style="height:260px"></div><div id="cSerie"></div></div>
  <div class="op">=</div>
  <div><div class="titulo">Ciclo anual <span>(clima)</span></div><div id="gCiclo" style="height:260px"></div><div id="cPerfil"></div></div>
  <div class="op">+</div>
  <div><div class="titulo">Anomalía <span>(tiempo, °C)</span></div><div id="gAnom" style="height:260px"></div><div id="cAnom"></div></div>
</div>
<div class="card" id="lectura" style="font-size:15px"></div>

<h2>2. Lo que ve cada comparación</h2>
<p class="sub">El mismo par de municipios, comparado de dos formas. A la izquierda la serie completa; a la derecha solo el perfil anual (52 semanas, normalizado).</p>
<div class="ecuacion" style="grid-template-columns:1fr 1fr">
  <div class="card" style="margin:0"><div class="titulo">Comparando la serie completa</div><div id="gComp1" style="height:300px"></div></div>
  <div class="card" style="margin:0"><div class="titulo">Comparando el perfil anual</div><div id="gComp2" style="height:300px"></div></div>
</div>

<h2>3. Los 960 municipios a la vez</h2>
<p class="sub">Cada punto es un municipio: su parecido con Andalucía según la serie completa (eje x) y según el perfil anual (eje y). Color = grupo DTW del bono.</p>
<div class="card"><div id="gTodos" style="height:480px"></div></div>
<div class="tres">
  <div class="card"><b>Eje x (serie completa):</b> las medianas de los grupos van de −0.08 a 0.77. Las anomalías compartidas acercan a todos a Andalucía.</div>
  <div class="card"><b>Eje y (perfil):</b> van de −0.63 a 0.87: casi el doble de separación. El grupo 3 aparece con su ciclo <b>opuesto</b>.</div>
  <div class="card"><b>La diagonal:</b> el 98 % del grupo 1 y el 100 % del grupo 3 quedan <b>debajo</b>: la serie completa los hacía ver más parecidos a Andalucía de lo que es su clima. Su propio grupo (2) queda casi todo encima.</div>
</div>

<h2>4. En una frase</h2>
<div class="card idea">"Comparar series completas es como comparar a dos personas por la ropa que llevan un día de lluvia: todos llevan paraguas y parecen iguales. El perfil anual compara su armario de todo el año."</div>
</main>

<script>
const D = __DATOS__;
const A = D.series[D.municipio];
const colG = {1: "#f2a600", 2: "#d6336c", 3: "#257de0"};
const base = {margin: {l: 40, r: 10, t: 6, b: 30}, font: {family: "Inter, system-ui, sans-serif", size: 11},
              showlegend: false, plot_bgcolor: "#fff", paper_bgcolor: "#fff", hovermode: "x unified"};
const cfg = {displayModeBar: false, responsive: true};
const insignia = (r, txt) => `<span class="corr" style="background:${r > 0.5 ? "#2b8a3e" : r > 0 ? "#868e96" : "#c92a2a"}">${txt}: ${r >= 0 ? "+" : ""}${r.toFixed(2)}</span>`;
const pareja = (campo, otro, nombre, x) => [
  {x, y: A[campo], name: D.municipio, line: {color: "#d6336c", width: 2}},
  {x, y: D.series[otro][campo], name: nombre, line: {color: "#257de0", width: 2}}];

function dibujar(otro) {
  const O = D.series[otro], f = D.fechas, sem = [...Array(52).keys()].map(i => i + 1);
  document.querySelectorAll("#botones button").forEach(b => b.classList.toggle("on", b.dataset.m === otro));
  Plotly.react("gSerie", pareja("serie", otro, otro, f), base, cfg);
  Plotly.react("gCiclo", pareja("ciclo", otro, otro, f), base, cfg);
  Plotly.react("gAnom", pareja("anomalia", otro, otro, f), base, cfg);
  document.getElementById("cSerie").innerHTML = insignia(O.serie, "correlación");
  document.getElementById("cPerfil").innerHTML = insignia(O.perfil, "correlación");
  document.getElementById("cAnom").innerHTML = insignia(O.anomalia, "correlación");
  const lay2 = {...base, showlegend: true, legend: {orientation: "h", y: -0.15}};
  Plotly.react("gComp1", pareja("serie", otro, otro, f), {...lay2, annotations: [{x: 0.02, y: 0.98, xref: "paper", yref: "paper", showarrow: false, xanchor: "left", text: "correlación " + O.serie.toFixed(2), font: {size: 13}}]}, cfg);
  Plotly.react("gComp2", pareja("perfil", otro, otro, sem), {...lay2, xaxis: {title: "semana del año"}, annotations: [{x: 0.02, y: 0.98, xref: "paper", yref: "paper", showarrow: false, xanchor: "left", text: "correlación " + O.perfil.toFixed(2), font: {size: 13}}]}, cfg);
  const mismo = O.grupo === A.grupo;
  document.getElementById("lectura").innerHTML = mismo
    ? `<b>${otro}</b> está en el <b>mismo grupo</b> que Andalucía (grupo ${O.grupo}): ciclo muy parecido (perfil ${O.perfil.toFixed(2)}) y anomalías parecidas (${O.anomalia.toFixed(2)}). La serie completa (${O.serie.toFixed(2)}) los ve parecidos, pero <b>menos que el perfil</b>: el tiempo propio de cada uno diluye el parecido de clima.`
    : `<b>${otro}</b> está en <b>otro grupo</b> (grupo ${O.grupo}): su ciclo es ${O.perfil < 0 ? "<b>opuesto</b>" : "distinto"} al de Andalucía (perfil ${O.perfil.toFixed(2)}), pero sus <b>anomalías se parecen</b> (${O.anomalia.toFixed(2)}): cuando llega El Niño, se calientan los dos. Por eso la serie completa (${O.serie.toFixed(2)}) los hace ver <b>más parecidos de lo que son</b>. El perfil anual muestra la diferencia real de clima.`;
}

document.getElementById("botones").innerHTML = D.ejemplos.map(m =>
  `<button data-m="${m}" onclick="dibujar('${m}')">${m} <span style="opacity:.6">· grupo ${D.series[m].grupo}</span></button>`).join("");

// Los 960 municipios
const T = D.todos;
Plotly.newPlot("gTodos", [1, 2, 3].map(g => {
  const idx = T.grupo.map((v, i) => v === g ? i : -1).filter(i => i >= 0);
  return {x: idx.map(i => T.serie[i]), y: idx.map(i => T.perfil[i]), text: idx.map(i => T.nombre[i]), mode: "markers",
          type: "scatter", name: "grupo " + g + (g === A.grupo ? " (el de Andalucía)" : ""), marker: {color: colG[g], size: 6, opacity: 0.6},
          hovertemplate: "%{text}<br>serie completa %{x:.2f}<br>perfil %{y:.2f}<extra></extra>"};
}), {...base, showlegend: true, hovermode: "closest", legend: {orientation: "h", y: -0.12},
     xaxis: {title: "correlación con Andalucía: serie completa", range: [-1.05, 1.05], zeroline: true},
     yaxis: {title: "correlación con Andalucía: perfil anual", range: [-1.05, 1.05], zeroline: true},
     shapes: [{type: "line", x0: -1, y0: -1, x1: 1, y1: 1, line: {dash: "dot", color: "#aaa"}}],
     annotations: [{x: 0.75, y: 0.62, text: "línea de igualdad", showarrow: false, font: {color: "#999"}}]}, cfg);

dibujar("Montería");
</script></body></html>"""

Path("perfil_vs_serie.html").write_text(HTML.replace("__DATOS__", json.dumps(datos, ensure_ascii=False)), encoding="utf-8")
print("perfil_vs_serie.html generado")
