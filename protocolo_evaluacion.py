"""Genera protocolo_evaluacion.html: explicación interactiva del protocolo de evaluación del parcial
(ventana expansiva, 13 bloques de 4 semanas, validación para elegir y prueba para medir).
Usa la serie real de Andalucía y los pronósticos ETS(A,N,A) guardados por experimento_global.ipynb.
Uso: python protocolo_evaluacion.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

H, N = 4, 13
y = pd.read_csv("series/Andalucía.csv", parse_dates=["fecha"]).set_index("fecha")["tmax"]
ets = pd.read_parquet("resultados_exploracion/ets_26.parquet").query("unique_id == 'Andalucía'").reset_index(drop=True)

# Pronóstico ETS e ingenuo (repetir la última semana observada) de cada bloque: 13 de validación + 13 de prueba
inicio = len(y) - 2 * H * N
ingenuo = np.repeat([y.iloc[inicio + H * b - 1] for b in range(2 * N)], H)
assert (ets["ds"].values == y.index[inicio:].values).all()

datos = {
    "fechas": [f"{d:%Y-%m-%d}" for d in y.index],
    "y": y.round(3).tolist(),
    "ets": ets["pronostico"].round(3).tolist(),
    "ingenuo": np.round(ingenuo, 3).tolist(),
    "inicio": inicio, "H": H, "N": N,
}

HTML = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Protocolo de evaluación: ventana expansiva</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--ent:#257de0;--val:#f2a600;--pru:#6a4ce2;--ets:#d6336c;--ing:#7a7a7a;--txt:#191919;--sub:#5a5a5a;--bg:#fafaf8;--card:#fff;--line:#e4e4e0}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;color:var(--txt);background:var(--bg);line-height:1.5}
main{max-width:1100px;margin:auto;padding:32px 24px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}p.sub{color:var(--sub);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:14px 0}
.linea{display:flex;height:46px;border-radius:8px;overflow:hidden;font-size:13px;font-weight:600;color:#fff}
.linea div{display:flex;align-items:center;justify-content:center;text-align:center;padding:0 6px}
.fechas{display:flex;justify-content:space-between;font-size:12px;color:var(--sub);margin-top:6px}
.ley{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--sub);margin-top:12px}
.ley span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px;background:var(--c)}
.controles{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
button,select{font:inherit;font-size:14px;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 14px;cursor:pointer}
button.on{background:var(--txt);color:#fff;border-color:var(--txt)}
input[type=range]{flex:1;min-width:220px;accent-color:var(--txt)}
.bloques{display:grid;grid-template-columns:repeat(13,1fr);gap:4px;margin:10px 0 4px}
.bloques div{height:34px;border-radius:6px;background:#eee;font-size:11px;display:flex;align-items:center;justify-content:center;cursor:pointer;color:var(--sub);border:2px solid transparent}
.bloques div.hecho{color:#fff}.bloques div.actual{border-color:var(--txt)}
.panel{display:grid;grid-template-columns:1.3fr 1fr;gap:14px}
.paso{font-size:14px}.paso b{color:var(--txt)}
.metr{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px 14px;font-size:14px;align-items:center}
.metr .num{font-variant-numeric:tabular-nums;font-weight:600;text-align:right}
.barra{height:8px;border-radius:4px;background:var(--c)}
.pasos{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.pasos .card{margin:0}.pasos h3{margin:0 0 6px;font-size:15px}.pasos p{margin:0;font-size:14px;color:var(--sub)}
.num-paso{display:inline-block;width:24px;height:24px;border-radius:50%;background:var(--txt);color:#fff;text-align:center;font-size:13px;line-height:24px;margin-right:6px}
.comp{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.mal{border-left:4px solid #c92a2a}.bien{border-left:4px solid #2b8a3e}
code{background:#f0f0ec;padding:1px 5px;border-radius:4px;font-size:13px}
table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left}
@media(max-width:800px){.panel,.pasos,.comp{grid-template-columns:1fr}}
</style></head><body><main>

<h1>Protocolo de evaluación: ¿cómo se pone a prueba cada modelo?</h1>
<p class="sub">Andalucía, <code>tmax</code> semanal, 850 semanas (ene-2010 a abr-2026). Datos y pronósticos reales del ETS(A,N,A) elegido en el parcial.</p>

<h2>1. El mapa: tres tramos de la serie</h2>
<div class="card">
  <div class="linea">
    <div style="flex:746;background:var(--ent)">Entrenamiento: 746 semanas (2010 → abr-2024)</div>
    <div style="flex:52;background:var(--val);font-size:12px">Validación</div>
    <div style="flex:52;background:var(--pru);font-size:12px">Prueba</div>
  </div>
  <div class="fechas"><span>03-ene-2010</span><span style="margin-left:auto;margin-right:60px">21-abr-2024</span><span>20-abr-2025 → 12-abr-2026</span></div>
  <div class="ley">
    <span style="--c:var(--ent)">Entrenamiento: el modelo aprende de aquí</span>
    <span style="--c:var(--val)">Validación (52 semanas): se <b>elige</b> la configuración</span>
    <span style="--c:var(--pru)">Prueba (52 semanas): se <b>mide</b> el error final, sin tocar nada</span>
  </div>
</div>

<h2>2. La ventana expansiva, bloque por bloque</h2>
<p class="sub">Mueve el control o dale a ▶. En cada origen el modelo se <b>reentrena con todo el pasado</b>, pronostica las <b>4 semanas siguientes</b> y se compara con lo que realmente pasó. Después la ventana crece 4 semanas y se repite.</p>
<div class="card">
  <div class="controles">
    <button id="bVal">Año de validación</button><button id="bPru" class="on">Año de prueba</button>
    <button id="play">▶ Reproducir</button>
    <input type="range" id="orig" min="1" max="13" value="1">
    <button id="zoom">Ver toda la historia</button>
  </div>
  <div class="bloques" id="bloques"></div>
  <div style="font-size:12px;color:var(--sub)">Bloques de 4 semanas (color = ya evaluado: verde si ETS le gana al ingenuo en ese bloque, gris oscuro si no)</div>
  <div id="graf" style="height:420px"></div>
  <div class="panel">
    <div class="card paso" id="texto"></div>
    <div class="card"><div style="font-size:13px;color:var(--sub);margin-bottom:8px">RMSE acumulado hasta este bloque (°C)</div>
      <div class="metr" id="metr"></div>
      <div style="font-size:12px;color:var(--sub);margin-top:10px" id="nota"></div></div>
  </div>
</div>

<h2>3. Validación para elegir, prueba para medir</h2>
<p class="sub">La misma regla (<code>competir</code>) en todas las familias: promedio móvil, ETS, regresión, ARIMA y Prophet.</p>
<div class="pasos">
  <div class="card"><h3><span class="num-paso">1</span>Validar</h3><p>Cada configuración (por ejemplo, las 6 versiones de ETS) pasa por los 13 bloques del <b style="color:var(--val)">año de validación</b>.</p></div>
  <div class="card"><h3><span class="num-paso">2</span>Elegir</h3><p>Gana la de menor RMSE de validación. En ETS: <b>estacional sin tendencia</b> (0.636).</p></div>
  <div class="card"><h3><span class="num-paso">3</span>Probar</h3><p>La ganadora pasa por los 13 bloques del <b style="color:var(--pru)">año de prueba</b>: RMSE 0.581. Ya no se cambia nada.</p></div>
  <div class="card"><h3><span class="num-paso">4</span>Comparar</h3><p>Las ganadoras de cada familia se comparan entre sí en prueba, contra la vara del <b>ingenuo</b> (0.672).</p></div>
</div>
<div class="card" style="font-size:14px">
  <b>Ejemplo de por qué importa:</b> en el promedio móvil la validación eligió <b>k = 6</b>, pero en prueba el mejor habría sido <b>k = 2</b>. Cambiar a k = 2 después de ver la prueba sería <b>fuga de datos</b>: el error reportado sería optimista. El SARIMA es el otro caso: fue el mejor en validación (0.621) y cayó en prueba (0.658). Sin un año de prueba intocable, lo habríamos elegido creyendo que era el mejor.
</div>

<h2>4. ¿Por qué así y no de otra forma?</h2>
<div class="comp">
  <div class="card mal"><b>✗ Partir al azar (k-fold clásico)</b><p style="font-size:14px;color:var(--sub);margin:6px 0 0">Mezcla semanas del futuro en el entrenamiento: el modelo "ve" lo que debe pronosticar. En series de tiempo el orden importa, y el error sale artificialmente bajo.</p></div>
  <div class="card bien"><b>✓ Ventana expansiva</b><p style="font-size:14px;color:var(--sub);margin:6px 0 0">En cada origen solo se usa el pasado, igual que en la vida real: el lunes se pronostica con lo que se sabe el domingo. Al reentrenar en cada origen, el modelo incorpora lo último observado.</p></div>
  <div class="card bien"><b>✓ Bloques de 4 semanas sin solapamiento</b><p style="font-size:14px;color:var(--sub);margin:6px 0 0">El enunciado pide 4 semanas. Con 13 bloques se cubre el año completo (52 semanas, las 4 estaciones) y cada semana se evalúa una sola vez.</p></div>
  <div class="card bien"><b>✓ Una misma función para todos</b><p style="font-size:14px;color:var(--sub);margin:6px 0 0"><code>evaluar(pronosticar, y)</code> recibe cualquier modelo con la forma <code>pronosticar(train, h)</code>. Todos se miden en las mismas 52 semanas: la comparación es justa.</p></div>
</div>

<h2>5. Las métricas</h2>
<div class="card"><table>
<tr><th>Métrica</th><th>Fórmula (e = pronóstico − real)</th><th>Para qué</th></tr>
<tr><td><b>RMSE</b></td><td>√ promedio(e²)</td><td><b>Criterio de selección</b>: castiga más los errores grandes</td></tr>
<tr><td>MAE</td><td>promedio(|e|)</td><td>Error típico en °C</td></tr>
<tr><td>MASE</td><td>MAE / MAE del ingenuo a 1 paso (0.521 °C)</td><td>&lt; 1: mejor que repetir la última semana</td></tr>
<tr><td>Sesgo</td><td>promedio(e)</td><td>&gt; 0: el modelo sobreestima</td></tr>
<tr><td>MAPE</td><td>promedio(|e| / real) × 100</td><td>Solo informativo</td></tr>
</table></div>
</main>

<script>
const D = __DATOS__;
const fechas = D.fechas, y = D.y, H = D.H, N = D.N;
let anio = "pru", k = 1, completo = false, timer = null;
const col = {ent:"#257de0", val:"#f2a600", pru:"#6a4ce2", ets:"#d6336c", ing:"#7a7a7a"};
const fmt = d => new Date(d + "T00:00:00").toLocaleDateString("es-ES", {day:"2-digit", month:"short", year:"numeric"});
const rmse = a => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);

function bloque(b) {                     // b = 1..13 del año elegido -> índices en la serie y en los pronósticos
  const off = (anio === "val" ? 0 : N) + b - 1;
  const i0 = D.inicio + off * H;
  return {i0, idx: [...Array(H).keys()].map(j => i0 + j), p: [...Array(H).keys()].map(j => off * H + j)};
}
function errores(b, cual) { const B = bloque(b); return B.p.map((p, j) => D[cual][p] - y[B.idx[j]]); }

function dibujar() {
  const B = bloque(k), finAnio = D.inicio + ((anio === "val" ? 1 : 2) * N) * H;
  const color = anio === "val" ? col.val : col.pru;
  const tr = [
    {x: fechas.slice(0, B.i0), y: y.slice(0, B.i0), name: "Entrenamiento (lo que ve el modelo)", line: {color: col.ent, width: 1.6}},
    {x: fechas.slice(B.i0 + H - 1, finAnio), y: y.slice(B.i0 + H - 1, finAnio), name: "Futuro aún no observado", line: {color: "#c8c8c8", width: 1.4, dash: "dot"}},
    {x: B.idx.map(i => fechas[i]), y: B.idx.map(i => y[i]), name: "Real del bloque", mode: "lines+markers", line: {color: "#191919", width: 2.5}, marker: {size: 8}},
    {x: B.idx.map(i => fechas[i]), y: B.p.map(p => D.ets[p]), name: "Pronóstico ETS(A,N,A)", mode: "lines+markers", line: {color: col.ets, width: 2.5}, marker: {size: 8}},
    {x: B.idx.map(i => fechas[i]), y: B.p.map(p => D.ingenuo[p]), name: "Ingenuo (repite la última semana)", mode: "lines", line: {color: col.ing, width: 2, dash: "dash"}},
  ];
  const x0 = completo ? fechas[0] : fechas[Math.max(0, B.i0 - 104)];
  const lay = {margin: {l: 50, r: 10, t: 10, b: 40}, font: {family: "Inter, system-ui, sans-serif", size: 12},
    yaxis: {title: "tmax (°C)", range: [23.5, 29.6]}, xaxis: {range: [x0, fechas[finAnio - 1]]},
    legend: {orientation: "h", y: -0.15}, plot_bgcolor: "#fff", paper_bgcolor: "#fff", hovermode: "x unified",
    shapes: [{type: "rect", xref: "x", yref: "paper", x0: fechas[B.i0], x1: fechas[B.i0 + H - 1], y0: 0, y1: 1, fillcolor: color, opacity: 0.18, line: {width: 0}},
             {type: "line", xref: "x", yref: "paper", x0: fechas[B.i0 - 1], x1: fechas[B.i0 - 1], y0: 0, y1: 1, line: {color: "#191919", width: 1.5, dash: "dot"}}],
    annotations: [{x: fechas[B.i0 - 1], y: 1, yref: "paper", text: "origen " + k, showarrow: false, yshift: 8, font: {size: 11}}]};
  Plotly.react("graf", tr, lay, {displayModeBar: false, responsive: true});

  // Tira de bloques
  document.getElementById("bloques").innerHTML = [...Array(N).keys()].map(j => {
    const b = j + 1, gana = rmse(errores(b, "ets")) < rmse(errores(b, "ingenuo"));
    const cls = (b < k ? "hecho" : "") + (b === k ? " actual hecho" : "");
    const bg = b <= k ? (gana ? "#2b8a3e" : "#495057") : "";
    return `<div class="${cls}" style="background:${bg}" title="Bloque ${b}: ${fmt(fechas[bloque(b).i0])}" onclick="ir(${b})">${b}</div>`;
  }).join("");

  // Texto del paso
  const eE = errores(k, "ets"), eI = errores(k, "ingenuo");
  document.getElementById("texto").innerHTML = `
    <div style="font-size:13px;color:var(--sub)">Origen ${k} de 13 · año de ${anio === "val" ? "validación" : "prueba"}</div>
    <p><span class="num-paso">1</span><b>Entrenar</b> con las <b>${B.i0} semanas</b> anteriores (${fmt(fechas[0])} → ${fmt(fechas[B.i0 - 1])}).</p>
    <p><span class="num-paso">2</span><b>Pronosticar</b> las 4 semanas siguientes (${fmt(fechas[B.i0])} → ${fmt(fechas[B.i0 + H - 1])}), sin ver sus valores.</p>
    <p><span class="num-paso">3</span><b>Comparar</b> con lo real: RMSE del bloque <b style="color:${col.ets}">ETS ${rmse(eE).toFixed(2)}</b> · <b style="color:${col.ing}">ingenuo ${rmse(eI).toFixed(2)}</b> °C.</p>
    <p><span class="num-paso">4</span><b>Avanzar</b> 4 semanas: ${k < N ? `el bloque ${k} pasa a ser parte del entrenamiento del origen ${k + 1}.` : "fin del año: ya hay 52 pronósticos para calcular las métricas."}</p>`;

  // RMSE acumulado
  const acE = [], acI = [];
  for (let b = 1; b <= k; b++) { acE.push(...errores(b, "ets")); acI.push(...errores(b, "ingenuo")); }
  const rE = rmse(acE), rI = rmse(acI), mx = Math.max(rE, rI, 1);
  document.getElementById("metr").innerHTML = [["ETS(A,N,A)", rE, col.ets], ["Ingenuo", rI, col.ing]].map(([n, v, c]) =>
    `<span>${n}</span><div class="barra" style="--c:${c};width:${v / mx * 100}%"></div><span class="num">${v.toFixed(3)}</span>`).join("");
  document.getElementById("nota").innerHTML = k === N
    ? `<b>Resultado final del año (${4 * N} semanas):</b> ETS ${rE.toFixed(3)} vs. ingenuo ${rI.toFixed(3)} °C (${((1 - rE / rI) * 100).toFixed(0)} % menos error).`
    : `Con ${4 * k} de 52 semanas evaluadas. Avanza hasta el bloque 13 para ver el resultado del año.`;
  document.getElementById("orig").value = k;
}
function ir(b) { k = b; dibujar(); }
document.getElementById("orig").oninput = e => ir(+e.target.value);
document.getElementById("bVal").onclick = () => { anio = "val"; bVal.classList.add("on"); bPru.classList.remove("on"); ir(1); };
document.getElementById("bPru").onclick = () => { anio = "pru"; bPru.classList.add("on"); bVal.classList.remove("on"); ir(1); };
document.getElementById("zoom").onclick = e => { completo = !completo; e.target.textContent = completo ? "Acercar al último año" : "Ver toda la historia"; dibujar(); };
document.getElementById("play").onclick = e => {
  if (timer) { clearInterval(timer); timer = null; e.target.textContent = "▶ Reproducir"; return; }
  if (k === N) k = 0;
  e.target.textContent = "⏸ Pausar";
  timer = setInterval(() => { if (k >= N) { clearInterval(timer); timer = null; e.target.textContent = "▶ Reproducir"; return; } ir(k + 1); }, 1100);
};
dibujar();
</script></body></html>"""

Path("protocolo_evaluacion.html").write_text(HTML.replace("__DATOS__", json.dumps(datos)), encoding="utf-8")
print("protocolo_evaluacion.html generado")
