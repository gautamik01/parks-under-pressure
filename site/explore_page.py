"""Explore: all five parks side by side, same scale, same controls. Run from explore.qmd."""
import json
import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from IPython.display import HTML
from park_figures import (WEB, DATA, PARKS, WINDOWS, BLOCKS, PALETTE, CLASS_LABELS, BREAKS, INK, RULE,
                          FT, REACH_DAYS, DAY_COLORS)                 # same colors and data as the park pages

ORDER = ["YOSE", "ZION", "GRCA", "GRSM", "ACAD"]                       # west → east, like the hero
TREND_BREAKS = [1, 2, 4, 8]                                            # days per decade, rising cells only
TREND_COLORS = ["#f9d9d3", "#f2a99c", "#e4675a", "#c8102e", "#7d0a1d"]
TREND_LABELS = ["0–1", "1–2", "2–4", "4–8", "8+"]
FLAT = "#e4e4e0"                                                        # no significant rise
TW, TH = 380, 250                                                       # tile drawing size (px)


def _project(gdf, bounds):
    """Turns shapes into SVG paths that fit one tile."""
    x0, y0, x1, y1 = bounds
    k = min((TW - 16) / (x1 - x0), (TH - 16) / (y1 - y0))
    ox, oy = (TW - (x1 - x0) * k) / 2, (TH - (y1 - y0) * k) / 2
    def path(geom):
        d = []
        for poly in getattr(geom, "geoms", [geom]):
            for ring in [poly.exterior, *poly.interiors]:
                d.append("M" + "L".join(f"{ox + (x - x0) * k:.1f},{TH - oy - (y - y0) * k:.1f}" for x, y in ring.coords) + "Z")
        return "".join(d)
    return [path(g) for g in gdf.geometry]


def _tiles():
    parks = gpd.read_file(WEB / "parks.geojson").set_index("UNIT_CODE").to_crs("EPSG:5070")
    px = gpd.read_file(WEB / "pixels.geojson").to_crs("EPSG:5070")
    reach = gpd.read_file(WEB / "acadia_flood_reach.geojson").to_crs("EPSG:5070")
    tiles, data = [], {}
    for code in ORDER:
        p = PARKS[code]
        outline = parks.loc[[code]].simplify(150)
        if code == "ACAD":
            cells = reach.copy()
            cells["geometry"] = cells.simplify(20)
        else:
            cells = px[px["park"] == code].copy()
        # Acadia: frame the flood land itself (the whole park makes it too small to see)
        bounds = cells.total_bounds if code == "ACAD" else pd.concat([outline, cells.geometry]).total_bounds
        paths = _project(cells, bounds)
        boundary = _project(outline.to_frame("geometry"), bounds)[0]
        shapes = "".join(f'<path d="{d}" data-i="{i}"/>' for i, d in enumerate(paths))
        tiles.append(f"""
  <div class="tile" data-code="{code}" style="--acc:{p['acc']}">
    <div class="th"><span class="n">{p['num']}</span><b>{p['name']}</b><span class="hz">{parks.loc[code, 'hazard']}</span>
      <span class="big" id="big-{code}"></span></div>
    <svg viewBox="0 0 {TW} {TH}" class="mapsvg"><g class="cells" id="cells-{code}">{shapes}</g>
      <path d="{boundary}" class="outline"/></svg>
    <div class="ro" id="ro-{code}">&nbsp;</div>
    <a class="go" href="{p['page']}" target="_top">Open the study →</a>
  </div>""")
        if code == "ACAD":
            data[code] = {"reach": cells["reach"].astype(int).tolist()}
        else:
            data[code] = {"xn": {w: [None if pd.isna(v) else round(float(v), 2) for v in cells[col]] for w, col in WINDOWS.items()},
                          "trend": [round(float(v), 2) for v in cells["trend_decade"]],
                          "sig": [bool(v) for v in cells["significant"]],
                          "top": [t == "Highest pressure" for t in cells["type_name"]],
                          "ft": [int(round(v * FT, -1)) for v in cells["elevation"]]}
    return "".join(tiles), data


def _blocks_chart():
    """All five parks, nine 5-year averages of times normal, on one chart."""
    y = pd.read_csv(DATA / "yearly_x_normal.csv", index_col=0)
    x = list(range(len(BLOCKS)))
    fig = go.Figure()
    for code in ORDER:
        p = PARKS[code]
        s = y[p["name"]]
        means = [s.loc[a:b].mean() for a, b in BLOCKS]
        fig.add_trace(go.Scatter(x=x, y=means, mode="lines+markers", name=p["name"],
                                 line=dict(color=p["acc"], width=2), marker=dict(size=5),
                                 hovertemplate=p["name"] + ": %{y:.2f}× normal<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=INK, width=1, dash="dot"))
    fig.add_vline(x=4.5, line=dict(color="#bdbdb7", width=1))
    fig.update_layout(height=250, margin=dict(l=36, r=8, t=6, b=26), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif", color=INK, size=10.5),
                      hoverlabel=dict(bgcolor="#fff", bordercolor=RULE, font=dict(family="Inter, sans-serif", color=INK)),
                      xaxis=dict(tickvals=[2, 6.5], ticktext=["1981–2005", "2006–2025"], ticks="", showgrid=False,
                                 linecolor=INK, fixedrange=True),
                      yaxis=dict(gridcolor=RULE, zeroline=False, ticksuffix="×", fixedrange=True))
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id="blocks", config={"displayModeBar": False})


CSS = """
<style>
  #quarto-header, #title-block-header, .nav-footer { display: none !important; }
  html, body { overflow: hidden; }
  #ex { position: fixed; inset: 0; background: #f2f2f0; font-family: Inter, sans-serif; color: #111; z-index: 10; }
  #ex a { color: #111; }
  #xp { position: absolute; top: 24px; left: 24px; bottom: 24px; width: 340px; box-sizing: border-box; background: #fff;
        padding: 24px 26px 18px; overflow-y: auto; display: flex; flex-direction: column;
        box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 14px 36px rgba(0,0,0,.08); }
  #xp .home { font-size: 12px; color: #7a7a7a; text-decoration: none; }
  #xp .eyebrow { margin-top: 20px; font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase; color: #8a8a8a; }
  #xp h1 { font-size: 32px; font-weight: 700; letter-spacing: -.03em; line-height: 1.02; margin: 8px 0 8px; }
  #xp .lede { font-size: 12.5px; line-height: 1.55; color: #555; margin: 0 0 18px; }
  #xp .lab { font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: #8a8a8a; margin: 14px 0 6px; }
  .seg { display: flex; border: 1px solid #111; border-radius: 6px; overflow: hidden; }
  .seg button { flex: 1; background: #fff; border: none; border-right: 1px solid #111; padding: 7px 0; cursor: pointer;
                font: 500 11.5px Inter, sans-serif; color: #111; }
  .seg button:last-child { border-right: none; }
  .seg button.on { background: #111; color: #fff; }
  .wrow { display: flex; gap: 6px; }
  .play { width: 32px; flex: none; border: 1px solid #111; border-radius: 6px; background: #fff; cursor: pointer; font-size: 10px; }
  .play.on { background: #111; color: #fff; }
  .steps { display: flex; gap: 2px; margin-top: 12px; }
  .steps div { flex: 1; text-align: center; font-size: 9.5px; color: #6a6a6a; }
  .steps i { display: block; height: 9px; margin-bottom: 4px; }
  #rank { list-style: none; padding: 0; margin: 6px 0 0; border-top: 1.5px solid #111; }
  #rank li { display: flex; align-items: baseline; gap: 10px; padding: 9px 0; border-bottom: 1px solid #ececec; font-size: 13px; cursor: pointer; }
  #rank li .v { margin-left: auto; font-weight: 700; font-size: 15px; color: var(--acc); font-variant-numeric: tabular-nums; }
  #rank li .r { font-size: 10.5px; color: #9a9a9a; width: 14px; }
  #rank li:hover b { color: var(--acc); }
  #xp .foot { margin-top: auto; padding-top: 14px; font-size: 10.5px; color: #9a9a9a; }
  #grid { position: absolute; top: 24px; left: 388px; right: 24px; bottom: 24px; display: grid; gap: 12px;
          grid-template-columns: repeat(3, minmax(0, 1fr)); grid-template-rows: repeat(2, minmax(0, 1fr)); }
  .tile { background: #fff; padding: 14px 16px 10px; display: flex; flex-direction: column; min-height: 0; position: relative;
          box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 14px 36px rgba(0,0,0,.06); transition: box-shadow .15s; }
  .tile.hl { box-shadow: 0 0 0 1.5px var(--acc), 0 14px 36px rgba(0,0,0,.08); }
  .th { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .th .n { font-size: 10.5px; font-weight: 600; color: #9a9a9a; }
  .th b { font-size: 15px; }
  .th .hz { font-size: 11.5px; font-weight: 600; color: var(--acc); }
  .th .big { margin-left: auto; font-size: 26px; font-weight: 700; letter-spacing: -.03em; color: var(--acc); }
  .mapsvg { flex: 1; min-height: 0; width: 100%; margin: 6px 0 2px; }
  .mapsvg .cells path { stroke: #fff; stroke-width: .4; cursor: crosshair; }
  .mapsvg .cells path.dim { opacity: .18; }
  .mapsvg .cells path:hover { stroke: #111; stroke-width: 1.4; }
  .mapsvg .outline { fill: none; stroke: #9a9a95; stroke-width: .7; pointer-events: none; }
  .ro { font-size: 11.5px; color: #555; min-height: 16px; }
  .ro b { color: var(--acc); font-size: 13px; }
  .go { position: absolute; right: 16px; bottom: 10px; font-size: 11.5px; font-weight: 600; text-decoration: none; }
  .go:hover { color: var(--acc) !important; }
  .chart .th b { font-size: 14px; }
</style>
"""

JS = """
<script>
var D = __DATA__, PARKS = __PARKS__, ORDER = __ORDER__, WINS = __WINS__, XN = __XN__, TR = __TR__;
var PAL = __PAL__, BR = __BR__, TB = __TB__, TC = __TC__, FLAT = '__FLAT__', RD = __RD__, DB = __DB__, DC = __DC__;
var metric = 'xn', win = '2021-25', filter = 'all', timer = null;
function step(v, br, cols) { var i = 0; while (i < br.length && v >= br[i]) i++; return cols[i]; }
function cellColor(code, i) {
  var d = D[code];
  if (code === 'ACAD') return step(RD[d.reach[i]][win], DB, DC);
  if (metric === 'trend') return d.sig[i] ? step(d.trend[i], TB, TC) : FLAT;
  var v = d.xn[win][i]; return v === null ? FLAT : step(v, BR, PAL[PARKS[code].acc]);
}
function shown(code, i) {
  if (code === 'ACAD' || filter === 'all') return true;
  return filter === 'rising' ? D[code].sig[i] : D[code].top[i];
}
function paint() {
  ORDER.forEach(function (code) {
    document.querySelectorAll('#cells-' + code + ' path').forEach(function (el) {
      var i = +el.dataset.i, c = cellColor(code, i);
      el.setAttribute('fill', c); el.classList.toggle('dim', !shown(code, i));
      if (code === 'ACAD') { el.style.stroke = c; el.style.strokeWidth = '2px'; }   // thin shoreline strips stay visible
    });
    var big = document.getElementById('big-' + code);
    if (code === 'ACAD') big.textContent = metric === 'trend' ? '+2.2 / decade' : XN[win][code].toFixed(2) + '×';
    else big.textContent = metric === 'trend' ? (TR[code].pct > 0 ? TR[code].pct.toFixed(0) + '% rising' : 'no trend') : XN[win][code].toFixed(2) + '×';
  });
  document.querySelectorAll('[data-k]').forEach(function (b) {
    var k = b.dataset.k, v = b.dataset.v;
    b.classList.toggle('on', (k === 'm' && v === metric) || (k === 'w' && v === win) || (k === 'f' && v === filter));
  });
  document.getElementById('wrow').style.opacity = metric === 'trend' ? .35 : 1;
  document.getElementById('steps-xn').style.display = metric === 'trend' ? 'none' : 'flex';
  document.getElementById('steps-tr').style.display = metric === 'trend' ? 'flex' : 'none';
  rank();
}
function rank() {
  var rows = ORDER.map(function (c) {
    var v = metric === 'trend' ? (c === 'ACAD' ? null : TR[c].pct) : XN[win][c];
    return {c: c, v: v};
  }).filter(function (r) { return r.v !== null; }).sort(function (a, b) { return b.v - a.v; });
  document.getElementById('rank').innerHTML = rows.map(function (r, i) {
    var p = PARKS[r.c];
    return '<li style="--acc:' + p.acc + '" onclick="window.top.location.href=\\'' + p.page + '\\'" onmouseenter="hl(\\'' + r.c + '\\', true)" onmouseleave="hl(\\'' + r.c + '\\', false)">' +
           '<span class="r">' + (i + 1) + '</span><b>' + p.name + '</b><span class="v">' +
           (metric === 'trend' ? r.v.toFixed(0) + '%' : r.v.toFixed(2) + '×') + '</span></li>';
  }).join('');
}
function hl(code, on) {
  var t = document.querySelector('.tile[data-code="' + code + '"]'); if (t) t.classList.toggle('hl', on);
  if (window.Plotly) {
    var i = ORDER.indexOf(code), w = ORDER.map(function (c, j) { return on ? (j === i ? 3.5 : 1.2) : 2; });
    var o = ORDER.map(function (c, j) { return on ? (j === i ? 1 : .25) : 1; });
    Plotly.restyle('blocks', {'line.width': w, 'opacity': o});
  }
}
function set(k, v) { if (k === 'm') metric = v; if (k === 'w') { stop(); win = v; } if (k === 'f') filter = v; paint(); }
function stop() { if (timer) clearInterval(timer); timer = null; document.getElementById('play').textContent = '▶'; document.getElementById('play').classList.remove('on'); }
function togglePlay() {
  if (timer) return stop();
  var keys = Object.keys(WINS);
  timer = setInterval(function () { win = keys[(keys.indexOf(win) + 1) % keys.length]; paint(); }, 1500);
  document.getElementById('play').textContent = '❚❚'; document.getElementById('play').classList.add('on');
}
function days(d) { return d < 0.05 ? 'never' : (d >= 1.5 ? Math.round(d) + ' days a year' : (Math.round(1 / d) <= 1 ? 'about 1 day a year' : '1 day every ' + Math.round(1 / d) + ' years')); }
ORDER.forEach(function (code) {
  var ro = document.getElementById('ro-' + code);
  document.querySelectorAll('#cells-' + code + ' path').forEach(function (el) {
    el.addEventListener('mouseenter', function () {
      var i = +el.dataset.i, d = D[code];
      if (code === 'ACAD') {
        var names = {3: 'Minor-flood land', 2: 'Moderate-flood land', 1: 'Major-flood land'};
        ro.innerHTML = '<b>' + days(RD[d.reach[i]][win]) + '</b> under water · ' + names[d.reach[i]].toLowerCase();
      } else {
        var v = d.xn[win][i];
        ro.innerHTML = (metric === 'trend' ? '<b>' + (d.sig[i] ? '+' + d.trend[i].toFixed(1) + ' days/decade' : 'no clear trend') + '</b>'
                                           : '<b>' + (v === null ? '–' : v.toFixed(1) + '×') + '</b> normal in ' + win) +
                       ' · ' + d.ft[i].toLocaleString() + ' ft' + (d.top[i] ? ' · highest-pressure zone' : '');
      }
    });
    el.addEventListener('mouseleave', function () { ro.innerHTML = '&nbsp;'; });
  });
  var t = document.querySelector('.tile[data-code="' + code + '"]');
  t.addEventListener('mouseenter', function () { hl(code, true); });
  t.addEventListener('mouseleave', function () { hl(code, false); });
});
paint();
</script>
"""


def explore_page():
    tiles, data = _tiles()
    xn = pd.read_csv(DATA / "x_normal_by_window.csv", index_col=0)
    tr = pd.read_csv(DATA / "trends.csv").set_index("park")
    xn_by_win = {w: {c: float(xn.loc[w, PARKS[c]["name"]]) for c in ORDER} for w in WINDOWS}
    trends = {c: {"pct": float(tr.loc[PARKS[c]["name"], "1981-2025 % sig."])} for c in ORDER if c != "ACAD"}
    xn_steps = "".join(f'<div><i style="background:{c}"></i>{l}</div>' for c, l in zip(PALETTE["#E4572E"], CLASS_LABELS))
    tr_steps = (f'<div><i style="background:{FLAT}"></i>no rise</div>' +
                "".join(f'<div><i style="background:{c}"></i>{l}</div>' for c, l in zip(TREND_COLORS, TREND_LABELS)))
    wins = "".join(f'<button data-k="w" data-v="{w}" onclick="set(\'w\', \'{w}\')">{w}</button>' for w in WINDOWS)
    panel = f"""
<div id="xp">
  <a class="home" href="../index.html" target="_top">← Parks Under Climate Pressure</a>
  <div class="eyebrow">Explore</div>
  <h1>All five parks,<br>one scale</h1>
  <p class="lede">Same colors, same windows, side by side. Hover any cell; click a park to open its study.</p>
  <div class="lab">Show</div>
  <div class="seg"><button data-k="m" data-v="xn" onclick="set('m', 'xn')">Times normal</button>
    <button data-k="m" data-v="trend" onclick="set('m', 'trend')">Rise since 1981</button></div>
  <div class="lab">Window</div>
  <div class="wrow" id="wrow"><button class="play" id="play" onclick="togglePlay()">▶</button><div class="seg" style="flex:1">{wins}</div></div>
  <div class="lab">Cells</div>
  <div class="seg"><button data-k="f" data-v="all" onclick="set('f', 'all')">All</button>
    <button data-k="f" data-v="rising" onclick="set('f', 'rising')">Rising only</button>
    <button data-k="f" data-v="top" onclick="set('f', 'top')">Highest pressure</button></div>
  <div class="steps" id="steps-xn">{xn_steps}</div>
  <div class="steps" id="steps-tr" style="display:none">{tr_steps}</div>
  <div class="lab" style="margin-top:22px">Ranking</div>
  <ul id="rank"></ul>
  <div class="foot">Heat and fire parks use the vermilion scale, water parks the cyan one, with the same steps. Acadia shows days a year the sea reaches each piece of land.</div>
</div>"""
    chart = f"""
  <div class="tile chart" style="--acc:#111">
    <div class="th"><b>Five-year averages</b><span class="hz" style="color:#7a7a7a">times normal, all parks</span></div>
    {_blocks_chart()}
  </div>"""
    js = JS
    for k, v in {"__DATA__": json.dumps(data), "__PARKS__": json.dumps({c: PARKS[c] for c in ORDER}),
                 "__ORDER__": json.dumps(ORDER), "__WINS__": json.dumps(WINDOWS), "__XN__": json.dumps(xn_by_win),
                 "__TR__": json.dumps(trends), "__PAL__": json.dumps(PALETTE), "__BR__": json.dumps(BREAKS),
                 "__TB__": json.dumps(TREND_BREAKS), "__TC__": json.dumps(TREND_COLORS), "__FLAT__": FLAT,
                 "__RD__": json.dumps(REACH_DAYS), "__DB__": json.dumps([0.05, 1, 3, 6, 10]),
                 "__DC__": json.dumps(DAY_COLORS)}.items():
        js = js.replace(k, v)
    head = (f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>'
            '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">')
    return HTML(head + CSS + f'<div id="ex">{panel}<div id="grid">{tiles}{chart}</div></div>' + js)