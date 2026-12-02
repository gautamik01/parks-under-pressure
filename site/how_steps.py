"""How it works: the method as a recipe in three acts (Define, Measure, Test) plus a side branch (Acadia, the toolkit).
Left: the flowchart, which keeps a one-line summary of every step already seen.
Right: Question / What we did / Result, then a diagram that plays once on arrival (replay with ↺),
with a strip underneath showing which years the step uses. Nothing advances by itself.
Run from how-it-works.qmd. Every number comes from the study's own data files."""
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import norm
from IPython.display import HTML
from park_figures import WEB, FT, REACH_DAYS

RIM = "Rim (coolest pixel)"


def _paths(gdf, bounds, w, h, pad=10):
    """Shapes → SVG path strings that fit a w × h box."""
    x0, y0, x1, y1 = bounds
    k = min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0))
    ox, oy = (w - (x1 - x0) * k) / 2, (h - (y1 - y0) * k) / 2
    def one(geom):
        out = []
        for poly in getattr(geom, "geoms", [geom]):
            for ring in [poly.exterior, *poly.interiors]:
                out.append("M" + "L".join(f"{ox + (x - x0) * k:.1f},{h - oy - (y - y0) * k:.1f}" for x, y in ring.coords) + "Z")
        return "".join(out)
    return [one(g) for g in gdf.geometry]


def _data():
    d = {}
    # Collect: Grand Canyon's real cells and outline
    parks = gpd.read_file(WEB / "parks.geojson").set_index("UNIT_CODE").to_crs("EPSG:5070")
    px = gpd.read_file(WEB / "pixels.geojson").to_crs("EPSG:5070")
    cells = px[px["park"] == "GRCA"]
    outline = parks.loc[["GRCA"]].simplify(150)
    bounds = pd.concat([outline, cells.geometry]).total_bounds
    d["cells"] = _paths(cells, bounds, 600, 300)
    d["outline"] = _paths(outline.to_frame("geometry"), bounds, 600, 300)[0]

    # Normal to Sen's slope: one real cell on the Grand Canyon rim, every summer day 1981-2025
    c = pd.read_csv(WEB / "card1_daily_highs.csv", parse_dates=["date"])
    c = c[c["location"] == RIM].assign(year=lambda t: t["date"].dt.year)
    normal = c[c["year"] <= 2005]
    lo, hi = int(np.floor(normal["tmax_f"].min())), int(np.ceil(normal["tmax_f"].max()))
    d["hist"] = np.histogram(normal["tmax_f"], bins=range(lo, hi + 1))[0].tolist()
    d["lo"], d["cut"] = lo, float(c["cutoff_f"].iloc[0])
    yearly = c.groupby("year")["extreme"].sum().astype(int)
    x = yearly.values.astype(float)
    d["counts"], d["normal"] = yearly.values.tolist(), round(float(yearly.loc[1981:2005].mean()), 2)
    n = len(x)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    ups, downs = sum(x[j] > x[i] for i, j in pairs), sum(x[j] < x[i] for i, j in pairs)
    _, t = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(k * (k - 1) * (2 * k + 5) for k in t)) / 18
    s = ups - downs
    d["mk"] = {"pairs": len(pairs), "ups": int(ups), "downs": int(downs),
               "p": float(2 * (1 - norm.cdf(abs((s - np.sign(s)) / np.sqrt(var))))),
               "sen": float(np.median([(x[j] - x[i]) / (j - i) for i, j in pairs]))}

    # Every cell + FDR: the Smokies' real counts
    f = pd.read_csv(WEB / "card4_fdr.csv").set_index("park").loc["Great Smoky Mountains"]
    d["fdr"] = {"n": int(f["pixels"]), "exp": int(f["expected by chance (5%)"]),
                "before": int(f["significant before FDR"]), "after": int(f["significant after FDR"])}

    # Hotspots + KMeans: every Grand Canyon cell
    g = px[px["park"] == "GRCA"]
    d["pts"] = {"ft": (g["elevation"] * FT).round().astype(int).tolist(), "xn": g["xn_2021_25"].round(2).fillna(0).tolist(),
                "hot": (g["hotspot_name"] == "Severe & worsening").tolist(), "top": (g["type_name"] == "Highest pressure").tolist()}

    # Acadia: flood levels (ft, NAVD88) and days a year minor-flood land is under water
    d["levels"] = [["High tide", 5.43], ["Minor flood", 7.52], ["Moderate flood", 8.39], ["Major flood", 9.72]]
    d["days"] = {"minor": REACH_DAYS[3]}
    return d


# act, number, title, method, summary line, question, what we did, result, timeline mode
STEPS = [
    ("A · Define", "01", "Collect", "Daily data", "Daily data, 4 km cells, 1981-2025",
     "What goes in?",
     "Daily weather from <b>gridMET</b> for every <b>4 km cell</b> of each park, every day from <b>1981 to 2025</b>. "
     "Same recipe for every park, each with its own hazard and season: heat (Jun-Aug), monsoon rain (Jul-Sep), fire danger (May-Oct), rain (all year).",
     "848 cells across four parks. Grand Canyon, shown here, has 405.", "all"),
    ("A · Define", "02", "Set a local normal", "95th percentile", "Each cell's own cutoff, from 1981-2005",
     "What counts as extreme here?",
     "For each cell, rank all its days from the <b>normal period, 1981-2005</b>. The value where the <b>top 5%</b> begins "
     "(the <b>95th percentile</b>) becomes that cell's <b>cutoff</b>. Any day above it, in any year, is an <b>extreme day</b>.",
     "Rim cell: cutoff 82.0°F. 120 of its 2,300 normal-period summer days (5.2%) were above it.", "normal"),
    ("B · Measure", "03", "Count", "Extreme days per year", "Extreme days counted every year",
     "How many extreme days each year?",
     "Count the days above the cutoff, <b>year by year, 1981-2025</b>. The 1981-2005 average is the cell's <b>normal</b>: "
     "by design, about 5% of the season.",
     "Rim cell normal: 4.8 extreme days a summer.", "all"),
    ("B · Measure", "04", "Compare", "Times normal", "Each 5-year window ÷ normal",
     "How much more often now?",
     "Split the study period into <b>four 5-year windows</b>: <b>2006-10, 2011-15, 2016-20, 2021-25</b>. "
     "Divide each window's average count by the normal. This is <b>times normal</b>: 1× means no change, 2× means twice as often.",
     "Rim cell: 0.83× · 0.75× · 2.88× · 2.75× across the four windows.", "windows"),
    ("C · Test", "05", "Is the rise real?", "Mann-Kendall test", "Mann-Kendall: real or chance?",
     "Is the rise real, or just noisy years?",
     "The <b>Mann-Kendall test</b> uses <b>all 45 years</b>. It compares every year with every later year (<b>990 pairs</b>). "
     "If later years are higher far more often than chance allows (<b>p below 0.05</b>), the rise is real.",
     "Rim cell: later year higher in 658 pairs, lower in 253. p = 0.00007, so the rise is real.", "all"),
    ("C · Test", "06", "How fast?", "Sen's slope", "Sen's slope: extra days per decade",
     "How fast is it rising?",
     "<b>Sen's slope</b> takes the slope between every pair of years and keeps the <b>middle one</b> (the median), "
     "so a single freak year cannot pull it. It measures <b>how often</b>, not how hot or how long.",
     "Rim cell: +2.2 extreme days per decade.", "all"),
    ("C · Test", "07", "Every cell, then rule out luck", "False discovery rate", "One test per cell; lucky passes removed",
     "Can we trust hundreds of tests at once?",
     "Steps 5-6 ran for <b>every cell</b>: 405 in Grand Canyon, 52 in Zion, 218 in Yosemite, 173 in the Smokies. "
     "At the 5% bar, about <b>1 test in 20 passes by luck</b> even if nothing changed. The <b>false discovery rate</b> correction "
     "(<b>Benjamini-Hochberg</b>) raises the bar to match how many tests were run, so those lucky passes drop out.",
     "Smokies: 112 of 173 cells passed, about 9 could be luck, 99 remain. "
     "Grand Canyon 385 → 384 · Yosemite 218 → 218 · Zion 0.", "all"),
    ("C · Test", "08", "Where is it strongest?", "Hotspots + KMeans", "Hotspots + KMeans: where",
     "Where does the pressure gather?",
     "A <b>hotspot</b> is a cell at least <b>2× normal in 2021-25</b> (step 4) <b>and</b> rising (step 7). "
     "<b>KMeans</b> then groups each park's cells by times normal, rise and elevation into <b>three zones</b>; "
     "the strongest is the <b>highest-pressure zone</b>, outlined in red on every park map.",
     "Grand Canyon: 77.5% of cells are hotspots. Highest-pressure zone: about 6,600 ft, 22% of the park.", "last"),
    ("Side branch", "09", "Acadia, by the sea", "Tide gauge + bathtub", "Tide gauge + bathtub",
     "What about the coast?",
     "Acadia has no climate grid, so it uses <b>one tide gauge</b> at Bar Harbor. Count the days the water passes NOAA's "
     "<b>minor flood level</b> each year and test the rise with <b>Kendall's tau</b> and <b>Theil-Sen</b> (the same ideas as steps 5-6). "
     "A <b>bathtub</b> model marks the land between high tide and each flood level.",
     "+2.2 flood days per decade (p < 0.0001). Minor-flood land: under water about 3 days a year in 1981-2005, about 12 in 2021-25.", "acad"),
    ("Side branch", "10", "The toolkit", "requirements.txt", "23 Python packages, one install file",
     "What was this built with?",
     "Everything runs in <b>Python 3.11</b>. Three notebooks <b>collect</b> and <b>analyze</b> the data, the site's Python files draw "
     "the <b>maps and charts</b>, and <b>Quarto</b> turns them into this website on <b>GitHub Pages</b>. "
     "One line installs it all: <b>pip install -r requirements.txt</b>.",
     "23 packages in requirements.txt. Each one is listed below with what it did and the functions it was used for.", "kit"),
]

# The toolkit: package, what it did, functions used (every package in requirements.txt appears once)
TOOLKIT = [
    ("Data collection", "#0E8FA3", [
        ("earthengine-api", "gridMET climate and 3DEP elevation",
         ["ee.Initialize", "ee.ImageCollection", "ee.Filter.calendarRange", "ee.Reducer.percentile", "reduceRegion"]),
        ("geemap", "data in and out of Earth Engine", ["gdf_to_ee", "ee_export_image"]),
        ("requests", "NOAA tide-gauge API", ["requests.get"]),
        ("osmnx", "OpenStreetMap peaks, lakes, rivers", ["features_from_polygon"]),
        ("geopandas", "park and state boundaries", ["read_file", "to_file", "to_crs"]),
        ("rioxarray", "exported rasters", ["open_rasterio"]),
    ]),
    ("Analysis", "#E4572E", [
        ("pandas", "tables of yearly counts", ["read_csv", "DataFrame", "groupby", "concat"]),
        ("xarray", "cell-by-year grids", ["Dataset", "load_dataset", "concat", "where"]),
        ("numpy", "arrays and math", ["array", "where", "interp"]),
        ("pymannkendall", "Mann-Kendall test, Sen's slope", ["original_test"]),
        ("scipy", "false discovery rate, Acadia trend", ["false_discovery_control", "kendalltau", "theilslopes"]),
        ("scikit-learn", "highest-pressure zones", ["StandardScaler", "KMeans", "silhouette_score"]),
    ]),
    ("Maps and charts", "#1d1d1b", [
        ("folium", "interactive park maps", ["Map", "TileLayer", "GeoJson", "CircleMarker", "Marker", "PolyLine"]),
        ("branca + jinja2", "custom map controls", ["MacroElement", "Element", "Template"]),
        ("plotly", "timeline and window charts", ["go.Figure", "go.Scatter", "go.Bar"]),
        ("matplotlib", "key maps, notebook figures", ["Figure", "savefig", "subplots"]),
        ("contourpy", "contour lines (with scipy)", ["contour_generator", "gaussian_filter"]),
        ("shapely + pyproj + rasterio", "section lines, flood shapes", ["LineString", "Geod", "features.shapes"]),
    ]),
]

CSS = """
<style>
  #quarto-header, #title-block-header, .nav-footer { display: none !important; }
  html, body { overflow: hidden; }
  #hw { position: fixed; inset: 0; background: #f5f4f0; font-family: Inter, sans-serif; color: #1d1d1b; z-index: 10;
        display: grid; grid-template-columns: 300px 1fr; gap: 18px; padding: 22px; box-sizing: border-box; }
  #hw a { color: #1d1d1b; }
  .card { background: #fff; border: 1px solid #e8e6e0; border-radius: 14px; }
  .flow { padding: 22px 22px; overflow-y: auto; }
  .flow .home { font-size: 12px; color: #8b8a85; text-decoration: none; }
  .flow h1 { font-size: 24px; font-weight: 650; letter-spacing: -.025em; margin: 10px 0 12px; }
  .act { font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: #a3a19b; margin: 14px 0 8px; }
  .act.branch { border-top: 1px dashed #d6d4cd; padding-top: 14px; }
  .node { display: grid; grid-template-columns: 22px 1fr; column-gap: 11px; cursor: pointer; position: relative; padding-bottom: 12px; }
  .node::after { content: ''; position: absolute; left: 10.5px; top: 22px; bottom: 0; width: 1px; background: #e4e2dc; }
  .node.last::after { display: none; }
  .node .dot { width: 22px; height: 22px; border-radius: 50%; border: 1px solid #c9c7c0; background: #fff; color: #8b8a85; display: flex;
               align-items: center; justify-content: center; font-size: 9px; font-weight: 600; position: relative; z-index: 1; transition: all .25s; }
  .node .t { font-size: 13px; font-weight: 500; color: #6b6a66; line-height: 1.25; padding-top: 3px; transition: color .25s; }
  .node .sum { font-size: 11.5px; color: #8b8a85; margin-top: 3px; line-height: 1.4; display: none; }
  .node:hover .t { color: #1d1d1b; }
  .node.done .dot { background: #efeee9; border-color: #efeee9; color: #4a4a46; }
  .node.done .t { color: #1d1d1b; }
  .node.done .sum, .node.on .sum { display: block; }
  .node.on .dot { background: #E4572E; border-color: #E4572E; color: #fff; box-shadow: 0 0 0 5px rgba(228,87,46,.12); }
  .node.on .t { color: #1d1d1b; font-weight: 650; }
  .right { display: grid; grid-template-rows: auto 1fr auto; gap: 14px; min-height: 0; }
  .head { padding: 22px 30px 22px; }
  .head .kick { font-size: 11px; font-weight: 600; color: #a3a19b; letter-spacing: .1em; text-transform: uppercase; }
  .head .kick b { color: #E4572E; font-weight: 650; }
  .head h2 { font-size: 30px; font-weight: 650; letter-spacing: -.03em; line-height: 1.05; margin: 6px 0 16px; border: none; padding: 0; }
  .rows { display: grid; grid-template-columns: 104px 1fr; row-gap: 10px; column-gap: 16px; font-size: 14.5px; line-height: 1.6; }
  .rows .k { font-size: 10px; letter-spacing: .13em; text-transform: uppercase; color: #a3a19b; padding-top: 5px; }
  .rows .v { color: #4a4a46; max-width: 920px; }
  .rows .v b { color: #1d1d1b; font-weight: 600; }
  .rows .res { color: #1d1d1b; font-weight: 500; background: #fbf0eb; border-radius: 8px; padding: 6px 12px; justify-self: start; }
  .viz { padding: 16px 26px 16px; display: flex; flex-direction: column; min-height: 0; position: relative; }
  #svg { flex: 1; min-height: 0; width: 100%; }
  .replay { position: absolute; top: 14px; right: 16px; border: 1px solid #e0ded7; border-radius: 999px; background: #fff; color: #6b6a66;
            padding: 5px 12px; font: 500 12px Inter, sans-serif; cursor: pointer; transition: all .2s; z-index: 2; }
  .replay:hover { border-color: #1d1d1b; color: #1d1d1b; }
  .tl { display: grid; grid-template-columns: 190px 1fr; align-items: center; column-gap: 16px; border-top: 1px solid #efeee9; padding-top: 14px; margin-top: 8px; }
  .tl .cap { font-size: 11.5px; color: #8b8a85; line-height: 1.35; }
  .tl .cap b { display: block; font-size: 10px; letter-spacing: .13em; text-transform: uppercase; color: #a3a19b; font-weight: 500; margin-bottom: 2px; }
  .bar { display: flex; gap: 4px; }
  .pd { height: 28px; border-radius: 7px; display: flex; align-items: center; justify-content: center; font-size: 11.5px; font-weight: 500;
        white-space: nowrap; overflow: hidden; background: #f4f3ef; color: #b9b7b0; transition: background .35s, color .35s; }
  .pd.n.on { background: #e6e4de; color: #4a4a46; }
  .pd.w.on { background: #f8dccf; color: #9c4426; }
  .pd.now { background: #E4572E; color: #fff; }
  .pd.sea { background: #dcEFF1; color: #0b6b79; }
  #kit { display: none; flex: 1; min-height: 0; overflow-y: auto; padding: 4px 2px 0; }
  #kit .cols { display: grid; grid-template-columns: repeat(3, 1fr); gap: 26px; }
  #kit .ch { font-size: 10.5px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: #6b6a66;
             padding-bottom: 8px; margin-bottom: 2px; border-bottom: 1.5px solid var(--c); }
  #kit .pk { padding: 9px 0; border-bottom: 1px solid #f0efea; opacity: 0; transform: translateY(6px); }
  #kit.play .pk { animation: kin .45s ease forwards; animation-delay: calc(var(--i) * 60ms); }
  @keyframes kin { to { opacity: 1; transform: none; } }
  #kit .pk b { font-size: 13.5px; font-weight: 600; color: #1d1d1b; }
  #kit .pk span { font-size: 11.5px; color: #8b8a85; margin-left: 6px; }
  #kit .fn { margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px; }
  #kit code { font: 500 11px/1 ui-monospace, Menlo, Consolas, monospace; background: #f4f3ef !important; color: #4a4a46 !important;
              padding: 4px 6px; border-radius: 5px; }
  #kit .foot { margin-top: 14px; font-size: 11.5px; color: #8b8a85; line-height: 2; }
  .nav { display: flex; align-items: center; gap: 12px; }
  .nav button { border: 1px solid #dcdad3; border-radius: 999px; background: #fff; color: #1d1d1b; padding: 9px 18px; cursor: pointer;
                font: 500 13px Inter, sans-serif; transition: all .2s; }
  .nav button:hover { border-color: #1d1d1b; }
  .nav button.dark { background: #1d1d1b; border-color: #1d1d1b; color: #fff; margin-left: auto; }
  .nav button.dark:hover { background: #E4572E; border-color: #E4572E; }
  .nav .hint { font-size: 11.5px; color: #a3a19b; }
</style>
"""

JS = r"""
<script>
var D = __DATA__, STEPS = __STEPS__;
var HEAT = '#E4572E', SOFT = '#f2b39c', PALE = '#f9e3da', WATER = '#0E8FA3', RISE = '#C8102E', INK = '#1d1d1b', GREY = '#dcdad4', LG = '#f0efea';
var NS = 'http://www.w3.org/2000/svg', svg = document.getElementById('svg');
var DUR = 3600, cur = 0, t0 = 0, raf = null;
function mk(tag, a, parent) { var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]); (parent || svg).appendChild(e); return e; }
function tx(x, y, s, a, parent) { var e = mk('text', Object.assign({x: x, y: y, 'font-size': 13, fill: '#6b6a66', 'font-family': 'Inter, sans-serif'}, a || {}), parent); e.textContent = s; return e; }
function clamp(v) { return Math.max(0, Math.min(1, v)); }
function ease(v) { v = clamp(v); return v < .5 ? 2 * v * v : 1 - Math.pow(-2 * v + 2, 2) / 2; }
function seg(p, a, b) { return clamp((p - a) / (b - a)); }
var X0 = 60, X1 = 900, Y0 = 330, Y1 = 40, N = D.counts.length;
function yx(i) { return X0 + (i + .5) * (X1 - X0) / N; }
function cy(v, mx) { return Y0 - (Y0 - Y1) * v / mx; }
function years() { [1981, 1990, 2000, 2010, 2020, 2025].forEach(function (y) { tx(yx(y - 1981), Y0 + 22, y, {'text-anchor': 'middle'}); });
                   mk('line', {x1: X0, x2: X1, y1: Y0, y2: Y0, stroke: INK}); }
var WINS = [[2006, '2006-10'], [2011, '2011-15'], [2016, '2016-20'], [2021, '2021-25']];
function winAvg(w0) { var s = 0; for (var y = w0; y <= w0 + 4; y++) s += D.counts[y - 1981]; return s / 5; }

// ---------- The timeline under the diagram: which years does this step use? ----------
var CAP = {all: 'All 45 years, 1981-2025', normal: 'Normal period only, 1981-2005', windows: 'Normal period vs each 5-year window',
           last: 'Normal period vs 2021-25, plus the 45-year trend', acad: 'Bar Harbor tide gauge, 1981-2025'};
function timeline(mode, p) {
  if (mode === 'kit') return;
  var pd = document.querySelectorAll('.pd'), winOn = mode === 'windows' ? Math.min(3, Math.floor(seg(p, .1, .9) * 4)) : -1;
  document.getElementById('cap').innerHTML = '<b>Years used</b>' + CAP[mode];
  pd.forEach(function (el, i) {
    var w = i - 1, on = mode === 'all' || mode === 'acad';
    if (mode === 'windows') on = i === 0 || w <= winOn;
    if (mode === 'last') on = i === 0 || i === 4;
    if (mode === 'normal') on = i === 0;
    el.className = 'pd ' + (i ? 'w' : 'n') + (mode === 'acad' ? ' sea' : (on ? ' on' : '')) + (mode === 'windows' && w === winOn ? ' now' : '');
  });
}

var DRAW = [
  // 01 Collect: the cells fill in
  function (p) {
    var g = mk('g', {transform: 'translate(160,10)'}), n = D.cells.length, k = Math.floor(ease(seg(p, 0, .9)) * n);
    D.cells.forEach(function (d, i) { mk('path', {d: d, fill: i < k ? '#f3c9b6' : 'none', stroke: i < k ? '#fff' : 'none'}, g); });
    mk('path', {d: D.outline, fill: 'none', stroke: INK, 'stroke-width': 1}, g);
    tx(160, 330, 'Grand Canyon · ' + k + ' of ' + n + ' cells · one value per cell per day', {fill: INK, 'font-weight': 600});
  },
  // 02 Local normal: histogram of the rim cell's normal-period days, then the cutoff
  function (p) {
    var h = D.hist, mx = Math.max.apply(null, h), bw = (X1 - X0) / h.length, grow = ease(seg(p, 0, .5)), cutIn = ease(seg(p, .5, .75)), hot = p > .75;
    h.forEach(function (v, i) { var t = D.lo + i, top = t + 1 > D.cut, hh = (Y0 - Y1) * v / mx * grow;
      mk('rect', {rx: 1.5, x: X0 + i * bw + .5, y: Y0 - hh, width: bw - 1, height: hh, fill: top && hot ? HEAT : GREY}); });
    mk('line', {x1: X0, x2: X1, y1: Y0, y2: Y0, stroke: INK});
    tx(X0, Y0 + 22, D.lo + '°F'); tx(X1, Y0 + 22, (D.lo + h.length) + '°F', {'text-anchor': 'end'});
    tx((X0 + X1) / 2, Y0 + 22, 'daily high of each summer day, rim cell, 1981-2005 →', {'text-anchor': 'middle'});
    if (cutIn > 0) { var cx = X0 + (D.cut - D.lo) * bw;
      mk('line', {x1: cx, x2: cx, y1: Y1 - 10, y2: Y1 - 10 + (Y0 - Y1 + 14) * cutIn, stroke: INK, 'stroke-width': 2, 'stroke-dasharray': '6 5'});
      var halo = {stroke: '#fff', 'stroke-width': 4, 'paint-order': 'stroke'};                // white edge keeps labels readable over bars
      tx(cx - 10, Y1 + 6, 'cutoff ' + D.cut.toFixed(1) + '°F', Object.assign({'text-anchor': 'end', fill: INK, 'font-weight': 700, 'font-size': 16}, halo));
      if (hot) tx(cx - 10, Y1 + 28, 'top 5% (to the right) = extreme days', Object.assign({'text-anchor': 'end', fill: HEAT, 'font-weight': 700, 'font-size': 15}, halo)); }
  },
  // 03 Count: yearly bars, then the normal line
  function (p) {
    var c = D.counts, mx = Math.max.apply(null, c) * 1.1, bw = (X1 - X0) / N, k = Math.floor(ease(seg(p, 0, .7)) * N);
    c.forEach(function (v, i) { if (i >= k) return;
      mk('rect', {rx: 2, x: X0 + i * bw + 2, y: cy(v, mx), width: bw - 4, height: Y0 - cy(v, mx), fill: i < 25 ? GREY : SOFT}); });
    years(); tx(X0, 18, 'extreme days each summer, rim cell', {fill: INK, 'font-weight': 600});
    if (p > .75) { var ny = cy(D.normal, mx); mk('line', {x1: X0, x2: X1, y1: ny, y2: ny, stroke: INK, 'stroke-width': 1.5, 'stroke-dasharray': '5 4'});
      tx(X0 + 6, ny - 8, 'normal = 1981-2005 average = ' + D.normal.toFixed(1) + ' days a summer', {fill: INK, 'font-weight': 700}); }
  },
  // 04 Compare: each window lights up and gets its own labelled ratio
  function (p) {
    var c = D.counts, mx = Math.max.apply(null, c) * 1.25, bw = (X1 - X0) / N, on = Math.min(3, Math.floor(seg(p, .1, .9) * 4));
    c.forEach(function (v, i) { var yr = 1981 + i, wi = yr < 2006 ? -1 : Math.floor((yr - 2006) / 5);
      mk('rect', {rx: 2, x: X0 + i * bw + 2, y: cy(v, mx), width: bw - 4, height: Y0 - cy(v, mx), fill: wi < 0 ? GREY : (wi === on ? HEAT : (wi < on ? SOFT : PALE))}); });
    years();
    var ny = cy(D.normal, mx); mk('line', {x1: X0, x2: X1, y1: ny, y2: ny, stroke: INK, 'stroke-width': 1.5, 'stroke-dasharray': '5 4'});
    tx(X0 + 6, ny - 8, 'normal ' + D.normal.toFixed(1), {fill: INK, 'font-weight': 700});
    WINS.forEach(function (w, i) { if (i > on) return;
      var a = winAvg(w[0]), xm = (yx(w[0] - 1981) + yx(w[0] + 4 - 1981)) / 2;
      tx(xm, 22, (a / D.normal).toFixed(2) + '×', {'text-anchor': 'middle', fill: i === on ? HEAT : '#d07a5c', 'font-weight': 700, 'font-size': 18});
      tx(xm, 40, a.toFixed(1) + ' ÷ ' + D.normal.toFixed(1), {'text-anchor': 'middle', 'font-size': 11.5});
      tx(xm, 54, w[1], {'text-anchor': 'middle', 'font-size': 11.5, fill: INK, 'font-weight': 600}); });
  },
  // 05 Mann-Kendall: each year reaches to later years, the tally fills
  function (p) {
    var c = D.counts, mx = Math.max.apply(null, c) * 1.12, from = Math.min(N - 2, Math.floor(seg(p, 0, .7) * (N - 1)));
    years();
    for (var j = from + 1; j < N; j++) mk('line', {x1: yx(from), y1: cy(c[from], mx), x2: yx(j), y2: cy(c[j], mx),
        stroke: c[j] > c[from] ? HEAT : (c[j] < c[from] ? '#b5b3ad' : '#e4e4e0'), 'stroke-width': 1, opacity: p < 1 ? .7 : 0});
    c.forEach(function (v, i) { mk('circle', {cx: yx(i), cy: cy(v, mx), r: i === from && p < 1 ? 7 : 4.5, fill: i === from && p < 1 ? HEAT : '#4a4a46'}); });
    var f = ease(seg(p, 0, .9)), m = D.mk, bw = X1 - X0, wu = bw * m.ups / m.pairs * f, wd = bw * m.downs / m.pairs * f;
    mk('rect', {x: X0, y: 2, width: bw, height: 22, fill: '#f4f4f1'});
    mk('rect', {x: X0, y: 2, width: wu, height: 22, fill: HEAT}); mk('rect', {x: X0 + wu, y: 2, width: wd, height: 22, fill: '#b5b3ad'});
    if (f > .15) { tx(X0 + 8, 18, Math.round(m.ups * f) + ' pairs: later year higher', {fill: '#fff', 'font-weight': 700});
                   tx(X0 + wu + 8, 18, Math.round(m.downs * f) + ' lower', {fill: '#fff', 'font-weight': 700}); }
  },
  // 06 Sen's slope: the median line draws itself
  function (p) {
    var c = D.counts, mx = Math.max.apply(null, c) * 1.1, s = D.mk.sen;
    var med = c.map(function (v, i) { return v - s * i; }).sort(function (a, b) { return a - b; }), b0 = med[(N - 1) / 2 | 0];
    years();
    c.forEach(function (v, i) { mk('circle', {cx: yx(i), cy: cy(v, mx), r: 4.5, fill: '#4a4a46', opacity: .3}); });
    var f = ease(seg(p, 0, .85)), xe = (N - 1) * f;
    mk('line', {x1: yx(0), y1: cy(b0, mx), x2: yx(xe), y2: cy(b0 + s * xe, mx), stroke: HEAT, 'stroke-width': 5, 'stroke-linecap': 'round'});
    if (p > .85) tx(X1, 30, '+' + (s * 10).toFixed(1) + ' extreme days per decade', {'text-anchor': 'end', fill: HEAT, 'font-weight': 700, 'font-size': 24});
  },
  // 07 Every cell + FDR: the Smokies' cells pass, then the lucky ones drop out
  function (p) {
    var f = D.fdr, cols = 22, sz = 28, x0 = (960 - cols * sz) / 2, lit = Math.floor(ease(seg(p, 0, .45)) * f.before), drop = ease(seg(p, .6, .95));
    for (var k = 0; k < f.n; k++) {
      var x = x0 + (k % cols) * sz, y = 44 + Math.floor(k / cols) * sz, on = k < lit, lucky = k >= f.after && k < f.before;
      var gone = on && lucky && drop > 0;                                   // lucky passes fade to a dashed outline
      mk('rect', {rx: 5, x: x + 3, y: y + 3, width: sz - 6, height: sz - 6, fill: !on ? LG : (gone ? (drop > .5 ? '#fff' : PALE) : HEAT),
                  stroke: gone ? HEAT : 'none', 'stroke-width': 1.2, 'stroke-dasharray': '3 2.5'});
    }
    var msg = p < .5 ? lit + ' of ' + f.n + ' cells pass at the 5% bar' : (p < .6 ? 'about ' + f.exp + ' of these could be luck' : f.after + ' pass the stricter bar');
    tx(480, 26, msg, {'text-anchor': 'middle', fill: p < .6 ? INK : HEAT, 'font-weight': 700, 'font-size': 19});
    tx(480, 335, 'Great Smoky Mountains · one square = one cell = one Mann-Kendall test', {'text-anchor': 'middle'});
  },
  // 08 Hotspots and KMeans: every Grand Canyon cell by height and times normal
  function (p) {
    var P = D.pts, fmin = Math.min.apply(null, P.ft), fmax = Math.max.apply(null, P.ft), ymax = Math.max.apply(null, P.xn) * 1.08;
    var X = function (f) { return X0 + (f - fmin) / (fmax - fmin) * (X1 - X0); }, Y = function (v) { return Y0 - v / ymax * (Y0 - Y1); };
    var k = Math.floor(ease(seg(p, 0, .35)) * P.ft.length), phase = p < .4 ? 0 : (p < .7 ? 1 : 2);
    mk('line', {x1: X0, x2: X1, y1: Y0, y2: Y0, stroke: INK}); mk('line', {x1: X0, x2: X0, y1: Y0, y2: Y1, stroke: INK});
    mk('line', {x1: X0, x2: X1, y1: Y(2), y2: Y(2), stroke: INK, 'stroke-dasharray': '5 4', opacity: phase === 1 ? 1 : .35});
    tx(X0 - 8, Y(2) + 4, '2×', {'text-anchor': 'end', fill: INK, 'font-weight': 700});
    tx(X0, Y0 + 22, fmin.toLocaleString() + ' ft'); tx(X1, Y0 + 22, fmax.toLocaleString() + ' ft', {'text-anchor': 'end'});
    tx((X0 + X1) / 2, Y0 + 22, 'elevation →  ·  up: times normal, 2021-25  ·  one dot = one cell', {'text-anchor': 'middle'});
    P.ft.forEach(function (f, i) { if (i >= k) return;
      var col = phase === 1 ? (P.hot[i] ? RISE : '#dcdcd6') : (phase === 2 ? (P.top[i] ? RISE : '#dcdcd6') : '#b5b3ad');
      mk('circle', {cx: X(f), cy: Y(P.xn[i]), r: (phase === 2 && P.top[i]) ? 7 : 5, fill: col, stroke: '#fff', 'stroke-width': .8}); });
    if (phase === 1) tx(X1, 24, 'hotspots: above 2× and rising', {'text-anchor': 'end', fill: RISE, 'font-weight': 700, 'font-size': 19});
    if (phase === 2) tx(X1, 24, 'KMeans: the highest-pressure zone', {'text-anchor': 'end', fill: RISE, 'font-weight': 700, 'font-size': 19});
  },
  // 09 Acadia: the sea rises to the minor flood level; the days count up
  function (p) {
    var L = D.levels, y = function (ft) { return 330 - (ft - 3) * 38; };
    var w = 4.9 + 2.9 * ease(seg(p, 0, .6));
    var coast = 'M20 350 L20 ' + y(4.4) + ' C260 ' + y(4.6) + ' 420 ' + y(6) + ' 540 ' + y(7.4) + ' C660 ' + y(8.8) + ' 800 ' + y(10.4) + ' 940 ' + y(11.4) + ' L940 350 Z';
    mk('rect', {x: 20, y: y(w), width: 920, height: 350 - y(w), fill: '#cfe8ec'});
    mk('path', {d: coast, fill: '#f4f4f1', stroke: INK, 'stroke-width': 1.5});
    L.forEach(function (l) { var reached = w >= l[1];
      mk('line', {x1: 20, x2: 940, y1: y(l[1]), y2: y(l[1]), stroke: reached ? WATER : '#bdbdb7', 'stroke-dasharray': '6 4', 'stroke-width': reached ? 1.6 : 1});
      tx(28, y(l[1]) - 6, l[0] + ' · ' + l[1].toFixed(2) + ' ft', {fill: reached ? INK : '#b5b3ad', 'font-weight': reached ? 700 : 400}); });
    mk('rect', {x: 150, y: y(5.1) - 56, width: 7, height: 62, fill: INK}); tx(164, y(5.1) - 44, 'Bar Harbor gauge', {fill: INK, 'font-weight': 600});
    if (p > .65) { var f = ease(seg(p, .65, .95)), a = D.days.minor.normal, b = D.days.minor['2021-25'];
      tx(700, 30, 'minor-flood land: ' + Math.round(a + (b - a) * f) + ' days a year under water', {'text-anchor': 'end', fill: WATER, 'font-weight': 700, 'font-size': 20});
      tx(700, 52, '1981-2005 → 2021-25', {'text-anchor': 'end'}); }
  },
  // 10 The toolkit: drawn as HTML columns, not in the SVG
  function (p) {},
];

function frame(now) {
  var p = clamp((now - t0) / DUR);
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  DRAW[cur](p); timeline(STEPS[cur][8], p);
  if (p < 1) raf = requestAnimationFrame(frame); else raf = null;          // plays once, then rests on the last frame
}
function play() {
  if (raf) cancelAnimationFrame(raf); t0 = performance.now(); raf = requestAnimationFrame(frame);
  var kit = document.getElementById('kit'); kit.classList.remove('play'); void kit.offsetWidth; kit.classList.add('play');   // restart the fade-in
}
function show(i) {
  cur = Math.max(0, Math.min(STEPS.length - 1, i));
  var s = STEPS[cur];
  document.getElementById('kick').innerHTML = '<b>Step ' + s[1] + '</b> &nbsp;·&nbsp; ' + s[0] + ' &nbsp;·&nbsp; ' + s[3];
  document.getElementById('ttl').textContent = s[2];
  document.getElementById('q').innerHTML = s[5];
  document.getElementById('did').innerHTML = s[6];
  document.getElementById('res').innerHTML = s[7];
  var isKit = s[8] === 'kit';
  svg.style.display = isKit ? 'none' : '';
  document.getElementById('kit').style.display = isKit ? 'block' : 'none';
  document.querySelector('.tl').style.display = isKit ? 'none' : '';
  document.querySelector('.replay').style.display = isKit ? 'none' : '';
  document.querySelectorAll('.node').forEach(function (n, k) { n.classList.toggle('on', k === cur); n.classList.toggle('done', k < cur); });
  document.getElementById('prev').style.visibility = cur ? 'visible' : 'hidden';
  document.getElementById('next').textContent = cur < STEPS.length - 1 ? 'Next: ' + STEPS[cur + 1][2] + ' →' : 'Back to the parks →';
  play();
}
function next() { if (cur < STEPS.length - 1) show(cur + 1); else window.top.location.href = '../index.html'; }
document.addEventListener('keydown', function (e) { if (e.key === 'ArrowRight') next(); if (e.key === 'ArrowLeft') show(cur - 1); });
show(0);
</script>
"""


def steps():
    data = _data()
    nodes, act = "", None
    for i, s in enumerate(STEPS):
        if s[0] != act:
            act = s[0]
            nodes += f'<div class="act{" branch" if act == "Side branch" else ""}">{act}</div>'
        last = i == len(STEPS) - 1 or STEPS[i + 1][0] != s[0]
        nodes += (f'<div class="node{" last" if last else ""}" onclick="show({i})"><div class="dot">{s[1]}</div>'
                  f'<div><div class="t">{s[2]}</div><div class="sum">{s[4]}</div></div></div>')
    i, cols = 0, ""
    for head, color, pkgs in TOOLKIT:
        rows = ""
        for name, what, fns in pkgs:
            rows += (f'<div class="pk" style="--i:{i}"><b>{name}</b><span>{what}</span>'
                     f'<div class="fn">{"".join(f"<code>{f}</code>" for f in fns)}</div></div>')
            i += 1
        cols += f'<div style="--c:{color}"><div class="ch">{head}</div>{rows}</div>'
    kit = (f'<div id="kit"><div class="cols">{cols}</div>'
           '<div class="foot">Also installed: <code>jupyterlab</code> and <code>ipython</code> to run the notebooks · '
           'Install everything: <code>pip install -r requirements.txt</code> · Website: Quarto, hosted on GitHub Pages</div></div>')
    page = f"""
<div id="hw">
  <div class="card flow"><a class="home" href="../index.html" target="_top">← Parks Under Climate Pressure</a>
    <h1>How it works</h1>{nodes}</div>
  <div class="right">
    <div class="card head"><div class="kick" id="kick"></div><h2 id="ttl"></h2>
      <div class="rows"><div class="k">Question</div><div class="v" id="q"></div>
        <div class="k">What we did</div><div class="v" id="did"></div>
        <div class="k">Result</div><div class="v res" id="res"></div></div></div>
    <div class="card viz"><button class="replay" onclick="play()">↺ Replay</button>
      <svg id="svg" viewBox="0 0 960 350" preserveAspectRatio="xMidYMid meet"></svg>
      {kit}
      <div class="tl"><div class="cap" id="cap"></div><div class="bar">
        <div class="pd n" style="flex:25">Normal period · 1981-2005</div><div class="pd w" style="flex:5">2006-10</div>
        <div class="pd w" style="flex:5">2011-15</div><div class="pd w" style="flex:5">2016-20</div><div class="pd w" style="flex:5">2021-25</div></div></div></div>
    <div class="nav"><button id="prev" onclick="show(cur - 1)">← Back</button><span class="hint">or use ← → keys</span>
      <button class="dark" id="next" onclick="next()"></button></div>
  </div>
</div>"""
    js = JS.replace("__DATA__", json.dumps(data)).replace("__STEPS__", json.dumps(STEPS))
    head = '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">'
    return HTML(head + CSS + page + js)