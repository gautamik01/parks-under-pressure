"""Park pages: a full-screen map with a floating dashboard, in the same design system as the hero."""
from pathlib import Path
import io
import base64
import json
import numpy as np
from matplotlib.figure import Figure
import pandas as pd
import geopandas as gpd
import rioxarray
import xarray as xr
import folium
from branca.element import Element, MacroElement
from jinja2 import Template
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from shapely.geometry import LineString, Point
import contourpy
from scipy.stats import theilslopes, kendalltau
from scipy.ndimage import gaussian_filter
from IPython.display import HTML

# ---------- Paths and basemap ----------
SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
DATA, WEB = ROOT / "data", ROOT / "data" / "web"
CARTO_KEY = (ROOT / "carto_key.txt").read_text().strip()
TILES = "https://basemaps.cartocdn.com/rastertiles/light_nolabels/{z}/{x}/{y}.png?key=" + CARTO_KEY
ATTR = ('&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> '
        '&copy; <a href="https://carto.com/attributions">CARTO</a>')

# ---------- Design system ----------
INK, MUTED, RULE = "#111111", "#7a7a7a", "#ececec"
HEAT, WATER = "#E4572E", "#0E8FA3"
RISE = "#C8102E"                                   # red: where it is rising / where it concentrates
LAKE, RIVER, WATER_TEXT = "#bcdde2", "#6fb2bd", "#2f7f8c"
CONTOUR = "#8c8c86"                                # contours stay quiet; the section line is the strong line
CONFIG = {"displayModeBar": False, "responsive": True}

# × normal in clear steps, so differences read as bands instead of one blob
BREAKS = [1, 1.5, 2, 3, 4, 6]
CLASS_LABELS = ["<1", "1–1.5", "1.5–2", "2–3", "3–4", "4–6", "6+"]
PALETTE = {
    HEAT:  ["#dcdcd6", "#fbe6ae", "#f6c26e", "#ef9147", "#e4572e", "#a8282c", "#5e1530"],
    WATER: ["#dcdcd6", "#d5efe9", "#9fd9d1", "#58bcc0", "#0e8fa3", "#0a5d80", "#15315a"],
}
FLOOD = {3: WATER, 2: "#6cbcc7", 1: "#bfe0e4"}     # reach codes: 3 minor (most frequent), 2 moderate, 1 major
FLOOD_NAMES = {3: "Minor-flood land", 2: "Moderate-flood land", 1: "Major-flood land"}
# Acadia: land colored by how many days a year water reaches it, so the map changes with the window
DAY_BREAKS = [0.05, 1, 3, 6, 10]
DAY_LABELS = ["Never", "<1", "1–3", "3–6", "6–10", "10+"]
DAY_COLORS = ["#e3e3de", "#d5efe9", "#9fd9d1", "#58bcc0", "#0a5d80", "#15315a"]
HAZ_DAYS = {"YOSE": "high fire-danger days", "ZION": "extreme rain days",
            "GRCA": "extreme heat days", "GRSM": "extreme rain days"}

PARKS = {   # west → east, numbered like the hero
    "YOSE": dict(num="01", name="Yosemite", region="California", acc=HEAT, page="yosemite.html"),
    "ZION": dict(num="02", name="Zion", region="Utah", acc=WATER, page="zion.html"),
    "GRCA": dict(num="03", name="Grand Canyon", region="Arizona", acc=HEAT, page="grand-canyon.html"),
    "GRSM": dict(num="04", name="Great Smoky Mountains", region="Tennessee · North Carolina", acc=WATER, page="smokies.html"),
    "ACAD": dict(num="05", name="Acadia", region="Maine", acc=WATER, page="acadia.html"),
}
ORDER = list(PARKS)
WINDOWS = {"2006-10": "xn_2006_10", "2011-15": "xn_2011_15", "2016-20": "xn_2016_20", "2021-25": "xn_2021_25"}
BLOCKS = [(a, a + 4) for a in range(1981, 2026, 5)]                  # nine 5-year blocks, 1981-2025
SHOW_CONTOURS = False                                            # contours start hidden (toggle in the legend)
FT, MI = 3.28084, 1609.344                                        # US units: heights in feet, distances in miles
CONTOUR_FT = {"GRCA": (1000, 2000), "YOSE": (1000, 2000), "ZION": (500, 1000), "GRSM": (1000, 2000)}  # (every, labeled) ft
FAMOUS = {"YOSE": ["Half Dome", "El Capitan", "Glacier Point", "Clouds Rest", "Mount Lyell"],
          "ZION": ["Angels Landing", "The Great White Throne", "Observation Point", "Horse Ranch Mountain"],
          "GRCA": ["Point Imperial", "Cape Royal", "Mather Point", "Desert View", "Toroweap Overlook"],
          "GRSM": ["Kuwohi", "Clingmans Dome", "Mount Le Conte", "Mount Guyot", "Mount Cammerer"],
          "ACAD": ["Cadillac Mountain", "Dorr Mountain", "Penobscot Mountain"]}

# ---------- Data (read once) ----------
_pixels = gpd.read_file(WEB / "pixels.geojson")
_parks  = gpd.read_file(WEB / "parks.geojson").set_index("UNIT_CODE")
_yearly = pd.read_csv(DATA / "yearly_x_normal.csv", index_col=0)
_xn     = pd.read_csv(DATA / "x_normal_by_window.csv", index_col=0)
_trends = pd.read_csv(DATA / "trends.csv").set_index("park")
_acad   = pd.read_csv(DATA / "ACAD_flood_days_clean.csv").dropna(subset=["flood_days"])

# Days a year each flood class happens at Bar Harbor (same usable years as the clean file)
_raw = pd.read_csv(DATA / "ACAD_flood_days.csv")
_raw = _raw[_raw["year"].isin(_acad["year"])]
SPANS = {"normal": (1981, 2005), "2006-10": (2006, 2010), "2011-15": (2011, 2015),
         "2016-20": (2016, 2020), "2021-25": (2021, 2025)}
REACH_DAYS = {reach: {w: round(float(_raw.loc[_raw["year"].between(a, b), col].mean()), 2) for w, (a, b) in SPANS.items()}
              for reach, col in [(3, "minCount"), (2, "modCount"), (1, "majCount")]}   # reach 3 = minor-flood land

def _day_color(d):
    return DAY_COLORS[int(np.searchsorted(DAY_BREAKS, d, side="right"))]

OUTER_CSS = """
<style>
  #quarto-header, #title-block-header, .nav-footer { display: none !important; }
  html, body { margin: 0; overflow: hidden; }
  #park { position: fixed; inset: 0; width: 100vw; height: 100vh; border: 0; z-index: 10; }
</style>
"""

PANEL_CSS = """
<style>
  .leaflet-container { background: #f2f2f0; font-family: Inter, sans-serif; }
  #panel { position: absolute; top: 24px; left: 24px; bottom: 24px; width: 360px; z-index: 1000;
           box-sizing: border-box; padding: 24px 26px 18px; background: #fff; color: #111;
           font-family: Inter, sans-serif; overflow-y: auto; display: flex; flex-direction: column;
           box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 14px 36px rgba(0,0,0,.08); }
  #panel a { color: #111; }
  #panel .home { font-size: 12px; color: #7a7a7a; text-decoration: none; }
  #panel .home:hover { color: #111; }
  #panel .eyebrow { margin-top: 20px; font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase; color: #8a8a8a; }
  #panel h1 { font-size: 34px; font-weight: 700; letter-spacing: -.03em; line-height: 1.02; margin: 8px 0 4px; }
  #panel .hz { font-size: 14px; font-weight: 600; color: __ACC__; margin: 0 0 18px; }   /* hazard in its own color */
  #panel .tabs { display: flex; gap: 22px; border-bottom: 1px solid #ececec; margin-bottom: 16px; }
  #panel .tabs button { background: none; border: none; padding: 0 0 8px; margin-bottom: -1px; cursor: pointer;
                        font: 500 12.5px Inter, sans-serif; color: #7a7a7a; border-bottom: 2px solid transparent; }
  #panel .tabs button.on { color: #111; border-bottom-color: #111; }
  #panel .wrow { display: flex; gap: 6px; margin-bottom: 18px; }
  #panel .play { width: 32px; flex: none; border: 1px solid #111; border-radius: 6px; background: #fff;
                 cursor: pointer; font-size: 10px; color: #111; padding: 0; }
  #panel .play.on { background: #111; color: #fff; }
  #panel .seg { flex: 1; display: flex; border: 1px solid #111; border-radius: 6px; overflow: hidden; }
  #panel .seg button { flex: 1; background: #fff; border: none; border-right: 1px solid #111; padding: 7px 0;
                       font: 500 11.5px Inter, sans-serif; color: #111; cursor: pointer; }
  #panel .seg button:last-child { border-right: none; }
  #panel .seg button.on { background: #111; color: #fff; }
  #panel .big { font-size: 58px; font-weight: 700; letter-spacing: -.04em; line-height: 1; color: __ACC__; }
  #panel .big small { font-size: 26px; margin-left: 2px; }
  #panel .cap { font-size: 12px; line-height: 1.5; color: #6a6a6a; margin: 8px 0 14px; }
  #panel .steps { display: flex; gap: 2px; }
  #panel .steps div { flex: 1; text-align: center; font-size: 9.5px; color: #6a6a6a; }
  #panel .steps i { display: block; height: 9px; margin-bottom: 4px; }
  #panel .steps-t { font-size: 10px; color: #8a8a8a; margin: 0 0 6px; }
  #panel .readout { font-size: 12px; line-height: 1.5; color: #333; border-top: 1px solid #ececec;
                    padding: 9px 0 0; margin: 14px 0 0; min-height: 36px; }
  #panel .readout .hint { color: #9a9a9a; }
  #panel .stat { font-size: 12.5px; line-height: 1.5; color: #333; margin: 0 0 8px; }
  #panel ul { padding-left: 16px; margin: 4px 0 0; font-size: 13px; line-height: 1.6; color: #333; }
  #panel li { margin-bottom: 10px; }
  #panel .foot { display: flex; justify-content: space-between; font-size: 12px; font-weight: 500;
                 border-top: 1.5px solid #111; margin-top: auto; padding-top: 12px; }
  #panel .foot a { text-decoration: none; }
  #tl { margin-top: 14px; }

  /* Bottom band: the section; the legend card sits to its right */
  #band { position: absolute; left: 404px; right: 288px; bottom: 24px; height: 188px; z-index: 900;
          display: flex; background: #fff; font-family: Inter, sans-serif;
          box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 14px 36px rgba(0,0,0,.08); }
  #secwrap { flex: 1; min-width: 0; overflow: hidden; padding: 12px 16px 0 10px; }
  #secwrap .t { font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: #333; margin-left: 34px; }
  /* Legend card, bottom right: key map on top, legend rows below, scale + north at the foot */
  #maplegend { position: absolute; right: 24px; bottom: 24px; width: 252px; z-index: 900; box-sizing: border-box;
               padding: 14px 16px 10px; background: #fff; font-family: Inter, sans-serif; display: flex; flex-direction: column;
               box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 14px 36px rgba(0,0,0,.08); }
  /* Key map: just the PNG, floating on the map above the legend card (no backdrop) */
  .km { position: absolute; right: 40px; width: 220px; z-index: 900; pointer-events: none; }
  #maplegend .sw { display: flex; align-items: center; gap: 10px; font-size: 11px; color: #333; margin-bottom: 7px; }
  #maplegend .sw.tog { cursor: pointer; user-select: none; }
  #maplegend .sw.tog.off { opacity: .35; }
  #maplegend .sw svg { flex: none; }
  #maplegend .ns { display: flex; align-items: flex-end; justify-content: space-between; padding-top: 6px; margin-top: auto; }
  #maplegend.withsec { height: 188px; }                 /* same height as the section strip, top and bottom aligned */
  #scalebox .leaflet-control-scale { margin: 0; }
  .leaflet-control-scale-line { border-color: #111; color: #111; font: 10px Inter, sans-serif; background: transparent; }

  /* Map labels: placed and decluttered in JavaScript */
  .leaflet-labels-pane { pointer-events: none; }
  .lab { position: absolute; left: 0; top: 0; white-space: nowrap; font-family: Inter, sans-serif;
         text-shadow: 0 0 2px #fff, 0 0 3px #fff, 0 0 4px #fff; }
  .lab.contour { font-size: 10px; font-weight: 500; color: #55554f; }
  .lab.contour.minor { font-size: 9px; color: #7d7d77; }
  .lab.peak { font-size: 11px; font-weight: 600; color: #1d1d1b; line-height: 1.2; }
  .lab.peak span { display: block; margin-left: 12px; font-weight: 400; font-size: 9.5px; color: #66665f; }
  .lab.peak b { font-size: 8.5px; margin-right: 3px; }
  .lab.water { font-size: 10.5px; font-style: italic; font-weight: 500; color: #2f7f8c; }
  .lab.zone { font-size: 11px; font-weight: 700; color: #C8102E; letter-spacing: .01em; line-height: 1.25;
              background: rgba(255,255,255,.92); padding: 3px 6px; border-left: 2px solid #C8102E; text-shadow: none; }
  .lab.zone span { display: block; font-weight: 500; font-size: 10px; }
  /* Hover: corner marks around the place, one line of text beside it */
  #hov { position: absolute; inset: 0; z-index: 950; pointer-events: none; }
  #hov svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }
  #hov .t { position: absolute; white-space: nowrap; font: 400 11.5px/1.2 Inter, sans-serif; color: #555;
            text-shadow: 0 0 2px #fff, 0 0 4px #fff, 0 0 6px #fff, 0 0 8px #fff; }
  #hov .t b { font-weight: 600; font-size: 14.5px; letter-spacing: -.02em; color: __ACC__; margin-right: 3px; }
  .ab { width: 18px; height: 18px; border-radius: 50%; background: #111; color: #fff; text-align: center;
        font: 600 10px/18px Inter, sans-serif; transform: translate(-9px, -9px); box-shadow: 0 0 0 2px #fff; }
</style>
"""

JS = """
var ACC = '__ACC__', INK = '__INK__', RISE = '__RISE__';
var M = __M__, WINS = __WINS__, XN = __XN__, PIX = __PIX__, SECC = __SECC__, TLC = __TLC__;
var CONT = __CONT__, LABELS = __LABELS__, TOGGLES = __TOGGLES__, HAZ = '__HAZ__';
var REACH = __REACH__, RC = __RC__, RD = __RD__, RNAME = {3: 'Minor-flood', 2: 'Moderate-flood', 1: 'Major-flood'};
var order = Object.keys(WINS), win = '2021-25', timer = null, BASE = null;
var hoverMk = L.circleMarker([0, 0], {radius: 7, color: INK, weight: 2.5, fillColor: '#fff', fillOpacity: 1});

L.control.zoom({position: 'topright'}).addTo(M);
var scale = L.control.scale({position: 'bottomright', metric: false, maxWidth: 110}).addTo(M);
var sb = document.getElementById('scalebox');
if (sb) sb.appendChild(scale.getContainer());
function fit() {
  M.invalidateSize();
  M.fitBounds(__BOUNDS__, {paddingTopLeft: [420, 40], paddingBottomRight: [__PADR__, __PADB__], animate: false});
  BASE = M.getZoom();
}
fit();
var km = document.querySelector('.km'), lg = document.getElementById('maplegend');   // key map sits just above the legend
if (km && lg) km.style.bottom = (24 + lg.offsetHeight + 12) + 'px';

// ---- Labels: shown by zoom level, overlapping ones hidden ----
M.createPane('labels').style.zIndex = 640;
var labs = LABELS.map(function (d) {
  var html = '<div class="lab ' + d.c + '" style="transform: translate(' + (d.a === 'l' ? '-5px' : '-50%') +
             ', -50%) rotate(' + d.r + 'deg)">' + d.h + '</div>';
  return {d: d, mk: L.marker([d.y, d.x], {interactive: false, keyboard: false, pane: 'labels',
                                         icon: L.divIcon({className: '', iconSize: [0, 0], html: html})})};
});
function declutter() {
  var z = M.getZoom(), placed = [];
  labs.forEach(function (o) {
    var d = o.d, show = z >= BASE + d.z && (CONT || d.c.indexOf('contour') !== 0);
    if (show) {
      var p = M.latLngToContainerPoint([d.y, d.x]), a = Math.abs(d.r) * Math.PI / 180;
      var bw = d.w * Math.cos(a) + d.ht * Math.sin(a), bh = d.w * Math.sin(a) + d.ht * Math.cos(a);
      var cx = d.a === 'l' ? p.x - 5 + d.w / 2 : p.x;
      var b = [cx - bw / 2 - 4, p.y - bh / 2 - 3, cx + bw / 2 + 4, p.y + bh / 2 + 3];
      for (var i = 0; i < placed.length; i++) {
        var q = placed[i];
        if (b[0] < q[2] && b[2] > q[0] && b[1] < q[3] && b[3] > q[1]) { show = false; break; }
      }
      if (show) placed.push(b);
    }
    if (show && !M.hasLayer(o.mk)) o.mk.addTo(M);
    if (!show && M.hasLayer(o.mk)) M.removeLayer(o.mk);
  });
}
M.on('zoomend', declutter);
declutter();

// ---- Legend rows that switch layers on and off ----
document.querySelectorAll('#maplegend .tog').forEach(function (row) {
  row.addEventListener('click', function () {
    var off = row.classList.toggle('off');
    (TOGGLES[row.dataset.k] || []).forEach(function (l) { off ? M.removeLayer(l) : M.addLayer(l); });
    if (row.dataset.k === 'contours') { CONT = !off; declutter(); }
  });
});

// ---- Time windows: play like a GIF; any click stops it ----
function paint() {
  if (PIX) PIX.eachLayer(function (l) { l.setStyle({fillColor: l.feature.properties['c_' + win]}); });
  if (REACH) REACH.eachLayer(function (l) { var c = RC[l.feature.properties.reach][win]; l.setStyle({fillColor: c, color: c}); });
  if (RC) document.querySelectorAll('.fsw').forEach(function (r) { r.setAttribute('fill', RC[r.dataset.r][win]); });
  document.querySelectorAll('#wins button').forEach(function (b) { b.classList.toggle('on', b.dataset.w === win); });
  document.getElementById('bigxn').textContent = XN[win].toFixed(2);
  document.getElementById('capwin').textContent = win;
  var sec = document.getElementById('secplot'), tl = document.getElementById('tlplot');
  if (window.Plotly && sec && SECC) Plotly.restyle(sec, {'marker.color': [SECC[win]]}, [0]);
  if (window.Plotly && tl && TLC) Plotly.restyle(tl, {'marker.color': [TLC[win]]}, [0]);
}
function playIcon() {
  var b = document.getElementById('play');
  b.textContent = timer ? '❚❚' : '▶'; b.classList.toggle('on', !!timer);
}
function stop() { if (timer) clearInterval(timer); timer = null; playIcon(); }
function play() {
  stop();
  timer = setInterval(function () { win = order[(order.indexOf(win) + 1) % order.length]; paint(); }, 1700);
  playIcon();
}
function togglePlay() { timer ? stop() : play(); }
function setWin(w) { stop(); win = w; paint(); }
function setTab(t) {
  document.querySelectorAll('#tabs button').forEach(function (b) { b.classList.toggle('on', b.dataset.t === t); });
  document.getElementById('t-map').style.display = t === 'map' ? 'block' : 'none';
  document.getElementById('t-find').style.display = t === 'find' ? 'block' : 'none';
}

// ---- Hover: corner marks frame the place, with one line of text beside it ----
var hov = document.getElementById('hov');
function marks(b, html) {                       // b = [left, top, right, bottom] in screen pixels
  var a = 7, p = 3, x0 = b[0] - p, y0 = b[1] - p, x1 = b[2] + p, y1 = b[3] + p;
  var right = x1 < M.getSize().x - 260, ym = (y0 + y1) / 2;
  var d = 'M' + x0 + ' ' + (y0 + a) + 'V' + y0 + 'H' + (x0 + a) + 'M' + (x1 - a) + ' ' + y0 + 'H' + x1 + 'V' + (y0 + a) +
          'M' + x1 + ' ' + (y1 - a) + 'V' + y1 + 'H' + (x1 - a) + 'M' + (x0 + a) + ' ' + y1 + 'H' + x0 + 'V' + (y1 - a);
  hov.innerHTML = '<svg><path d="' + d + '" fill="none" stroke="#111" stroke-width="1.25"/></svg>' +
    '<div class="t" style="left:' + (right ? x1 + 9 : x0 - 9) + 'px; top:' + ym + 'px; transform: translate(' +
    (right ? '0' : '-100%') + ', -50%)">' + html + '</div>';
}
function clearMarks() { hov.innerHTML = ''; }
M.on('movestart zoomstart', clearMarks);
function days(d) {
  if (d < 0.05) return 'never';
  if (d >= 1.5 || Math.round(1 / d) <= 1) { var n = Math.max(1, Math.round(d)); return n + ' day' + (n > 1 ? 's' : '') + ' a year'; }
  return '1 day every ' + Math.round(1 / d) + ' years';
}
if (PIX) {
  PIX.on('mouseover', function (e) {
    var p = e.layer.feature.properties, x = p[WINS[win]], bb = e.layer.getBounds();
    var nw = M.latLngToContainerPoint(bb.getNorthWest()), se = M.latLngToContainerPoint(bb.getSouthEast());
    marks([nw.x, nw.y, se.x, se.y], (x === null ? '<b>–</b>no data' : '<b>' + x.toFixed(1) + '×</b>normal') +
          ' · ' + Math.round(p.elevation * 3.28084).toLocaleString() + ' ft');
  });
  PIX.on('mouseout', clearMarks);
}
if (REACH) {
  REACH.on('mouseover', function (e) {
    var r = e.layer.feature.properties.reach, d = RD[r][win], c = M.latLngToContainerPoint(e.latlng);
    marks([c.x - 12, c.y - 12, c.x + 12, c.y + 12], '<b>' + days(d) + '</b>under water · ' + RNAME[r].toLowerCase() + ' land');
  });
  REACH.on('mouseout', clearMarks);
}

window.addEventListener('load', function () {
  var sec = document.getElementById('secplot'), tl = document.getElementById('tlplot');
  if (sec && window.Plotly) Plotly.Plots.resize(sec);
  if (sec && sec.on) {
    sec.on('plotly_hover', function (ev) {
      var d = ev.points[0].customdata;
      if (d) hoverMk.setLatLng([d[1], d[0]]).addTo(M);
    });
    sec.on('plotly_unhover', function () { M.removeLayer(hoverMk); });
  }
  if (tl && tl.on) tl.on('plotly_click', function (ev) {
    var i = ev.points[0].pointIndex;
    if (i >= 5) setWin(order[i - 5]);
  });
  fit();                                    // the page has its final size now: fit again, then place labels
  declutter();
  paint();
  play();
});
"""

NORTH = ('<svg width="16" height="28" viewBox="0 0 16 28"><path d="M8 0 L15 16 L8 12.5 L1 16 Z" fill="#111"/>'
         '<text x="8" y="27" font-size="9.5" font-weight="600" text-anchor="middle" '
         'font-family="Inter, sans-serif">N</text></svg>')


def _line_icon(stroke, width=1.5, dash=None, halo=False):
    """A small legend swatch drawn as a line."""
    h = '<line x1="1" y1="5" x2="27" y2="5" stroke="#fff" stroke-width="6" stroke-linecap="round"/>' if halo else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<svg width="28" height="10">{h}<line x1="1" y1="5" x2="27" y2="5" stroke="{stroke}" '
            f'stroke-width="{width}"{d} stroke-linecap="round"/></svg>')

def _box_icon(fill):
    return f'<svg width="28" height="10"><rect x="7" y="0" width="14" height="10" fill="{fill}"/></svg>'


# ---------- Helpers ----------
def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {a})"

def _class_color(v, acc):
    if pd.isna(v):
        return PALETTE[acc][0]
    return PALETTE[acc][int(np.searchsorted(BREAKS, v, side="right"))]

def _cell_colors(code, acc):
    """Each climate cell's color for every window, in clear steps of × normal."""
    px = _pixels[_pixels["park"] == code].copy()
    for w, col in WINDOWS.items():
        px[f"c_{w}"] = [_class_color(v, acc) for v in px[col]]
    return px

def _outline(geoms, color, weight, dash=None):
    """A dissolved outline with a white halo underneath, so it reads on any fill color."""
    shape = gpd.GeoSeries(geoms, crs="EPSG:4326").buffer(0.0005).union_all().buffer(-0.0005)
    g = gpd.GeoDataFrame(geometry=[shape], crs="EPSG:4326")
    group = folium.FeatureGroup()
    folium.GeoJson(g, interactive=False, style_function=lambda f: {
        "color": "#ffffff", "weight": weight + 3, "opacity": 0.95, "fill": False}).add_to(group)
    style = {"color": color, "weight": weight, "opacity": 1, "fill": False, "lineCap": "butt"}
    if dash:
        style["dashArray"] = dash
    folium.GeoJson(g, interactive=False, style_function=lambda f: style).add_to(group)
    return group, shape

def _label(lon, lat, html, cls, z, w, ht=14, rot=0.0, anchor="c"):
    """One map label: z = zoom levels in from the park view before it appears; w/ht = size in px."""
    return dict(x=round(float(lon), 5), y=round(float(lat), 5), h=html, c=cls, z=float(z),
                w=int(w), ht=int(ht), r=round(float(rot), 1), a=anchor)

def _upright(deg):
    """Keep along-line text readable (never upside down)."""
    while deg > 90:
        deg -= 180
    while deg < -90:
        deg += 180
    return deg

def _along_line_labels(line_3857, text, cls, char_w, spacing_m, z_first, z_rest, max_bend=22):
    """Candidate labels along a line, rotated to follow it; straight stretches only."""
    out, L = [], line_3857.length
    if L < spacing_m * 0.6:
        return out
    n = max(1, int(L // spacing_m))
    offsets = [(i + 0.5) * L / n for i in range(n)]
    offsets.sort(key=lambda d: abs(d - L / 2))                      # middle one first
    for k, d in enumerate(offsets):
        a, b = line_3857.interpolate(max(d - 500, 0)), line_3857.interpolate(min(d + 500, L))
        a2, b2 = line_3857.interpolate(max(d - 150, 0)), line_3857.interpolate(min(d + 150, L))
        ang1 = np.degrees(np.arctan2(b.y - a.y, b.x - a.x))
        ang2 = np.degrees(np.arctan2(b2.y - a2.y, b2.x - a2.x))
        if abs(((ang1 - ang2) + 180) % 360 - 180) > max_bend:
            continue
        pt = gpd.GeoSeries([line_3857.interpolate(d)], crs="EPSG:3857").to_crs("EPSG:4326").iloc[0]
        out.append(_label(pt.x, pt.y, text, cls, z_first if k == 0 else z_rest,
                          w=len(text) * char_w + 4, ht=12, rot=_upright(-ang2)))
    return out

def _contours_ft(code):
    """Contour lines in feet, traced from the 3DEP elevation grid (250 m)."""
    step, labeled = CONTOUR_FT[code]
    dem = rioxarray.open_rasterio(DATA / f"{code}_dem250.tif").sel(band=1, drop=True)
    raw = np.where(dem.values > -1000, dem.values * FT, np.nan)
    smooth = gaussian_filter(np.nan_to_num(raw, nan=np.nanmean(raw)), sigma=1)   # soften the 250 m stair-steps
    z = np.ma.masked_array(smooth, mask=np.isnan(raw))
    gen = contourpy.contour_generator(dem["x"].values, dem["y"].values, z, line_type="Separate")
    rows = []
    for lev in np.arange(np.ceil(z.min() / step) * step, z.max(), step):
        for xy in gen.lines(lev):
            if len(xy) > 4:
                rows.append({"elev": int(lev), "geometry": LineString(xy).simplify(0.0008)})
    c = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    c = c[c.to_crs("EPSG:5070").length > 1500]                       # drop tiny loops
    c["is_index"] = c["elev"] % labeled == 0
    return c.reset_index(drop=True)

def _contour_labels(c, code):
    """Index contours labeled first; the in-between ones appear only when zoomed in."""
    labels = []
    c3857 = c.to_crs("EPSG:3857")
    order_ = c3857.assign(L=c3857.length).sort_values(["is_index", "L"], ascending=[False, False])
    for k, (_, r) in enumerate(order_.iterrows()):
        text = f"{int(r['elev']):,} ft"
        if r["is_index"]:                                            # the 10 longest index lines label first
            labels += _along_line_labels(r.geometry, text, "contour", 6.2, 15000, 0 if k < 10 else 1, 1)
        else:
            labels += [dict(l, c="contour minor") for l in
                       _along_line_labels(r.geometry, text, "contour minor", 5.6, 15000, 2.5, 3.5)]
    return labels

def _landmark_labels(code):
    """Peaks, lakes and rivers from OpenStreetMap: famous and highest first, the rest when zoomed in."""
    f = WEB / f"landmarks_{code}.geojson"
    if not f.exists():
        return gpd.GeoDataFrame(), []
    lm = gpd.read_file(f)
    lm["ele_m"] = pd.to_numeric(lm["ele"].astype(str).str.replace(",", "").str.split(" ").str[0], errors="coerce")
    labels = []
    peaks = lm[lm["kind"] == "peak"].copy()
    peaks["famous"] = peaks["name"].isin(FAMOUS.get(code, []))
    top = peaks["ele_m"].idxmax() if peaks["ele_m"].notna().any() else None
    peaks["rank"] = [0 if fa else (1 if i == top else 3) for i, fa in zip(peaks.index, peaks["famous"])]
    for _, r in peaks.sort_values(["rank", "ele_m"], ascending=[True, False]).iterrows():
        ele = f"<span>{r['ele_m'] * FT:,.0f} ft</span>" if pd.notna(r["ele_m"]) else ""
        labels.append(_label(r.geometry.x, r.geometry.y, f"<b>▲</b>{r['name']}{ele}", "peak",
                             z=0 if r["rank"] < 3 else 1, w=len(r["name"]) * 6.4 + 16,
                             ht=26 if ele else 14, anchor="l"))
    water = lm[lm["kind"] == "water"].copy()
    if len(water):
        water["area"] = water.to_crs("EPSG:5070").area
        for k, (_, r) in enumerate(water.sort_values("area", ascending=False).iterrows()):
            if r.geometry.geom_type in ("Polygon", "MultiPolygon") and r["area"] > 2e5:
                pt = r.geometry.representative_point()
                labels.append(_label(pt.x, pt.y, r["name"], "water", z=0 if k == 0 else 1,
                                     w=len(r["name"]) * 6.0 + 4, ht=13))
    for _, r in lm[lm["kind"] == "river"].to_crs("EPSG:3857").iterrows():
        parts = list(getattr(r.geometry, "geoms", [r.geometry]))
        longest = max(parts, key=lambda g: g.length)
        labels += _along_line_labels(longest, r["name"], "water", 6.0, 15000, 1, 2, max_bend=30)
    return lm, labels

def _draw_water(m, lm):
    """Lakes and rivers as quiet line work (their names come from the label layer)."""
    if not len(lm):
        return
    water, rivers = lm[lm["kind"] == "water"], lm[lm["kind"] == "river"]
    polys = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]
    if len(polys):
        folium.GeoJson(polys[["name", "geometry"]], interactive=False, style_function=lambda f: {
            "fillColor": LAKE, "fillOpacity": 0.95, "color": RIVER, "weight": 0.6}).add_to(m)
    if len(rivers):
        folium.GeoJson(rivers[["name", "geometry"]], interactive=False, style_function=lambda f: {
            "color": RIVER, "weight": 1.4, "opacity": 0.95}).add_to(m)

def _spine_section(code, px, n=220):
    """A section along the park's spine: through the middle of its cells, end to end."""
    pts = gpd.GeoSeries(gpd.points_from_xy(px["x"], px["y"]), crs="EPSG:4326").to_crs("EPSG:5070")
    X = np.c_[pts.x, pts.y]
    c0 = X.mean(axis=0)
    axis = np.linalg.svd(X - c0, full_matrices=False)[2][0]        # the park's long direction
    t = (X - c0) @ axis
    edges = np.linspace(t.min(), t.max(), 15)
    nodes = [X[(t >= a) & (t <= b)].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])
             if ((t >= a) & (t <= b)).any()]                        # middle of the park, slice by slice
    spine = LineString(nodes)
    dist = np.linspace(0, spine.length, n)
    s = gpd.GeoDataFrame(geometry=[spine.interpolate(d) for d in dist], crs="EPSG:5070").to_crs("EPSG:4326")
    s["lon"], s["lat"], s["km"] = s.geometry.x, s.geometry.y, dist / MI    # "km" column now holds miles
    dem = rioxarray.open_rasterio(DATA / f"{code}_dem250.tif").sel(band=1, drop=True).sortby("y")
    dem = dem.where(dem > -1000)
    s["elev"] = dem.interp(x=xr.DataArray(s["lon"].values, dims="p"),
                           y=xr.DataArray(s["lat"].values, dims="p")).values
    s["elev"] = s["elev"].interpolate(limit_direction="both") * FT        # feet
    cols = ["significant"] + [f"c_{w}" for w in WINDOWS]
    j = gpd.sjoin(s, px[cols + ["geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")].reset_index(drop=True)
    j["significant"] = j["significant"].fillna(False).astype(bool)
    return j, spine

def _section_marks(code, spine, lm):
    """Peaks near the section line and rivers/lakes it crosses, as (km, name, kind)."""
    marks = []
    if not len(lm):
        return marks
    l5070 = lm.to_crs("EPSG:5070")
    peaks = l5070[l5070["kind"] == "peak"].copy()
    peaks["famous"] = peaks["name"].isin(FAMOUS.get(code, []))
    for _, r in peaks.sort_values("famous", ascending=False).iterrows():
        if spine.distance(r.geometry) < (6000 if r["famous"] else 4000):
            marks.append((spine.project(r.geometry) / MI, r["name"], "peak"))
    for _, r in l5070[l5070["kind"].isin(["river", "water"])].iterrows():
        hit = spine.intersection(r.geometry)
        if not hit.is_empty:
            pt = hit if hit.geom_type == "Point" else hit.representative_point() if hasattr(hit, "representative_point") else None
            if pt is not None:
                marks.append((spine.project(pt) / MI, r["name"], "water"))
    kept, total = [], spine.length / MI
    for km, name, kind in marks:                                    # keep them apart on the strip
        if all(abs(km - k) > total * 0.09 for k, _, _ in kept) and all(name != n for _, n, _ in kept):
            kept.append((km, name, kind))
    return kept

def _section_html(s, marks, code):
    """Profile as line work; the fill takes the map's colors; red dashes mark where it is rising."""
    secc = {w: s[f"c_{w}"].fillna("#ecece8").tolist() for w in WINDOWS}
    lo, hi = s["elev"].min(), s["elev"].max()
    base = lo - 0.18 * (hi - lo)
    strip = base + 0.05 * (hi - lo)
    cd = np.c_[s["lon"], s["lat"], s["elev"]]
    rising = np.where(s["significant"], strip, np.nan)
    fig = go.Figure([
        go.Bar(x=s["km"], y=s["elev"] - base, base=base, width=float(s["km"].iloc[1] - s["km"].iloc[0]),
               marker=dict(color=secc["2021-25"], line=dict(width=0)), customdata=cd,
               hovertemplate="%{customdata[2]:,.0f} ft · %{x:.0f} mi<extra></extra>"),
        go.Scatter(x=s["km"], y=s["elev"], mode="lines", line=dict(color=INK, width=1.3), hoverinfo="skip"),
        go.Scatter(x=s["km"], y=rising, mode="lines", line=dict(color=RISE, width=2.5, dash="4px,3px"),
                   hoverinfo="skip", connectgaps=False),
    ])
    for km, name, kind in marks:
        y = float(np.interp(km, s["km"], s["elev"]))
        if kind == "peak":
            fig.add_annotation(x=km, y=y, text=f"▲ {name}", showarrow=False, yanchor="bottom", yshift=4,
                               font=dict(size=9.5, color=INK))
        else:
            fig.add_annotation(x=km, y=y, text=f"<i>{name}</i>", showarrow=True, arrowhead=0, arrowwidth=0.8,
                               arrowcolor=WATER_TEXT, ax=0, ay=-22, font=dict(size=9.5, color=WATER_TEXT))
    for x, label, anchor in [(s["km"].iloc[0], "A", "left"), (s["km"].iloc[-1], "B", "right")]:
        fig.add_annotation(x=x, y=hi, text=f"<b>{label}</b>", showarrow=False, xanchor=anchor, yanchor="bottom",
                           yshift=10, font=dict(size=11, color=INK))
    fig.update_layout(
        height=158, margin=dict(l=44, r=6, t=8, b=22), showlegend=False, hovermode="closest", bargap=0,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=10),
        hoverlabel=dict(bgcolor="#fff", bordercolor=RULE, font=dict(family="Inter, sans-serif", color=INK)),
        xaxis=dict(showgrid=False, linecolor=INK, ticks="outside", tickcolor=INK, ticksuffix=" mi", zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False, ticksuffix=" ft", tickformat=",.0f", nticks=3, range=[base, hi + 0.32 * (hi - lo)]),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id="secplot", config=CONFIG), secc

def _timeline_html(code, acc, slope_label):
    """Nine 5-year averages (× normal) with the trend line; the selected window is highlighted."""
    y = _yearly[PARKS[code]["name"]]
    means = [y.loc[a:b].mean() for a, b in BLOCKS]
    names = [f"{a}–{str(b)[2:]}" for a, b in BLOCKS]
    x = list(range(len(BLOCKS)))
    ok = y.dropna()
    slope, intercept, _, _ = theilslopes(ok.values, ok.index.values)
    line_y = [intercept + slope * (a + b) / 2 for a, b in BLOCKS]
    tlc = {w: ["#cfcfca"] * 5 + [acc if w == other else _rgba(acc, 0.32) for other in WINDOWS] for w in WINDOWS}
    fig = go.Figure([
        go.Bar(x=x, y=means, customdata=names, marker=dict(color=tlc["2021-25"]),
               hovertemplate="%{customdata}: %{y:.2f}× normal<extra></extra>"),
        go.Scatter(x=x, y=line_y, mode="lines", line=dict(color=INK, width=1.3), hoverinfo="skip"),
    ])
    fig.add_hline(y=1, line=dict(color=INK, width=1, dash="dot"))
    fig.add_vline(x=4.5, line=dict(color="#bdbdb7", width=1))
    fig.add_annotation(x=x[-1], y=max(max(means), line_y[-1]), text=slope_label, showarrow=False, xanchor="right",
                       yanchor="bottom", yshift=6, font=dict(size=10, color=INK))
    fig.update_layout(
        height=150, margin=dict(l=28, r=4, t=18, b=24), showlegend=False, bargap=0.18,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=9.5),
        hoverlabel=dict(bgcolor="#fff", bordercolor=RULE, font=dict(family="Inter, sans-serif", color=INK)),
        xaxis=dict(showgrid=False, linecolor=INK, tickvals=[2, 6.5], ticktext=["1981–2005", "2006–2025"],
                   ticks="", fixedrange=True),
        yaxis=dict(gridcolor=RULE, zeroline=False, ticksuffix="×", nticks=4, fixedrange=True),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id="tlplot", config=CONFIG), tlc

def _keymap_png(code, hot):
    """A tiny key map as a PNG: the park outline, with the zone that matters in translucent red."""
    park = gpd.GeoSeries([_parks.loc[code, "geometry"]], crs="EPSG:4326").to_crs("EPSG:5070").simplify(200)
    hot = gpd.GeoSeries([hot], crs="EPSG:4326").to_crs("EPSG:5070")
    fig = Figure(figsize=(2.2, 1.25), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    park.plot(ax=ax, color="#f0f0ed", linewidth=0)                       # very light grey fill inside the park
    hot.plot(ax=ax, color=RISE, alpha=0.35, linewidth=0)
    hot.boundary.plot(ax=ax, color=RISE, linewidth=0.5, alpha=0.8)
    park.boundary.plot(ax=ax, color="#1a1a1a", linewidth=0.35)          # near-black outline, same fine weight
    x0, y0, x1, y1 = park.total_bounds
    pad = 0.04 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal", adjustable="box", anchor="C"); ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    return f'<img class="km" alt="Key map" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'

def _flood_zones(reach):
    """Acadia: the largest clusters of land reached by minor floods, with their share of that land."""
    minor = reach[reach["reach"] == 3].to_crs("EPSG:26919").explode(index_parts=False)
    minor = minor[minor.area > 0]
    clusters = gpd.GeoDataFrame(geometry=list(getattr(minor.buffer(250).union_all(), "geoms",
                                                      [minor.buffer(250).union_all()])), crs="EPSG:26919")
    j = gpd.sjoin(minor.assign(a=minor.area)[["a", "geometry"]], clusters, predicate="intersects")
    share = j.groupby("index_right")["a"].sum() / minor.area.sum()
    top = share.sort_values(ascending=False).head(3)
    zones = clusters.loc[top.index].assign(share=top.values)
    zones["geometry"] = zones.buffer(120).simplify(60)
    return zones.to_crs("EPSG:4326")


# ---------- The page ----------
def park_page(code, story):
    """Builds park_<CODE>.html (full-screen map + dashboard) and shows it on the page."""
    p, acc = PARKS[code], PARKS[code]["acc"]
    climate = code != "ACAD"
    minx, miny, maxx, maxy = _parks.loc[[code]].total_bounds
    if climate:                                                     # fit the climate cells too, not just the boundary
        cx0, cy0, cx1, cy1 = _pixels[_pixels["park"] == code].total_bounds
        minx, miny, maxx, maxy = min(minx, cx0), min(miny, cy0), max(maxx, cx1), max(maxy, cy1)

    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=9, tiles=None,
                   zoom_control=False, width="100%", height="100%", zoom_snap=0.25, zoom_delta=0.5)
    folium.TileLayer(TILES, attr=ATTR, max_zoom=20).add_to(m)
    m.get_root().header.add_child(Element(
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">'
        f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>'))

    lm, labels = _landmark_labels(code)
    toggles, legend_rows = {}, []
    pix_name, secc, section = "null", None, ""
    reach_name, rc = "null", None

    if climate:
        px = _cell_colors(code, acc)
        keep = ["geometry", "elevation", "trend_decade", "significant"] + \
               [f"c_{w}" for w in WINDOWS] + list(WINDOWS.values())
        pix = folium.GeoJson(px[keep], style_function=lambda f: {
            "fillColor": f["properties"]["c_2021-25"], "fillOpacity": 0.8, "weight": 0, "color": INK}).add_to(m)
        pix_name = pix.get_name()

        # Contours: hairlines, index contours a touch stronger; labels come from the label layer
        c = _contours_ft(code)
        cg = folium.FeatureGroup(show=SHOW_CONTOURS).add_to(m)        # off by default; the legend row turns them on
        folium.GeoJson(c[["elev", "is_index", "geometry"]], interactive=False, style_function=lambda f: {
            "color": CONTOUR, "weight": 0.9 if f["properties"]["is_index"] else 0.45,
            "opacity": 0.75 if f["properties"]["is_index"] else 0.55}).add_to(cg)
        toggles["contours"] = [cg.get_name()]
        labels += _contour_labels(c, code)
        _draw_water(m, lm)

        # Where it is rising (dashed) and where pressure concentrates (solid), drawn with weight
        rising = px[px["significant"]]
        if len(rising):
            g, _ = _outline(rising.geometry, RISE, 2.2, dash="7 5")
            g.add_to(m)
            toggles["rise"] = g.get_name()
        top = px[px["type_name"] == "Highest pressure"]
        g, shape = _outline(top.geometry, RISE, 3.4)
        keymap = _keymap_png(code, shape)
        g.add_to(m)
        biggest = max(getattr(shape, "geoms", [shape]), key=lambda q: q.area).representative_point()
        zx, ze = top["xn_2021_25"].mean(), top["elevation"].mean()
        labels.insert(0, _label(biggest.x, biggest.y,
                                f"Highest pressure<span>{zx:.1f}× normal · ~{ze * FT:,.0f} ft</span>", "zone",
                                z=0, w=130, ht=34))
        toggles["zone"] = [g.get_name()]
        toggles["rise"] = [toggles["rise"]] if "rise" in toggles else []

        # Section along the park's spine: solid black with a white edge, dots where it is rising
        s, spine = _spine_section(code, px)
        coords = list(zip(s["lat"], s["lon"]))
        folium.PolyLine(coords, color="#fff", weight=6, opacity=0.95, interactive=False).add_to(m)
        folium.PolyLine(coords, color=INK, weight=2, opacity=1, interactive=False).add_to(m)
        for _, r in s.iloc[::5].iterrows():
            folium.CircleMarker([r["lat"], r["lon"]], radius=3 if r["significant"] else 2, weight=1,
                                color="#fff", fill=True, fill_opacity=1, interactive=False,
                                fill_color=RISE if r["significant"] else "#9a9a95").add_to(m)
        for (lat, lon), label in [(coords[0], "A"), (coords[-1], "B")]:
            folium.Marker([lat, lon], interactive=False, icon=folium.DivIcon(
                icon_size=(0, 0), html=f"<div class='ab'>{label}</div>")).add_to(m)
        sec_html, secc = _section_html(s, _section_marks(code, spine, lm), code)
        section = f'<div id="secwrap"><div class="t">Section A → B · hover to locate on the map</div>{sec_html}</div>'

        none_here = "" if len(rising) else " · none here"
        legend_rows += [
            f'<div class="sw tog" data-k="rise">{_line_icon(RISE, 2.2, "5 4", halo=True)}Rising significantly since 1981{none_here}</div>',
            f'<div class="sw tog" data-k="zone">{_line_icon(RISE, 3.4, halo=True)}Highest-pressure zone</div>',
            f'<div class="sw">{_line_icon(INK, 2, halo=True)}Section A → B</div>',
        ]
    else:
        reach = gpd.read_file(WEB / "acadia_flood_reach.geojson")
        rc = {r: {w: _day_color(d) for w, d in REACH_DAYS[r].items()} for r in REACH_DAYS}
        reach_layer = folium.GeoJson(reach[["reach", "geometry"]], style_function=lambda f: {
            "fillColor": rc[f["properties"]["reach"]]["2021-25"], "fillOpacity": 0.95, "weight": 0.8,
            "color": rc[f["properties"]["reach"]]["2021-25"]}).add_to(m)   # a hairline edge keeps thin strips visible
        reach_name = reach_layer.get_name()
        _draw_water(m, lm)
        zones = _flood_zones(reach)
        keymap = _keymap_png(code, zones.union_all())
        g, _ = _outline(zones.geometry, RISE, 2.2, dash="7 5")
        g.add_to(m)
        toggles["rise"] = [g.get_name()]
        for _, r in zones.iterrows():
            x0, y0, x1, y1 = r.geometry.bounds                        # label beside the zone, not on top of it
            pt = Point(x1 + 0.006, (y0 + y1) / 2)
            labels.insert(0, _label(pt.x, pt.y, f"{r['share'] * 100:.0f}%<span>of minor-flood land</span>",
                                    "zone", z=0, w=128, ht=34, anchor="l"))
        legend_rows += [f'<div class="sw"><svg width="28" height="10"><rect class="fsw" data-r="{r}" x="7" y="0" '
                        f'width="14" height="10" fill="{rc[r]["2021-25"]}"/></svg>{FLOOD_NAMES[r]}'
                        f'{" · never reached" if max(REACH_DAYS[r].values()) == 0 else ""}</div>' for r in (3, 2, 1)]
        legend_rows += [f'<div class="sw tog" data-k="rise">{_line_icon(RISE, 2.2, "5 4", halo=True)}Where minor floods concentrate</div>']

    folium.GeoJson(_parks.loc[[code]].reset_index()[["UNIT_CODE", "geometry"]], interactive=False,
                   style_function=lambda f: {"color": INK, "weight": 1.6, "dashArray": "0.5 4.5",
                                             "lineCap": "round", "fill": False, "opacity": 0.85}).add_to(m)
    legend_rows.append(f'<div class="sw">{_line_icon(INK, 1.8, "0.5 4.5")}Park boundary</div>')
    if climate:
        legend_rows.append(f'<div class="sw tog{"" if SHOW_CONTOURS else " off"}" data-k="contours">'
                           f'{_line_icon(CONTOUR, 1)}Contours · every {CONTOUR_FT[code][0]:,} ft</div>')

    # ---------- Dashboard panel ----------
    xn = {w: float(_xn.loc[w, p["name"]]) for w in WINDOWS}
    wins_d = dict(WINDOWS)
    if not climate:                                   # Acadia also shows its normal, so the map has a "before"
        wins_d = {"1981-2005": "normal", **WINDOWS}
        xn["1981-2005"] = 1.0
        rc = {r: {"1981-2005": c["normal"], **c} for r, c in rc.items()}
        rd = {r: {"1981-2005": d["normal"], **d} for r, d in REACH_DAYS.items()}
    else:
        rd = None
    counted = "Extreme days" if climate else "Flood days"
    wins = "".join(f'<button data-w="{w}" onclick="setWin(\'{w}\')">{"Baseline" if w == "1981-2005" else w}</button>'
                   for w in wins_d)
    steps = "".join(f'<div><i style="background:{col}"></i>{lab}</div>'
                    for col, lab in zip(PALETTE[acc], CLASS_LABELS))

    if climate:
        t = float(_trends.loc[p["name"], "1981-2025 days/decade"])
        pct = float(_trends.loc[p["name"], "1981-2025 % sig."])
        slope_label = f"{t:+.1f} days / decade" if pct > 0 else "No significant trend"
        extra = f"""
          <p class="steps-t">Each cell, × its own normal · hover the map to read it</p>
          <div class="steps">{steps}</div>"""
        stat = (f'<p class="stat"><b>{t:+.1f} extreme days per decade</b> since 1981, significant across '
                f'<b>{pct:.0f}%</b> of the park.</p>' if pct > 0 else
                '<p class="stat"><b>No significant trend</b> anywhere in the park since 1981.</p>')
    else:
        slope = theilslopes(_acad["flood_days"], _acad["year"])[0] * 10
        pval = kendalltau(_acad["year"], _acad["flood_days"])[1]
        ptxt = "p &lt; 0.0001" if pval < 1e-4 else f"p = {pval:.3f}"
        slope_label = f"{slope:+.1f} flood days / decade"
        dsteps = "".join(f'<div><i style="background:{c}"></i>{l}</div>' for c, l in zip(DAY_COLORS, DAY_LABELS))
        extra = (f'<p class="steps-t">Days a year the sea reaches this land · hover the map to read it</p>'
                 f'<div class="steps">{dsteps}</div>')
        stat = (f'<p class="stat"><b>{slope:+.1f} flood days per decade</b> since 1981 ({ptxt}, '
                'Bar Harbor tide gauge).</p>')

    tl_html, tlc = _timeline_html(code, acc, slope_label)
    if not climate:
        tlc["1981-2005"] = [acc] * 5 + [_rgba(acc, 0.32)] * 4
    i = ORDER.index(code)
    prev = (f'<a href="{PARKS[ORDER[i-1]]["page"]}" target="_top">← {PARKS[ORDER[i-1]]["name"]}</a>'
            if i > 0 else '<a href="../index.html" target="_top">← All parks</a>')
    nxt = (f'<a href="{PARKS[ORDER[i+1]]["page"]}" target="_top">{PARKS[ORDER[i+1]]["name"]} →</a>'
           if i < len(ORDER) - 1 else '<a href="../index.html" target="_top">All parks →</a>')

    panel = f"""
<div id="panel">
  <a class="home" href="../index.html" target="_top">← Parks Under Climate Pressure</a>
  <div class="eyebrow">{p['num']} · {p['region']}</div>
  <h1>{p['name']}</h1>
  <p class="hz">{_parks.loc[code, 'hazard']}</p>
  <div class="tabs" id="tabs">
    <button data-t="map" class="on" onclick="setTab('map')">Map</button>
    <button data-t="find" onclick="setTab('find')">Findings</button>
  </div>
  <div id="t-map">
    <div class="wrow"><button class="play" id="play" onclick="togglePlay()" title="Play / pause">▶</button>
      <div class="seg" id="wins">{wins}</div></div>
    <div class="big"><span id="bigxn"></span><small>×</small></div>
    <p class="cap">{counted} in <span id="capwin"></span>, compared with the park's own 1981-2005 normal</p>
    {extra}
    <div id="tl">{tl_html}</div>
  </div>
  <div id="t-find" style="display:none">
    {stat}
    <ul>{''.join(f'<li>{x}</li>' for x in story)}</ul>
  </div>
  <div class="foot">{prev}<a href="methods.html" target="_top">Methods</a>{nxt}</div>
</div>"""

    legend = (f'{keymap}<div id="maplegend" class="{"withsec" if climate else ""}">{"".join(legend_rows)}'
              f'<div class="ns"><div id="scalebox"></div>{NORTH}</div></div>')
    band = f'<div id="band">{section}</div>' if climate else ""
    m.get_root().html.add_child(Element(PANEL_CSS.replace("__ACC__", acc) + panel + band + legend + '<div id="hov"></div>'))

    # ---------- Interactions ----------
    toggles_js = "{" + ", ".join(f"{k}: [{', '.join(v)}]" for k, v in toggles.items()) + "}"
    js = JS
    for token, value in {"__ACC__": acc, "__INK__": INK, "__RISE__": RISE, "__PIX__": pix_name,
                         "__WINS__": json.dumps(wins_d), "__XN__": json.dumps(xn),
                         "__SECC__": json.dumps(secc), "__TLC__": json.dumps(tlc),
                         "__LABELS__": json.dumps(labels, ensure_ascii=False), "__TOGGLES__": toggles_js,
                         "__BOUNDS__": json.dumps([[miny, minx], [maxy, maxx]]),
                         "__CONT__": "true" if SHOW_CONTOURS else "false",
                         "__HAZ__": HAZ_DAYS.get(code, "flood days"), "__REACH__": reach_name,
                         "__RC__": json.dumps(rc), "__RD__": json.dumps(rd),
                         "__PADB__": "230" if climate else "40", "__PADR__": "40" if climate else "320",
                         "__M__": m.get_name()}.items():
        js = js.replace(token, value)

    class Interactions(MacroElement):
        _template = Template("{% macro script(this, kwargs) %}" + js + "{% endmacro %}")
    m.add_child(Interactions())

    m.save(str(SITE / f"park_{code}.html"))
    return HTML(OUTER_CSS + f'<iframe id="park" src="park_{code}.html" title="{p["name"]}"></iframe>')
