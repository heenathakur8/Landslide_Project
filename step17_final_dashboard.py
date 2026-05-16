"""
step17_final_dashboard.py — Complete GIS Dashboard (v3 — All Fixes Applied)
============================================================================
UI fixes from reviewer critique:
  [#1]  Title → "Landslide Susceptibility and Instability Assessment"
  [#2]  Detection shown as separate badge, NOT driving risk colour
  [#4]  Data timeline panel shows each source's acquisition time
  [#6]  Score labelled "Model Confidence" with disclaimer tooltip
  [#8]  Cloud cover % shown with warning if > 15%
  [#9]  Panel split into 3 clearly labelled sections
  [#10] Prototype disclaimer shown in panel footer
  [#11] Feature contributions shown as % bars
"""

import json
import threading
import datetime
from pathlib import Path
from flask import Flask, jsonify, request, render_template_string

app    = Flask(__name__)
RT_DIR = Path("./data/realtime")
RT_DIR.mkdir(parents=True, exist_ok=True)

_vcache, _vcache_time = {}, None
CACHE_TTL = 30


def get_village_risks(force=False):
    global _vcache, _vcache_time
    if (not force and _vcache and _vcache_time and
            (datetime.datetime.utcnow() - _vcache_time).seconds < CACHE_TTL * 60):
        return list(_vcache.values())
    from step13_point_query import SHIMLA_VILLAGES, query_point
    results = []
    for name, info in SHIMLA_VILLAGES.items():
        try:
            r = query_point(info["lat"], info["lon"], name)
            s = r["susceptibility"]
            entry = {
                "name": name, "lat": info["lat"], "lon": info["lon"],
                "zone": info.get("zone","slope"), "elevation": info.get("elevation",0),
                "risk_level": s["risk_level"], "risk_score": s["susceptibility_score"],
                "risk_color": s["risk_color"],
                "rainfall_yesterday": r["rainfall"].get("rainfall_yesterday_mm",0),
                "rainfall_7day":      r["rainfall"].get("rainfall_7day_mm",0),
            }
            results.append(entry)
            _vcache[name] = entry
        except Exception as e:
            print(f"  [Village] {name}: {e}")
    _vcache_time = datetime.datetime.utcnow()
    return results


@app.route("/api/point")
def api_point():
    try:
        lat  = float(request.args.get("lat", 31.1048))
        lon  = float(request.args.get("lon", 77.1734))
        name = request.args.get("name", "")
        from step16_map_detection import full_point_report
        return jsonify(full_point_report(lat, lon, name))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/point/fast")
def api_point_fast():
    try:
        lat  = float(request.args.get("lat", 31.1048))
        lon  = float(request.args.get("lon", 77.1734))
        name = request.args.get("name", "")
        from step13_point_query import query_point
        return jsonify(query_point(lat, lon, name))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/villages")
def api_villages():
    return jsonify(get_village_risks(
        force=request.args.get("force","false").lower()=="true"))


@app.route("/api/district")
def api_district():
    v = list(_vcache.values()) or get_village_risks()
    c = {"LOW":0,"MEDIUM":0,"HIGH":0}
    for x in v: c[x.get("risk_level","LOW")] += 1
    return jsonify({"total":len(v),"counts":c,
                    "dominant":max(c,key=c.get),
                    "updated":_vcache_time.isoformat() if _vcache_time else None})


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    def _bg():
        try:
            from step10_api_connectors import run_fetch_all
            run_fetch_all()
        except Exception as e:
            print(f"  [Refresh] {e}")
        get_village_risks(force=True)
    threading.Thread(target=_bg, daemon=True).start()
    return jsonify({"status": "refreshing"})


DASHBOARD = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shimla Landslide Susceptibility Dashboard</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
:root{
  --bg:#0b0f1a;--sf:#131929;--s2:#1b2338;
  --bd:rgba(255,255,255,.08);--text:#e2e8f0;--mu:#94a3b8;
  --lo:#22c55e;--me:#f59e0b;--hi:#ef4444;--ac:#3b82f6;--ac2:#6366f1;
}
*{box-sizing:border-box;margin:0;padding:0;}
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--text);
          font-family:'Segoe UI',system-ui,sans-serif;font-size:13px;}
.shell{display:flex;flex-direction:column;height:100vh;}

.tb{display:flex;align-items:center;gap:.6rem;padding:.45rem .8rem;
    background:var(--sf);border-bottom:1px solid var(--bd);flex-shrink:0;flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:.5rem;}
.bi{width:28px;height:28px;background:var(--ac);border-radius:6px;
    display:flex;align-items:center;justify-content:center;font-size:13px;}
.brand h1{font-size:.82rem;font-weight:600;}
/* [#1] correct subtitle */
.brand p{font-size:.58rem;color:var(--mu);}
.sw{flex:1;max-width:270px;position:relative;}
#srch{width:100%;padding:.32rem .6rem .32rem 1.7rem;background:var(--s2);
      border:1px solid var(--bd);border-radius:7px;color:var(--text);
      font-size:.75rem;outline:none;}
#srch:focus{border-color:var(--ac);}
.si{position:absolute;left:.5rem;top:50%;transform:translateY(-50%);
    font-size:.7rem;color:var(--mu);}
#sug{position:absolute;top:calc(100% + 3px);left:0;right:0;background:var(--s2);
     border:1px solid var(--bd);border-radius:7px;z-index:9999;display:none;
     max-height:170px;overflow-y:auto;}
.si-item{padding:.38rem .6rem;cursor:pointer;font-size:.75rem;
         display:flex;align-items:center;gap:.4rem;}
.si-item:hover{background:rgba(255,255,255,.05);}
.sdot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
.lbadge{display:flex;align-items:center;gap:4px;font-size:.62rem;color:var(--lo);
        background:rgba(34,197,94,.1);border:1px solid rgba(34,197,94,.2);
        padding:.2rem .5rem;border-radius:20px;}
.pulse{width:5px;height:5px;border-radius:50%;background:var(--lo);
       animation:pulse 1.8s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.2}}
.rbtn{padding:.22rem .6rem;background:transparent;border:1px solid var(--bd);
      border-radius:6px;color:var(--mu);font-size:.65rem;cursor:pointer;transition:all .2s;}
.rbtn:hover{border-color:var(--ac);color:var(--ac);}

.main{display:flex;flex:1;overflow:hidden;}
#map{flex:1;z-index:1;cursor:crosshair;}
.leaflet-container{background:#0d1117;}

#panel{width:320px;background:var(--sf);border-left:1px solid var(--bd);
       overflow-y:auto;flex-shrink:0;}
#panel::-webkit-scrollbar{width:3px;}
#panel::-webkit-scrollbar-thumb{background:rgba(255,255,255,.1);border-radius:2px;}
.pi{padding:.75rem;}

/* district strip */
.ds{display:flex;justify-content:space-between;background:var(--s2);
    border:1px solid var(--bd);border-radius:7px;padding:.5rem .65rem;margin-bottom:.6rem;}
.dsi{text-align:center;}
.dsv{font-size:.95rem;font-weight:600;}
.dsl{font-size:.58rem;color:var(--mu);}

/* placeholder */
.ph{display:flex;flex-direction:column;align-items:center;justify-content:center;
    padding:2rem 1rem;text-align:center;color:var(--mu);gap:.5rem;}
.phi{font-size:2rem;opacity:.2;}

/* module section headers [#9] */
.mod-header{display:flex;align-items:center;gap:.4rem;
            font-size:.62rem;font-weight:600;text-transform:uppercase;
            letter-spacing:.08em;padding:.4rem .5rem;border-radius:6px;
            margin-bottom:.5rem;margin-top:.65rem;}
.mod-detect{background:rgba(99,102,241,.12);color:#818cf8;border:1px solid rgba(99,102,241,.2);}
.mod-susc  {background:rgba(59,130,246,.12);color:#60a5fa;border:1px solid rgba(59,130,246,.2);}
.mod-trig  {background:rgba(245,158,11,.10);color:#fbbf24;border:1px solid rgba(245,158,11,.2);}
.mod-data  {background:rgba(148,163,184,.08);color:var(--mu);border:1px solid var(--bd);}

/* risk header */
.rh{border-radius:8px;padding:.75rem .85rem;margin-bottom:.4rem;border:1px solid transparent;}
.rh.LOW   {background:linear-gradient(135deg,#052e16,#14532d);border-color:#166534;}
.rh.MEDIUM{background:linear-gradient(135deg,#1c1107,#451a03);border-color:#92400e;}
.rh.HIGH  {background:linear-gradient(135deg,#1c0a0a,#450a0a);border-color:#991b1b;}
.rloc{font-size:.6rem;color:var(--mu);margin-bottom:.15rem;}
.rlv{font-size:1.4rem;font-weight:700;line-height:1;}
.rlv.LOW{color:var(--lo)}.rlv.MEDIUM{color:var(--me)}.rlv.HIGH{color:var(--hi)}
/* [#6] score labelled as model confidence */
.rsc{font-size:.6rem;color:var(--mu);margin-top:.15rem;}
.rsc span{color:var(--text);font-weight:600;}
.rdisclaimer{font-size:.58rem;color:rgba(148,163,184,.55);margin-top:.35rem;
             line-height:1.4;font-style:italic;}  /* [#6] */
.radvice{font-size:.68rem;color:var(--mu);margin-top:.4rem;line-height:1.45;}

/* RF probability bar [#6] */
.prob-wrap{margin:.5rem 0;}
.prob-lbl{font-size:.6rem;color:var(--mu);margin-bottom:.25rem;}
.prob-bar{display:flex;height:7px;border-radius:4px;overflow:hidden;}
.pb-lo{background:var(--lo);transition:width .5s;}
.pb-me{background:var(--me);transition:width .5s;}
.pb-hi{background:var(--hi);transition:width .5s;}
.prob-nums{display:flex;justify-content:space-between;
           font-size:.57rem;color:var(--mu);margin-top:.2rem;}

/* satellite + cloud warning [#8] */
.sat-wrap{position:relative;border-radius:8px;overflow:hidden;
          margin-bottom:.5rem;border:1px solid var(--bd);}
.sat-img{width:100%;display:block;}
.sat-meta{font-size:.57rem;color:var(--mu);padding:.3rem .5rem;
          background:rgba(0,0,0,.35);}
.cloud-warn{font-size:.58rem;background:rgba(245,158,11,.15);
            border:1px solid rgba(245,158,11,.3);border-radius:5px;
            padding:.3rem .5rem;color:#fbbf24;margin-bottom:.5rem;} /* [#8] */
.ovl-btn{position:absolute;top:.4rem;right:.4rem;
         background:rgba(0,0,0,.6);border:1px solid rgba(255,255,255,.2);
         color:var(--text);font-size:.58rem;padding:.2rem .5rem;
         border-radius:5px;cursor:pointer;backdrop-filter:blur(4px);}

/* detection badge [#2][#9] */
.det-badge{display:flex;align-items:flex-start;gap:.45rem;padding:.5rem .6rem;
           border-radius:7px;margin-bottom:.5rem;border:1px solid;}
.det-badge.detected   {background:rgba(239,68,68,.1);border-color:rgba(239,68,68,.3);}
.det-badge.clean      {background:rgba(34,197,94,.1);border-color:rgba(34,197,94,.3);}
.det-badge.unavailable{background:var(--s2);border-color:var(--bd);}
.det-icon{font-size:1rem;margin-top:.05rem;}
.det-title{font-size:.72rem;font-weight:500;}
.det-sub{font-size:.61rem;color:var(--mu);margin-top:.1rem;}
/* [#2] detection note — clearly separated from risk */
.det-note{font-size:.57rem;color:rgba(148,163,184,.5);
          margin-top:.25rem;font-style:italic;line-height:1.4;}

/* trigger status [#9] */
.trig-card{border-radius:7px;padding:.5rem .65rem;margin-bottom:.5rem;border:1px solid;}
.trig-card.INACTIVE  {background:rgba(34,197,94,.08); border-color:rgba(34,197,94,.25);}
.trig-card.WATCH     {background:rgba(245,158,11,.08);border-color:rgba(245,158,11,.25);}
.trig-card.ACTIVE    {background:rgba(239,68,68,.08); border-color:rgba(239,68,68,.25);}
.trig-status{font-size:.8rem;font-weight:600;}
.INACTIVE .trig-status{color:var(--lo);}
.WATCH    .trig-status{color:var(--me);}
.ACTIVE   .trig-status{color:var(--hi);}
.trig-text{font-size:.65rem;color:var(--mu);margin-top:.2rem;}
.trig-item{font-size:.62rem;color:var(--mu);padding:.15rem 0;
           display:flex;align-items:flex-start;gap:.3rem;}

/* mini grid */
.mg{display:grid;grid-template-columns:1fr 1fr;gap:.4rem;margin-bottom:.5rem;}
.mc{background:var(--s2);border:1px solid var(--bd);border-radius:7px;padding:.5rem;}
.ml{font-size:.57rem;color:var(--mu);text-transform:uppercase;
    letter-spacing:.05em;margin-bottom:.15rem;}
.mv{font-size:.95rem;font-weight:600;}
.mu_{font-size:.55rem;color:var(--mu);}
.ndvi-buf{font-size:.52rem;color:var(--ac);margin-top:.1rem;} /* [#3] buffer label */

/* feature contributions [#11] */
.fc-title{font-size:.62rem;color:var(--mu);text-transform:uppercase;
          letter-spacing:.05em;margin-bottom:.4rem;}
.fcr{display:flex;align-items:center;gap:.4rem;margin-bottom:.35rem;}
.fcn{font-size:.62rem;color:var(--mu);width:110px;flex-shrink:0;
     overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.fcb{flex:1;background:rgba(255,255,255,.06);border-radius:2px;height:5px;overflow:hidden;}
.fcbi{height:100%;border-radius:2px;transition:width .5s;}
.fcv{font-size:.58rem;color:var(--mu);width:32px;text-align:right;}

/* data timeline [#4] */
.tl-row{display:flex;justify-content:space-between;padding:.25rem 0;
        border-bottom:1px solid rgba(255,255,255,.04);}
.tl-key{font-size:.6rem;color:var(--mu);}
.tl-val{font-size:.6rem;color:var(--text);}
.tl-note{font-size:.57rem;color:rgba(148,163,184,.45);
         margin-top:.4rem;line-height:1.45;font-style:italic;}

/* forecast */
.fc-row{display:flex;gap:.35rem;margin-bottom:.5rem;}
.fcd{flex:1;background:var(--s2);border:1px solid var(--bd);
     border-radius:6px;padding:.4rem;text-align:center;}
.fdate{font-size:.56rem;color:var(--mu);}
.frain{font-size:.82rem;font-weight:600;margin:.15rem 0;}
.fprob{font-size:.56rem;color:var(--mu);}

/* rain chart */
.cw{position:relative;height:85px;margin-bottom:.5rem;}

/* [#10] prototype disclaimer */
.proto-note{font-size:.57rem;color:rgba(148,163,184,.4);
            text-align:center;padding:.5rem .25rem;
            border-top:1px solid var(--bd);margin-top:.5rem;line-height:1.5;}

/* loading */
.spinner{display:flex;align-items:center;justify-content:center;gap:.5rem;
         padding:1.5rem;color:var(--mu);font-size:.78rem;}
.spin{width:16px;height:16px;border:2px solid var(--bd);
      border-top-color:var(--ac);border-radius:50%;
      animation:spin .8s linear infinite;}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="shell">

<div class="tb">
  <div class="brand">
    <div class="bi">⛰</div>
    <div>
      <!-- [#1] correct system name -->
      <h1>Shimla Landslide Susceptibility</h1>
      <p>Instability Assessment · Himachal Pradesh, India</p>
    </div>
  </div>
  <div class="sw">
    <span class="si">🔍</span>
    <input id="srch" type="text" placeholder="Search village or area …" autocomplete="off">
    <div id="sug"></div>
  </div>
  <div class="lbadge"><span class="pulse"></span>Live</div>
  <button class="rbtn" onclick="refreshAll()">↻ Refresh</button>
</div>

<div class="main">
  <div id="map"></div>

  <div id="panel">
    <div class="pi">
      <div class="ds">
        <div class="dsi"><div class="dsv" style="color:var(--lo)" id="d-lo">—</div><div class="dsl">Low</div></div>
        <div class="dsi"><div class="dsv" style="color:var(--me)" id="d-me">—</div><div class="dsl">Medium</div></div>
        <div class="dsi"><div class="dsv" style="color:var(--hi)" id="d-hi">—</div><div class="dsl">High</div></div>
        <div class="dsi"><div class="dsv" style="font-size:.65rem;color:var(--mu)" id="d-upd">—</div><div class="dsl">Updated</div></div>
      </div>

      <div class="ph" id="ph">
        <div class="phi">📍</div>
        <div style="font-size:.8rem;font-weight:500">Click anywhere on the map</div>
        <div style="font-size:.7rem">or search a village to get the assessment</div>
        <div style="font-size:.62rem;margin-top:.5rem;color:rgba(148,163,184,.4)">
          Fetches live rainfall · Sentinel-2 NDVI · U-Net detection · RF susceptibility
        </div>
      </div>

      <div id="detail" style="display:none"></div>
    </div>
  </div>
</div>
</div>

<script>
const RC={LOW:'#22c55e',MEDIUM:'#f59e0b',HIGH:'#ef4444'};
let villages=[],markers={},clickMk=null,rainChart=null;
window._lastData=null;
let showOverlay=true;

const map=L.map('map',{center:[31.15,77.5],zoom:10});
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',{
  attribution:'© OpenStreetMap © CartoDB',subdomains:'abcd',maxZoom:19
}).addTo(map);
L.polygon([[30.7,77.0],[30.7,78.2],[31.6,78.2],[31.6,77.0]],{
  color:'#3b82f6',weight:1.5,dashArray:'6,4',fillOpacity:0.03,fillColor:'#3b82f6'
}).addTo(map).bindTooltip('Shimla District');

map.on('click',async e=>{
  const {lat,lng}=e.latlng;
  placeRing(lat,lng,'#888');
  showLoading();
  await loadFull(lat,lng,'');
});

function mkIcon(color,sz=11){
  return L.divIcon({className:'',iconSize:[sz,sz],iconAnchor:[sz/2,sz/2],
    html:`<div style="width:${sz}px;height:${sz}px;border-radius:50%;
      background:${color};border:2px solid rgba(255,255,255,.4);
      box-shadow:0 0 7px ${color}88;cursor:pointer"></div>`});
}

function placeRing(lat,lon,level){
  if(clickMk) map.removeLayer(clickMk);
  const c=RC[level]||level||'#888';
  clickMk=L.circleMarker([lat,lon],{radius:13,color:c,weight:2,fillColor:c,fillOpacity:.2}).addTo(map);
}

function loadVillages(){
  fetch('/api/villages').then(r=>r.json()).then(data=>{
    villages=data;
    data.forEach(v=>{
      const mk=L.marker([v.lat,v.lon],{icon:mkIcon(RC[v.risk_level]||'#888')})
        .addTo(map)
        .bindTooltip(`<b>${v.name}</b><br>Susceptibility: ${v.risk_level}<br>Rain: ${v.rainfall_yesterday} mm yesterday`)
        .on('click',async()=>{ placeRing(v.lat,v.lon,v.risk_level); showLoading(); await loadFull(v.lat,v.lon,v.name); });
      markers[v.name]={marker:mk,data:v};
    });
    updateDistrict();
  }).catch(e=>console.error(e));
}

function updateDistrict(){
  fetch('/api/district').then(r=>r.json()).then(d=>{
    document.getElementById('d-lo').textContent=d.counts?.LOW||0;
    document.getElementById('d-me').textContent=d.counts?.MEDIUM||0;
    document.getElementById('d-hi').textContent=d.counts?.HIGH||0;
    const lu=d.updated;
    document.getElementById('d-upd').textContent=lu?new Date(lu+'Z').toLocaleTimeString():'—';
  }).catch(()=>{});
}

function showLoading(){
  document.getElementById('ph').style.display='none';
  document.getElementById('detail').style.display='block';
  document.getElementById('detail').innerHTML=`
    <div class="spinner"><div class="spin"></div>Running full analysis …</div>
    <div style="font-size:.6rem;color:rgba(148,163,184,.35);text-align:center;padding-bottom:.75rem">
      GEE Sentinel-2 · NASA POWER · U-Net · Random Forest
    </div>`;
}

async function loadFull(lat,lon,name){
  try{
    const r=await fetch(`/api/point?lat=${lat}&lon=${lon}&name=${encodeURIComponent(name)}`);
    const d=await r.json();
    if(d.error){ document.getElementById('detail').innerHTML=`<div style="padding:1rem;color:var(--hi);font-size:.75rem">Error: ${d.error}</div>`; return; }
    window._lastData=d;
    renderPanel(d);
    placeRing(lat,lon,d.susceptibility?.risk_level||'MEDIUM');
  }catch(e){
    document.getElementById('detail').innerHTML=`<div style="padding:1rem;color:var(--hi);font-size:.75rem">Network error: ${e.message}</div>`;
  }
}

function renderPanel(d){
  const s=d.susceptibility||{}, det=d.detection||{}, t=d.trigger||{};
  const rain=d.rainfall||{}, ndvi=d.ndvi||{}, terrain=d.terrain||{};
  const sat=d.satellite||{}, tl=d.data_timeline||{}, loc=d.location||{};
  const lv=s.risk_level||'LOW';
  const pL=s.prob_low||0, pM=s.prob_medium||0, pH=s.prob_high||0;
  const tot=pL+pM+pH||1;

  // Cloud warning [#8]
  const cloudWarn = sat.cloud_warning
    ? `<div class="cloud-warn">☁ ${sat.cloud_warning}</div>` : '';

  // Satellite image
  const imgSrc = (showOverlay&&det.overlay_b64) ? det.overlay_b64 : sat.thumbnail_b64;
  const satHtml = imgSrc ? `
    <div class="sat-wrap">
      <img class="sat-img" id="sat-img" src="data:image/png;base64,${imgSrc}" alt="Satellite view of selected location">
      ${det.overlay_b64?`<button class="ovl-btn" onclick="toggleOverlay()">Toggle overlay</button>`:''}
      <div class="sat-meta">
        📅 ${sat.image_date||'—'} · ${sat.sensor||'Sentinel-2'}
        ${sat.cloud_pct!=null?` · ☁ ${sat.cloud_pct}% cloud`:''}
        ${det.overlay_b64?' · 🔴 red = detected scar':''}
      </div>
    </div>` : '';

  // Detection badge [#2][#9]
  let detHtml;
  if(det.has_landslide===true){
    detHtml=`<div class="det-badge detected">
      <div class="det-icon">⚠️</div>
      <div>
        <div class="det-title" style="color:var(--hi)">Existing Landslide Scar Detected</div>
        <div class="det-sub">${det.landslide_pct}% image area · confidence ${(det.confidence*100).toFixed(0)}%</div>
        <div class="det-note">${det.interpretation||''}</div>
      </div>
    </div>`;
  } else if(det.has_landslide===false){
    detHtml=`<div class="det-badge clean">
      <div class="det-icon">✅</div>
      <div>
        <div class="det-title" style="color:var(--lo)">No Visible Landslide Scar</div>
        <div class="det-sub">U-Net inference on latest Sentinel-2 chip</div>
        <div class="det-note">${det.interpretation||''}</div>
      </div>
    </div>`;
  } else {
    detHtml=`<div class="det-badge unavailable">
      <div class="det-icon">🔍</div>
      <div>
        <div class="det-title">Detection Unavailable</div>
        <div class="det-sub">${det.interpretation||'Run step4_train.py to enable'}</div>
      </div>
    </div>`;
  }

  // Trigger card [#9]
  const tStatus=t.trigger_status||'INACTIVE';
  const trigItems=(t.active_triggers||[]).map(tr=>
    `<div class="trig-item">⚡ ${tr}</div>`).join('') ||
    `<div class="trig-item" style="color:rgba(148,163,184,.5)">No active rainfall triggers</div>`;

  // Feature contributions [#11]
  const contribs=s.feature_contributions||s.factor_scores||{};
  const cmax=Math.max(...Object.values(contribs),.01);
  const contribHtml=Object.entries(contribs)
    .sort((a,b)=>b[1]-a[1]).slice(0,6)
    .map(([n,v])=>{
      const pct=Math.round(v/cmax*100);
      const c=pct>70?'#ef4444':pct>40?'#f59e0b':'#22c55e';
      const display=typeof v==='number'&&v<=1 ? `${(v*100).toFixed(1)}%` : `${v}%`;
      return `<div class="fcr">
        <div class="fcn" title="${n}">${n}</div>
        <div class="fcb"><div class="fcbi" style="width:${pct}%;background:${c}"></div></div>
        <div class="fcv">${display}</div>
      </div>`;
    }).join('');

  // NDVI colour
  const nv=ndvi.ndvi_mean||0;
  const ndviCol=nv>0.5?'var(--lo)':nv>0.3?'var(--me)':'var(--hi)';

  // Forecast
  const fc=(rain.forecast||[]).slice(0,4).map(f=>{
    const c=f.rain_mm>40?'var(--hi)':f.rain_mm>15?'var(--me)':'var(--lo)';
    return `<div class="fcd">
      <div class="fdate">${f.date.slice(5)}</div>
      <div class="frain" style="color:${c}">${f.rain_mm.toFixed(1)}</div>
      <div class="fprob">${f.prob_pct}%</div>
    </div>`;
  }).join('');

  // Data timeline [#4]
  const tlRows=[
    ['Satellite image', tl.satellite_image||'—'],
    ['NDVI image',      tl.ndvi_image||'—'],
    ['Rainfall fetched',tl.rainfall_fetched ? new Date(tl.rainfall_fetched+'Z').toLocaleString() : '—'],
    ['Detection run',   tl.detection_run ? new Date(tl.detection_run+'Z').toLocaleString() : '—'],
    ['Report generated',tl.report_generated ? new Date(tl.report_generated+'Z').toLocaleString() : '—'],
  ].map(([k,v])=>`<div class="tl-row"><div class="tl-key">${k}</div><div class="tl-val">${v}</div></div>`).join('');

  document.getElementById('detail').innerHTML=`

    <!-- [#9] SUSCEPTIBILITY MODULE -->
    <div class="mod-header mod-susc">📊 Module B — Susceptibility Assessment</div>

    <div class="rh ${lv}">
      <div class="rloc">${loc.name||''} · ${loc.nearest_town||''} area · ${loc.zone||''} zone</div>
      <div class="rlv ${lv}">${lv} SUSCEPTIBILITY</div>
      <!-- [#6] correct score labelling -->
      <div class="rsc">Model confidence: <span>${s.model_confidence||'—'}</span></div>
      <div class="rdisclaimer">${s.score_interpretation||''}</div>
      <div class="radvice">${s.advice||''}</div>
    </div>

    <!-- [#6] RF probability bar labelled correctly -->
    ${pL+pM+pH>0?`
    <div class="prob-wrap">
      <div class="prob-lbl">Random Forest class probabilities (not real-world landslide probability)</div>
      <div class="prob-bar">
        <div class="pb-lo" style="width:${pL/tot*100}%"></div>
        <div class="pb-me" style="width:${pM/tot*100}%"></div>
        <div class="pb-hi" style="width:${pH/tot*100}%"></div>
      </div>
      <div class="prob-nums">
        <span>${(pL*100).toFixed(0)}% Low</span>
        <span>${(pM*100).toFixed(0)}% Med</span>
        <span>${(pH*100).toFixed(0)}% High</span>
      </div>
    </div>`:''}

    <!-- [#11] Feature contributions -->
    <div class="fc-title">Risk factor contributions</div>
    ${contribHtml}

    <!-- [#9] TRIGGER MODULE -->
    <div class="mod-header mod-trig">⚡ Module C — Trigger Analysis</div>
    <div class="trig-card ${tStatus}">
      <div class="trig-status">${tStatus}</div>
      <div class="trig-text">${t.status_text||''}</div>
      <div style="margin-top:.35rem">${trigItems}</div>
    </div>

    <!-- Rainfall metrics -->
    <div class="mg">
      <div class="mc"><div class="ml">3-day rain</div>
        <div class="mv" style="color:${(rain.rainfall_3day_mm||0)>100?'var(--hi)':(rain.rainfall_3day_mm||0)>40?'var(--me)':'var(--lo)'}">${(rain.rainfall_3day_mm||0).toFixed(1)}</div>
        <div class="mu_">mm cumulative</div></div>
      <div class="mc"><div class="ml">7-day rain</div>
        <div class="mv" style="color:${(rain.rainfall_7day_mm||0)>200?'var(--hi)':(rain.rainfall_7day_mm||0)>80?'var(--me)':'var(--lo)'}">${(rain.rainfall_7day_mm||0).toFixed(1)}</div>
        <div class="mu_">mm cumulative</div></div>
      <div class="mc"><div class="ml">Peak day</div>
        <div class="mv" style="color:${(rain.rainfall_max_daily_mm||0)>65?'var(--hi)':(rain.rainfall_max_daily_mm||0)>40?'var(--me)':'var(--lo)'}">${(rain.rainfall_max_daily_mm||0).toFixed(1)}</div>
        <div class="mu_">mm max intensity</div></div>
      <div class="mc"><div class="ml">Anomaly</div>
        <div class="mv" style="color:${(rain.rainfall_anomaly_pct||0)>100?'var(--hi)':(rain.rainfall_anomaly_pct||0)>30?'var(--me)':'var(--lo)'}">${(rain.rainfall_anomaly_pct||0)>0?'+':''}${(rain.rainfall_anomaly_pct||0).toFixed(0)}%</div>
        <div class="mu_">vs monthly normal</div></div>
    </div>

    <div class="fc-title">Rainfall — last 7 days</div>
    <div class="cw"><canvas id="rainChart" role="img" aria-label="Daily rainfall last 7 days"></canvas></div>

    <div class="fc-title">3-day forecast</div>
    <div class="fc-row">${fc}</div>

    <!-- [#9] DETECTION MODULE -->
    <div class="mod-header mod-detect">🛰 Module A — Detection (U-Net)</div>
    ${cloudWarn}
    ${satHtml}
    ${detHtml}

    <!-- NDVI -->
    <div class="mg" style="margin-top:.4rem">
      <div class="mc"><div class="ml">NDVI (Sentinel-2)</div>
        <div class="mv" style="color:${ndviCol}">${nv.toFixed(3)}</div>
        <!-- [#3] buffer label -->
        <div class="ndvi-buf">${ndvi.ndvi_buffer||'50m buffer'}</div></div>
      <div class="mc"><div class="ml">Slope (SRTM)</div>
        <div class="mv">${terrain.slope_deg!=null?terrain.slope_deg.toFixed(1):'—'}</div>
        <div class="mu_">degrees</div></div>
    </div>

    <!-- [#4] Data timeline -->
    <div class="mod-header mod-data">🕐 Module D — Data Timeline</div>
    ${tlRows}
    <div class="tl-note">${tl.note||''}</div>

    <!-- [#10] Prototype disclaimer -->
    <div class="proto-note">
      ⚠ Academic prototype — demonstrational use only.<br>
      ${s.note||'Accuracy depends on validated landslide inventory training data.'}<br>
      Not for operational disaster management decisions.
    </div>`;

  document.getElementById('ph').style.display='none';
  document.getElementById('detail').style.display='block';

  // Rain chart
  const daily=rain.daily_series||{};
  const rdates=Object.keys(daily).sort().slice(-7);
  const rvals=rdates.map(k=>daily[k]);
  if(rainChart) rainChart.destroy();
  rainChart=new Chart(document.getElementById('rainChart'),{
    type:'bar',
    data:{labels:rdates.map(d=>d.slice(5)),datasets:[{
      data:rvals,borderWidth:0,borderRadius:3,
      backgroundColor:rvals.map(v=>v>65?'#ef4444':v>40?'#f59e0b':v>15?'#3b82f6':'#22c55e')
    }]},
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{ticks:{color:'#64748b',font:{size:9}},grid:{display:false}},
              y:{ticks:{color:'#64748b',font:{size:9}},grid:{color:'rgba(255,255,255,.04)'}}}}
  });
}

function toggleOverlay(){
  showOverlay=!showOverlay;
  const d=window._lastData;
  if(!d) return;
  const det=d.detection||{}, sat=d.satellite||{};
  const src=showOverlay&&det.overlay_b64 ? det.overlay_b64 : sat.thumbnail_b64;
  if(src) document.getElementById('sat-img').src='data:image/png;base64,'+src;
}

// Search
document.getElementById('srch').addEventListener('input',function(){
  const q=this.value.toLowerCase();
  if(q.length<1){document.getElementById('sug').style.display='none';return;}
  const hits=villages.filter(v=>v.name.toLowerCase().includes(q));
  if(!hits.length){document.getElementById('sug').style.display='none';return;}
  document.getElementById('sug').innerHTML=hits.slice(0,7).map(v=>`
    <div class="si-item" onclick="selectV('${v.name}')">
      <span class="sdot" style="background:${RC[v.risk_level]||'#888'}"></span>
      <span>${v.name}</span>
      <span style="margin-left:auto;font-size:.6rem;color:var(--mu)">${v.risk_level}</span>
    </div>`).join('');
  document.getElementById('sug').style.display='block';
});
document.addEventListener('click',e=>{
  if(!e.target.closest('.sw')) document.getElementById('sug').style.display='none';
});

async function selectV(name){
  document.getElementById('sug').style.display='none';
  document.getElementById('srch').value=name;
  const v=villages.find(x=>x.name===name);
  if(!v) return;
  map.flyTo([v.lat,v.lon],13,{duration:1.2});
  placeRing(v.lat,v.lon,v.risk_level);
  showLoading();
  await loadFull(v.lat,v.lon,name);
}

async function refreshAll(){
  await fetch('/api/refresh',{method:'POST'});
  setTimeout(()=>{
    Object.values(markers).forEach(({marker})=>map.removeLayer(marker));
    markers={}; villages=[];
    loadVillages();
  },2500);
}

loadVillages();
setInterval(updateDistrict,60000);
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    print(f"\n  Shimla Landslide Susceptibility Dashboard (v3 — All Fixes Applied)")
    print(f"  Open: http://localhost:{port}\n")
    threading.Thread(target=lambda: (
        __import__('step16_map_detection').load_unet(),
        __import__('step16_map_detection').load_rf(),
    ), daemon=True).start()
    threading.Thread(target=get_village_risks, daemon=True).start()
    app.run(host="0.0.0.0", port=port, debug=False)
