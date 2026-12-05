"""
Экспорт интерактивного просмотрщика разметок (один HTML-файл, без внешних библиотек).

Что показывает: свечи 1h за несколько лет; для каждого из 10 вариантов ZigZag (ТФ × порог × источник —
это и есть «степени» волн) — линии ZigZag по ПОДТВЕРЖДЁННЫМ на момент T пивотам, метки текущей разметки
(0-1-2-3-4), уровни проекций завершения текущей волны, инвалидацию; консенсус-зоны (кластеры уровней разных
вариантов) с числом голосов. Ползунок времени T — перемотка по истории: бары правее T приглушены, чтобы
проверять, подтвердилась ли разметка. Никакого lookahead: всё, что нарисовано на момент T, было известно на T.

Запуск: python3 -m analytics.waves.export_viewer --pair BTC --start 2024-01-01 --out user-data-ai/strategies/elliott/wave_viewer_BTC.html
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.waves.counts import states_from_pivots
from analytics.waves.data import prepare
from analytics.waves.zigzag import zigzag_atr
from analytics.waves.zones import TF_HOURS, VARIANT_SETS


def export(pair: str, start: str, out: Path, set_name: str = "V10") -> None:
    """Собирает данные по паре и пишет HTML."""
    variants = VARIANT_SETS[set_name]
    df1 = prepare(pair, "1h")
    dates1 = df1["date"].to_numpy()
    i_start = int((df1["date"] >= pd.Timestamp(start, tz="UTC")).to_numpy().argmax())
    n = len(df1)
    cache = {"1h": df1}
    var_out = []
    for vid, (tf, thr, src) in enumerate(variants):
        dft = cache.get(tf)
        if dft is None:
            dft = prepare(pair, tf)
            cache[tf] = dft
        piv = zigzag_atr(dft, thr, src)
        tf_dates = dft["date"].to_numpy()
        hours = TF_HOURS[tf]
        pr, kd, ci, ix = piv["price"].to_list(), piv["kind"].to_list(), piv["conf_idx"].to_list(), piv["idx"].to_list()
        # пивоты → индекс 1h (точный бар экстремума внутри бара ТФ), подтверждение → первый 1h-бар после закрытия бара ТФ
        pivots = []
        for j in range(len(piv)):
            i0 = int(np.searchsorted(dates1, tf_dates[ix[j]]))
            i1 = min(n, i0 + hours)
            if src == "close":
                p1h = i1 - 1
            else:
                seg = df1["high"].to_numpy()[i0:i1] if kd[j] == 1 else df1["low"].to_numpy()[i0:i1]
                p1h = i0 + (int(np.argmax(seg)) if kd[j] == 1 else int(np.argmin(seg))) if len(seg) else i0
            known = int(np.searchsorted(dates1, tf_dates[ci[j]] + np.timedelta64(hours, "h")))
            pivots.append([p1h, round(float(pr[j]), 6), int(kd[j]), min(known, n)])
        events = []
        for j in range(1, len(piv)):
            known = pivots[j][3]
            if known >= n:
                break
            sts = states_from_pivots(pr[max(0, j - 4): j + 1], kd[max(0, j - 4): j + 1])
            states = [dict(name=s.name, dir=s.direction, score=round(s.score, 2), proj=[round(float(x), 6) for x in s.proj],
                           inval=round(float(s.inval), 6), n_anchor={"w2": 2, "w3": 3, "w4": 4, "w5": 5}[s.name]) for s in sts]
            events.append(dict(t=known, j=j, states=states))
        var_out.append(dict(id=vid, name=f"{tf} {thr}×ATR {src}", tf=tf, thr=thr, src=src, pivots=pivots, events=events))

    sub = df1.iloc[i_start:]
    data = dict(
        pair=pair, start_idx=i_start,
        ts=[int(x) for x in (sub["date"].astype("int64") // 10**9).to_list()],
        o=[round(float(x), 4) for x in sub["open"]], h=[round(float(x), 4) for x in sub["high"]],
        l=[round(float(x), 4) for x in sub["low"]], c=[round(float(x), 4) for x in sub["close"]],
        atr=[round(float(x), 4) if np.isfinite(x) else 0.0 for x in sub["atr"]],
        variants=var_out,
    )
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__PAIR__", pair)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"{out} — {len(sub)} баров, {sum(len(v['events']) for v in var_out)} событий, {out.stat().st_size / 1e6:.1f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Wave viewer __PAIR__</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#fcfcfb;color:#0b0b0b;font-size:13px}
#top{display:flex;gap:14px;align-items:center;padding:6px 10px;border-bottom:1px solid #e6e5e0;flex-wrap:wrap}
#vars{display:flex;gap:8px;flex-wrap:wrap}
#vars label{display:flex;align-items:center;gap:4px;padding:2px 6px;border:1px solid #e6e5e0;border-radius:4px;cursor:pointer}
.sw{width:14px;height:3px;display:inline-block}
#wrap{position:relative}
canvas{display:block;width:100%;height:calc(100vh - 150px);cursor:crosshair}
#info{padding:6px 10px;font-family:ui-monospace,monospace;font-size:12px;white-space:pre;color:#52514e;max-height:80px;overflow:auto}
input[type=range]{width:520px}
.hint{color:#52514e}
</style></head><body>
<div id="top">
 <b>__PAIR__ 1h · просмотрщик разметок</b>
 <span>T: <input id="slider" type="range" min="0" max="1" value="0"> <span id="tlabel"></span></span>
 <span>голосов ≥ <input id="kmin" type="number" min="1" max="10" value="3" style="width:40px"></span>
 <label><input id="future" type="checkbox" checked> показывать будущее (приглушённо)</label>
 <label><input id="futpiv" type="checkbox"> будущие пивоты</label>
 <label><input id="lines" type="checkbox" checked> уровни вариантов</label>
 <span class="hint">← → бар, Shift+← → сутки, PgUp/PgDn неделя · колесо — зум · перетаскивание — сдвиг</span>
</div>
<div id="top"><span id="vars"></span></div>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="info"></div>
<script>
const D = __DATA__;
const N = D.c.length, S0 = D.start_idx;
const TF_COL = {"1h":"#2a78d6","4h":"#eb6834","1d":"#1baf7a"};
const DASH = {2.0:[], 3.5:[6,3], 5.0:[2,3]};
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let T = Math.min(N-1, 24*40), view = {x0: 0, x1: Math.min(N, 24*60)}, drag = null;
const enabled = D.variants.map(()=>true);
const slider = document.getElementById('slider'); slider.max = N-1; slider.value = T;
const varsEl = document.getElementById('vars');
D.variants.forEach((v,i)=>{ const l=document.createElement('label'); const c=document.createElement('input'); c.type='checkbox'; c.checked=true;
 c.onchange=()=>{enabled[i]=c.checked; draw();}; const sw=document.createElement('span'); sw.className='sw'; sw.style.background=TF_COL[v.tf];
 sw.style.opacity = v.src==='close'?0.5:1; l.append(c, sw, document.createTextNode(`v${i+1} ${v.name}`)); varsEl.append(l); });
function fmt(ts){const d=new Date(ts*1000); return d.toISOString().slice(0,16).replace('T',' ');}
function lo1(i){return i - S0;} // индекс 1h во всём ряду → индекс в экспортированном окне
// активные состояния варианта на момент T (индекс окна): последнее событие с t<=T+S0
function activeEvent(v){ let ev=null; for(const e of v.events){ if(e.t<=T+S0) ev=e; else break; } return ev; }
function clusters(levels,bw){ if(!levels.length) return []; levels.sort((a,b)=>a.p-b.p); const cl=[[levels[0]]];
 for(let i=1;i<levels.length;i++){ const c=cl[cl.length-1]; if(levels[i].p-c[c.length-1].p<=bw) c.push(levels[i]); else cl.push([levels[i]]); }
 return cl.map(c=>({lo:c[0].p,hi:c[c.length-1].p,votes:new Set(c.map(x=>x.v)).size,states:c.map(x=>`v${x.v+1}·${x.s}`)})); }
function draw(){
 const W = cv.width = cv.clientWidth*devicePixelRatio, H = cv.height = cv.clientHeight*devicePixelRatio;
 ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0); const w=cv.clientWidth, h=cv.clientHeight;
 ctx.fillStyle='#fcfcfb'; ctx.fillRect(0,0,w,h);
 const x0=Math.max(0,Math.floor(view.x0)), x1=Math.min(N,Math.ceil(view.x1)); const showFut=document.getElementById('future').checked;
 let ymin=Infinity,ymax=-Infinity; for(let i=x0;i<x1;i++){ if(!showFut && i>T) break; ymin=Math.min(ymin,D.l[i]); ymax=Math.max(ymax,D.h[i]); }
 if(!isFinite(ymin)){ymin=0;ymax=1;} const pad=(ymax-ymin)*0.06; ymin-=pad; ymax+=pad;
 const L=56, R=150, TOP=10, B=28; const px=i=>L+(i-view.x0)/(view.x1-view.x0)*(w-L-R), py=p=>TOP+(ymax-p)/(ymax-ymin)*(h-TOP-B);
 // сетка
 ctx.strokeStyle='#e6e5e0'; ctx.lineWidth=1; ctx.fillStyle='#52514e'; ctx.font='11px system-ui';
 const step=Math.pow(10,Math.floor(Math.log10((ymax-ymin)/6))); const st=[1,2,5].map(k=>k*step).find(s=>(ymax-ymin)/s<=8)||step;
 for(let p=Math.ceil(ymin/st)*st;p<ymax;p+=st){ ctx.beginPath(); ctx.moveTo(L,py(p)); ctx.lineTo(w-R,py(p)); ctx.stroke(); ctx.fillText(p.toFixed(p<10?3:0),4,py(p)+4); }
 const nb=x1-x0; const tstep=nb>2000?24*30:nb>500?24*7:24; for(let i=Math.ceil(x0/tstep)*tstep;i<x1;i+=tstep){ ctx.fillText(fmt(D.ts[i]).slice(0,10),px(i)-30,h-8); }
 // свечи
 const bw=Math.max(1,(w-L-R)/(view.x1-view.x0)*0.7);
 for(let i=x0;i<x1;i++){ if(!showFut && i>T) break; const a=i>T?0.3:1; ctx.globalAlpha=a; const up=D.c[i]>=D.o[i];
  ctx.strokeStyle='#52514e'; ctx.beginPath(); ctx.moveTo(px(i),py(D.h[i])); ctx.lineTo(px(i),py(D.l[i])); ctx.stroke();
  ctx.fillStyle=up?'#ffffff':'#52514e'; const y1=py(Math.max(D.o[i],D.c[i])), y2=py(Math.min(D.o[i],D.c[i]));
  ctx.fillRect(px(i)-bw/2,y1,bw,Math.max(1,y2-y1)); if(bw>2){ctx.strokeRect(px(i)-bw/2,y1,bw,Math.max(1,y2-y1));} }
 ctx.globalAlpha=1;
 // курсор T
 ctx.strokeStyle='#0b0b0b'; ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(px(T),TOP); ctx.lineTo(px(T),h-B); ctx.stroke(); ctx.setLineDash([]);
 // варианты
 const kmin=+document.getElementById('kmin').value, showLines=document.getElementById('lines').checked, showFutPiv=document.getElementById('futpiv').checked;
 const price=D.c[T], atr=D.atr[T]||1; const pool={1:[],[-1]:[]}; const info=[];
 D.variants.forEach((v,vi)=>{ if(!enabled[vi]) return; const col=TF_COL[v.tf]; ctx.strokeStyle=col; ctx.fillStyle=col; ctx.lineWidth=v.src==='close'?1.2:2; ctx.setLineDash(DASH[v.thr]||[]);
  ctx.globalAlpha=v.src==='close'?0.6:1;
  // ZigZag по подтверждённым пивотам
  const known=v.pivots.filter(p=>p[3]<=T+S0); const fut=v.pivots.filter(p=>p[3]>T+S0);
  ctx.beginPath(); let first=true; for(const p of known){ const xi=lo1(p[0]); if(xi<x0-1||xi>x1+1){first=true; continue;} if(first){ctx.moveTo(px(xi),py(p[1])); first=false;} else ctx.lineTo(px(xi),py(p[1])); } ctx.stroke();
  if(showFutPiv && showFut && fut.length){ ctx.globalAlpha=0.35; ctx.setLineDash([2,4]); ctx.beginPath(); const lastK=known[known.length-1]; if(lastK) ctx.moveTo(px(lo1(lastK[0])),py(lastK[1]));
   for(const p of fut){ const xi=lo1(p[0]); if(xi>x1) break; ctx.lineTo(px(xi),py(p[1])); } ctx.stroke(); ctx.globalAlpha=1; }
  ctx.setLineDash([]);
  const ev=activeEvent(v); if(!ev) return;
  // метки: состояние высшего порядка
  const best=ev.states.slice().sort((a,b)=>b.n_anchor-a.n_anchor)[0];
  if(best){ ctx.font='bold 12px system-ui'; for(let k=0;k<best.n_anchor;k++){ const p=v.pivots[ev.j-best.n_anchor+1+k]; if(!p) continue; const xi=lo1(p[0]);
    ctx.globalAlpha=1; ctx.fillText(String(k), px(xi)-4, py(p[1])+(p[2]===1?-8+(-3*vi%9):14+(3*vi%9))); }
   ctx.font='10px system-ui'; const p=v.pivots[ev.j]; ctx.fillText(`v${vi+1} ${best.name}${best.dir===1?'↑':'↓'}`, px(lo1(p[0]))+6, py(p[1])+(p[2]===1?-8:14)); }
  ev.states.forEach(s=>{ const valid = s.dir===1 ? price>s.inval : price<s.inval; if(!valid) return;
   const side = (s.name==='w2'||s.name==='w4') ? s.dir : -s.dir;
   s.proj.forEach(pv=>{ const ahead = side===1 ? pv<price : pv>price; if(!ahead) return; pool[side].push({p:pv,v:vi,s:s.name});
    if(showLines){ ctx.globalAlpha=0.6; ctx.strokeStyle=col; ctx.lineWidth=1; ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(px(T),py(pv)); ctx.lineTo(px(T)+40+8*vi,py(pv)); ctx.stroke();
     ctx.font='9px system-ui'; ctx.fillStyle='#52514e'; ctx.fillText(`v${vi+1}·${s.name}`, px(T)+42+8*vi, py(pv)+3); } });
   info.push(`v${vi+1} ${v.name}: ${s.name}${s.dir===1?'↑':'↓'} score ${s.score} → ${s.proj.map(x=>x.toFixed(2)).join(' / ')} | инвалидация ${s.inval.toFixed(2)}`);
  });
  ctx.globalAlpha=1; });
 // консенсус-зоны
 [1,-1].forEach(side=>{ clusters(pool[side],1.5*atr).forEach(z=>{ if(z.votes<kmin) return; const y1=py(z.hi+0.25*atr), y2=py(z.lo-0.25*atr);
  ctx.fillStyle='#eb6834'; ctx.globalAlpha=0.08+0.05*Math.min(z.votes,6); ctx.fillRect(px(T), y1, w-R-px(T), Math.max(2,y2-y1)); ctx.globalAlpha=1;
  ctx.fillStyle='#eb6834'; ctx.font='bold 11px system-ui'; ctx.fillText(`${z.votes}/${D.variants.length} · ${side===1?'поддержка':'сопротивление'}`, w-R+4, (y1+y2)/2+4); }); });
 document.getElementById('tlabel').textContent = fmt(D.ts[T]) + `  (close ${price})`;
 document.getElementById('info').textContent = info.join('\n');
}
function setT(t){ T=Math.max(0,Math.min(N-1,t)); slider.value=T; if(T<view.x0||T>view.x1){ const span=view.x1-view.x0; view.x0=T-span*0.7; view.x1=T+span*0.3; } draw(); }
slider.oninput=()=>setT(+slider.value);
document.getElementById('kmin').onchange=draw; document.getElementById('future').onchange=draw; document.getElementById('futpiv').onchange=draw; document.getElementById('lines').onchange=draw;
window.addEventListener('keydown',e=>{ const k=e.key; let d=0; if(k==='ArrowLeft') d=-1; if(k==='ArrowRight') d=1; if(k==='PageUp') d=-168; if(k==='PageDown') d=168; if(!d) return; if(e.shiftKey) d*=24; e.preventDefault(); setT(T+d); });
cv.addEventListener('wheel',e=>{ e.preventDefault(); const f=e.deltaY>0?1.15:0.87; const w=cv.clientWidth; const fx=(e.offsetX-56)/(w-56-150); const c=view.x0+(view.x1-view.x0)*fx; let span=(view.x1-view.x0)*f; span=Math.max(48,Math.min(N,span)); view.x0=c-span*fx; view.x1=c+span*(1-fx); draw(); },{passive:false});
cv.addEventListener('mousedown',e=>{drag={x:e.clientX,x0:view.x0,x1:view.x1};});
window.addEventListener('mousemove',e=>{ if(!drag) return; const w=cv.clientWidth; const dx=(e.clientX-drag.x)/(w-56-150)*(drag.x1-drag.x0); view.x0=drag.x0-dx; view.x1=drag.x1-dx; draw(); });
window.addEventListener('mouseup',()=>drag=null); window.addEventListener('resize',draw);
setT(T);
</script></body></html>
"""


def main() -> None:
    """CLI."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="BTC")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--set", default="V10")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"user-data-ai/strategies/elliott/wave_viewer_{args.pair}.html")
    export(args.pair, args.start, out, args.set)


if __name__ == "__main__":
    main()
