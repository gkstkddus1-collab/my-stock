"""일봉 데이터를 받아 site/index.html 생성. `python build.py --sample` 은 가짜 데이터 미리보기."""
import sys, json, datetime as dt, pathlib
import numpy as np, pandas as pd

WATCH = ["ABCL", "MRVL", "PLTR", "TQQQ", "MRNA"]          # 관심종목: 여기만 고치면 됩니다
MARKET = {"^KS11": "코스피", "^KQ11": "코스닥", "^IXIC": "나스닥", "^GSPC": "S&P 500",
          "^VIX": "VIX", "DX-Y.NYB": "달러인덱스", "^TNX": "미 10년물", "BTC-USD": "비트코인", "KRW=X": "원/달러"}

FOMC = ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"]  # 발표일(미국), 연준 2026-11-12 공지 기준
EVENTS = []   # 직접 추가: [["2027-03-15", "MRNA", "임상 발표"], ...]

def fundamentals(sym, sample_mode):
    if sym == "TQQQ": return None
    if sample_mode:
        i = {"revenueGrowth": .31, "totalRevenue": 8e8, "totalCash": 9e8, "totalDebt": 2e8, "freeCashflow": -1.5e8,
             "marketCap": 5e9, "priceToSalesTrailing12Months": 6.2, "forwardPE": None}
    else:
        import yfinance as yf
        i = yf.Ticker(sym).info
    keys = ["revenueGrowth", "totalRevenue", "totalCash", "totalDebt", "freeCashflow", "marketCap", "priceToSalesTrailing12Months", "forwardPE"]
    return {k: i.get(k) for k in keys}

def earnings(sym, sample_mode):
    if sym == "TQQQ": return None
    if sample_mode: return "2027-02-10"
    import yfinance as yf
    today = dt.date.today()
    days = [x for x in (yf.Ticker(sym).calendar or {}).get("Earnings Date", []) if x >= today]
    return str(min(days)) if days else None

def screen(sample_mode):
    """매출 성장 확인 + $2~20 후보"""
    if sample_mode:
        return [{"sym": "SAMPLE", "name": "가짜 회사", "price": 12.3, "cap": 9e8, "g": .42, "ps": 4.1, "fcf": -3e7}]
    import yfinance as yf
    Q = yf.EquityQuery
    q = Q("and", [Q("eq", ["region", "us"]), Q("btwn", ["intradayprice", 2, 20]),
                  Q("gt", ["quarterlyrevenuegrowth.quarterly", 25]), Q("gt", ["totalrevenues1yrgrowth.lasttwelvemonths", 20]),
                  Q("gt", ["totalrevenues.lasttwelvemonths", 100000000]), Q("gt", ["intradaymarketcap", 300000000]),
                  Q("gt", ["avgdailyvol3m", 500000]), Q("is-in", ["exchange", "NMS", "NYQ", "NGM", "NCM"])])
    out = []
    for r in yf.screen(q, size=40, sortField="intradaymarketcap", sortAsc=False)["quotes"]:
        sym = r["symbol"]
        if sym in WATCH: continue
        try: i = yf.Ticker(sym).info
        except Exception: continue
        out.append({"sym": sym, "name": r.get("shortName", ""), "price": r.get("regularMarketPrice"), "cap": r.get("marketCap"),
                    "g": i.get("revenueGrowth"), "ps": i.get("priceToSalesTrailing12Months"), "fcf": i.get("freeCashflow")})
        if len(out) == 15: break
    return out

def fetch(sym):
    import yfinance as yf
    d = yf.Ticker(sym).history(period="5y", interval="1d", auto_adjust=False)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    d.index = d.index.tz_localize(None)
    return d

def sample(sym):
    r = np.random.default_rng(sum(map(ord, sym)))
    c = 100 * np.exp(np.cumsum(r.normal(0, .022, 1250)))
    o = c * (1 + r.normal(0, .008, 1250))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.012, "Low": np.minimum(o, c) * .988,
                         "Close": c, "Volume": r.integers(1e6, 5e7, 1250)},
                        index=pd.bdate_range(end="2026-12-24", periods=1250))

def indicators(d):
    d = d.copy(); c, h, l = d.Close, d.High, d.Low
    for n in (20, 60, 100): d[f"ma{n}"] = c.rolling(n).mean()
    sd = c.rolling(20).std(ddof=0)
    d["up"], d["dn"] = d.ma20 + 2 * sd, d.ma20 - 2 * sd
    d["pb"] = (c - d.dn) / (d.up - d.dn) * 100
    diff = c.diff()
    g = diff.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    s = (-diff.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = 100 * g / (g + s)
    d["k"] = (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()) * 100
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    d["cci"] = (tp - tp.rolling(20).mean()) / (.015 * mad)
    pc = c.shift()
    d["atr"] = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    return d

def conditions(d):
    """날짜별 매수/과열 조건 충족 개수 (100일선 위=눌림 기준, 아래=패닉 기준)"""
    up = d.Close > d.ma100
    pick = lambda a, b: np.where(up, a, b)
    buy = ((d.pb <= pick(12, 2)).astype(int) + (d.k <= pick(22, 15)) + (d.cci <= pick(-100, -130)) + (d.rsi <= pick(36, 28)))
    sell = (d.pb >= 96).astype(int) + (d.k >= 88) + (d.cci >= 140) + (d.rsi >= 75)
    return buy.where(d.ma100.notna(), 0), sell.where(d.ma100.notna(), 0)

def events(mask, gap=10):
    out, last = [], -10**9
    for i, m in enumerate(mask):
        if m and i - last >= gap: out.append(i); last = i
    return out

def backtest(d, buy, sell, hold=20):
    c, lo = d.Close.to_numpy(), d.Low.to_numpy()
    n = len(c); start = 100
    fwd = np.array([c[i + hold] / c[i] - 1 for i in range(start, n - hold)])
    def stat(idx):
        idx = [i for i in idx if start <= i < n - hold]
        if not idx: return {"n": 0}
        r = np.array([c[i + hold] / c[i] - 1 for i in idx])
        dd = min(lo[i + 1:i + hold + 1].min() / c[i] - 1 for i in idx)
        return {"n": len(idx), "win": float((r > 0).mean() * 100), "avg": float(r.mean() * 100), "dd": float(dd * 100)}
    return {"buy4": stat(events(buy == 4)), "buy3": stat(events(buy >= 3)), "sell": stat(events(sell >= 3)),
            "base": {"n": len(fwd), "win": float((fwd > 0).mean() * 100), "avg": float(fwd.mean() * 100)},
            "from": f"{d.index[start]:%Y-%m}"}

def clip(v): return int(round(max(0, min(100, v))))

def mood(q, vix):
    """자체 계산 시장 심리 0(공포)~100(탐욕): 나스닥 모멘텀, VIX, RSI, 52주 위치"""
    c = q.Close
    parts = {"모멘텀(125일선 대비)": clip(50 + (c.iloc[-1] / c.tail(125).mean() - 1) * 500),
             "변동성(VIX 1년 순위)": clip((vix.Close.tail(252) > vix.Close.iloc[-1]).mean() * 100),
             "RSI": clip(indicators(q).rsi.iloc[-1]),
             "52주 범위 위치": clip((c.iloc[-1] - c.tail(252).min()) / (c.tail(252).max() - c.tail(252).min()) * 100)}
    return {"score": clip(np.mean(list(parts.values()))), "parts": parts}

def stock(sym, d, macro_score):
    d = indicators(d); buy, sell = conditions(d); x = d.iloc[-1]; c = float(x.Close)
    b, s = int(buy.iloc[-1]), int(sell.iloc[-1]); up = bool(c > x.ma100)
    week = d.Close.resample("W-FRI").last(); w20 = week.rolling(20).mean()
    first = min(x.dn, c); second = min(d.Low.tail(60).min(), first - x.atr); stop = second - .5 * x.atr
    t1, t2 = d.High.tail(20).max(), d.High.tail(60).max()
    lo60, hi60 = d.Low.tail(60).min(), d.High.tail(60).max()
    vr = x.Volume / d.Volume.tail(20).mean() if d.Volume.tail(20).mean() else 0
    scores = {"추세 추종": clip(25 * sum([c > x.ma20, c > x.ma60, c > x.ma100, week.iloc[-1] > w20.iloc[-1]])),
              "평균 회귀·역발상": clip(100 - (x.rsi + x.k + max(0, min(100, x.pb))) / 3),
              "가격 위치·거래량": clip((c - lo60) / (hi60 - lo60) * 70 + min(vr, 2) * 15),
              "매크로·리스크": macro_score}
    total = clip(np.mean(list(scores.values())))
    if b == 4: verdict = ["매수 조건 충족 · 검토", "#3ddc97"]
    elif s >= 3: verdict = ["과열 · 분할매도 검토", "#ff6b6b"]
    elif b == 3: verdict = ["매수 조건 근접 · 대기", "#22d3ee"]
    else: verdict = ["관망", "#f5a623"]
    th = (12, 22, -100, 36) if up else (2, 15, -130, 28)
    checks = [["볼린저 %B", x.pb, f"≤ {th[0]}", x.pb <= th[0]], ["스토캐스틱 %K", x.k, f"≤ {th[1]}", x.k <= th[1]],
              ["CCI(20)", x.cci, f"≤ {th[2]}", x.cci <= th[2]], ["RSI(14)", x.rsi, f"≤ {th[3]}", x.rsi <= th[3]]]
    sig = [[f"{d.index[i]:%Y-%m-%d}", "매수" if buy.iloc[i] == 4 else "과열", float(d.Close.iloc[i]), (c / d.Close.iloc[i] - 1) * 100]
           for i in sorted(events(buy == 4) + events(sell >= 3))[-6:]][::-1]
    v = d.tail(250)
    bars = [[f"{i:%y/%m/%d}"] + [None if pd.isna(r[k]) else round(float(r[k]), 2) for k in ("Open", "High", "Low", "Close", "ma20", "ma60", "ma100", "up", "dn", "rsi")] for i, r in v.iterrows()]
    return {"sym": sym, "date": f"{d.index[-1]:%Y-%m-%d}", "price": c, "chg": (c / d.Close.iloc[-2] - 1) * 100,
            "ohlv": [float(x.Open), float(x.High), float(x.Low), float(x.Volume), float(vr)],
            "verdict": verdict, "up": up, "buy": b, "sell": s, "total": total, "scores": scores, "atr": float(x.atr / c * 100),
            "levels": [float(v) for v in (first, second, stop, t1, t2)],
            "ma100": float(x.ma100), "w20": float(w20.iloc[-1]), "hi52": float(d.High.tail(252).max()),
            "checks": [[a, float(v_), t_, bool(ok)] for a, v_, t_, ok in checks], "signals": sig,
            "bt": backtest(d, buy, sell), "bars": bars}

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return round(float(o), 3) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    return o

def main():
    is_sample = "--sample" in sys.argv
    get = sample if is_sample else fetch
    raw, market = {}, []
    for s, name in MARKET.items():
        try:
            d = get(s); raw[s] = d; c = d.Close
            market.append([name, c.iloc[-1], (c.iloc[-1] / c.iloc[-2] - 1) * 100, f"{d.index[-1]:%m/%d}"])
        except Exception as e:
            print(s, e)
    env, senti = [], None
    try:
        q, vix = raw["^IXIC"], raw["^VIX"]
        senti = mood(q, vix)
        env = [["VIX 22 미만", bool(vix.Close.iloc[-1] < 22)], ["나스닥 100일선 위", bool(q.Close.iloc[-1] > q.Close.tail(100).mean())]]
        if "^TNX" in raw: env.append(["미 10년물 4.5% 미만", bool(raw["^TNX"].Close.iloc[-1] < 4.5)])
        if "DX-Y.NYB" in raw: env.append(["달러인덱스 106 미만", bool(raw["DX-Y.NYB"].Close.iloc[-1] < 106)])
    except Exception as e:
        print("macro", e)
    macro_score = clip(100 * np.mean([ok for _, ok in env])) if env else 50
    stocks, failed = [], []
    for s in WATCH:
        try:
            d = get(s)
            if len(d) < 260: raise ValueError("데이터 부족")
            item = stock(s, d, macro_score)
            for key, fn in (("fund", fundamentals), ("earn", earnings)):
                try: item[key] = fn(s, is_sample)
                except Exception as e: print(s, key, repr(e)); item[key] = None
            stocks.append(item)
        except Exception as e:
            print(s, repr(e)); failed.append(s)
    if not stocks: sys.exit("모든 종목 수신 실패: 기존 페이지 유지")
    try: picks = screen(is_sample)
    except Exception as e: print("screen", repr(e)); picks = None
    today = f"{dt.date.today():%Y-%m-%d}"
    events = [[d, "시장", "FOMC 금리 발표 (한국은 다음 날 새벽)"] for d in FOMC] + EVENTS
    events += [[x["earn"], x["sym"], "실적 발표 예정"] for x in stocks if x.get("earn")]
    events = sorted(e for e in events if e[0] >= today)[:10]
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    data = clean({"now": f"{now:%Y-%m-%d %H:%M}", "sample": is_sample, "market": market, "env": env,
                  "senti": senti, "picks": picks, "events": events, "stocks": stocks, "failed": failed})
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(PAGE.replace("__DATA__", blob), encoding="utf-8")
    print("ok", len(stocks), "failed", failed)

PAGE = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>내 관심종목</title><style>
body{margin:0 auto;background:#080b12;color:#e8ecf5;font:14px -apple-system,sans-serif;padding:12px;max-width:560px}
section{background:#121826;border:1px solid #1f2940;border-radius:16px;padding:14px;margin-bottom:12px}
h2{margin:0 0 10px;font-size:15px;color:#aab3c8}.s{color:#8a94ab;font-size:12px}
.g{display:grid;gap:6px}.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:1fr 1fr 1fr}
.b{background:#1a2233;border-radius:10px;padding:9px;display:flex;flex-direction:column;gap:2px}.b b{font-size:16px}
.tabs{display:flex;gap:6px;overflow-x:auto;padding:4px 0 10px;position:sticky;top:0;background:#080b12}
button{background:#121826;color:#e8ecf5;border:1px solid #2a3553;border-radius:20px;padding:8px 14px;font-size:13px}
button.on{background:#33291a;border-color:#a87b24;color:#ffd28a}
.u{color:#ff6b6b}.d{color:#5b9dff}.bar{height:6px;background:#26304a;border-radius:3px}.bar i{display:block;height:6px;border-radius:3px;background:#f5a623}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:6px 3px;border-bottom:1px solid #222c44;text-align:right}td:first-child,th:first-child{text-align:left}
svg{width:100%}input{width:100%;box-sizing:border-box;background:#0d1220;color:#fff;border:1px solid #2a3553;border-radius:8px;padding:8px}</style></head><body><div id="app"></div>
<script>const D=__DATA__;
let cur=0,per=120;
const $=(n,p=2)=>n==null?'-':n.toLocaleString('en-US',{minimumFractionDigits:p,maximumFractionDigits:p});
const pct=n=>n==null?'-':`<span class="${n>=0?'u':'d'}">${n>=0?'+':''}${n.toFixed(2)}%</span>`;
const box=(a,b,c='')=>`<div class="b"><span class="s">${a}</span><b>${b}</b><span class="s">${c}</span></div>`;
const meter=(n,v)=>`<div style="margin:8px 0"><div style="display:flex;justify-content:space-between"><span>${n}</span><b>${v}</b></div><div class="bar"><i style="width:${v}%"></i></div></div>`;
const sec=(t,h)=>`<section>${t?`<h2>${t}</h2>`:''}${h}</section>`;
const store={get(k){try{return localStorage.getItem(k)||''}catch(e){return''}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
function chart(s){
 const v=s.bars.slice(-per),W=340,H=210,L=s.levels;
 const all=v.flatMap(r=>[r[2],r[3],r[8],r[9]]).concat([L[0],L[3]]).filter(x=>x!=null);
 const lo=Math.min(...all),hi=Math.max(...all),x=i=>i/v.length*290+2,y=p=>H-8-(p-lo)/(hi-lo)*(H-16),w=Math.max(1,290/v.length*.7);
 let g=v.map((r,i)=>{const c=r[4]>=r[1]?'#ff5a6e':'#3f86ff';return `<line x1="${x(i)+w/2}" x2="${x(i)+w/2}" y1="${y(r[2])}" y2="${y(r[3])}" stroke="${c}"/><rect x="${x(i)}" y="${y(Math.max(r[1],r[4]))}" width="${w}" height="${Math.max(1,Math.abs(y(r[1])-y(r[4])))}" fill="${c}"/>`}).join('');
 const line=(k,c)=>`<polyline fill="none" stroke="${c}" stroke-width="1.2" points="${v.map((r,i)=>r[k]==null?'':x(i)+w/2+','+y(r[k])).join(' ')}"/>`;
 g+=line(5,'#22d3ee')+line(6,'#a78bfa')+line(7,'#f5a623')+line(8,'#56617d')+line(9,'#56617d');
 [[L[0],'#3ddc97','매수'],[L[3],'#ff9f43','목표']].forEach(([p,c,n])=>g+=`<line x1="0" x2="294" y1="${y(p)}" y2="${y(p)}" stroke="${c}" stroke-dasharray="4 3"/><text x="297" y="${y(p)+3}" fill="${c}" font-size="9">${n} ${p.toFixed(0)}</text>`);
 const ry=q=>60-q*.55;
 const rsi=`<line x1="0" x2="294" y1="${ry(70)}" y2="${ry(70)}" stroke="#7a3040" stroke-dasharray="3 3"/><line x1="0" x2="294" y1="${ry(30)}" y2="${ry(30)}" stroke="#2c4a7a" stroke-dasharray="3 3"/><polyline fill="none" stroke="#f5a623" points="${v.map((r,i)=>r[10]==null?'':x(i)+','+ry(r[10])).join(' ')}"/><text x="297" y="14" fill="#8a94ab" font-size="9">RSI</text>`;
 return `<div style="display:flex;gap:6px">${[60,120,250].map(n=>`<button class="${per==n?'on':''}" onclick="per=${n};draw()">${n}일</button>`).join('')}</div>
 <svg viewBox="0 0 ${W} ${H}">${g}</svg><svg viewBox="0 0 ${W} 62">${rsi}</svg><div class="s">${v[0][0]}~${v.at(-1)[0]} · <span style="color:#22d3ee">20일</span> <span style="color:#a78bfa">60일</span> <span style="color:#f5a623">100일</span> · 회색 볼린저(20,2)</div>`}
function size(s){
 const cap=+store.get('cap'),risk=+store.get('risk')||1,max=+store.get('max')||20,q=+store.get('q_'+s.sym),a=+store.get('a_'+s.sym);
 let out='총 투자금을 넣으면 계산합니다.';
 const [e,,stop]=s.levels;
 if(cap>0){const byRisk=Math.floor(cap*risk/100/(e-stop)),byMax=Math.floor(cap*max/100/e),n=Math.max(0,Math.min(byRisk,byMax));
  out=`1차 매수가 기준 <b>${n.toLocaleString()}주</b> ($${$(n*e,0)}) 이하 · 손절 시 손실 $${$(n*(e-stop),0)}`;
  if(q>0){const w=q*s.price/cap*100;out+=`<br>현재 비중 <b>${w.toFixed(1)}%</b>${w>max?' <span class="u">⚠ 최대 비중 초과</span>':''}`}}
 if(q>0&&a>0)out+=`<br>평가손익 $${$((s.price-a)*q,0)} (${pct((s.price/a-1)*100)})`;
 const f=(k,n)=>`<label class="s">${n}<input type="number" inputmode="decimal" value="${store.get(k)}" onchange="store.set('${k}',this.value);draw()"></label>`;
 return `<div class="g g3">${f('cap','총 투자금($)')}${f('risk','1회 손실한도(%) 기본1')}${f('max','종목 최대(%) 기본20')}</div><div class="g g2">${f('q_'+s.sym,'보유수량')}${f('a_'+s.sym,'평단($)')}</div><p>${out}</p><div class="s">입력값은 이 기기에만 저장되고 GitHub에 올라가지 않습니다.</div>`}
function draw(){
 const s=D.stocks[cur],L=s.levels,p=s.price,dist=v=>pct((v/p-1)*100);
 let h=`<div class="tabs">${D.stocks.map((t,i)=>`<button class="${i==cur?'on':''}" onclick="cur=${i};draw()">${t.sym}</button>`).join('')}</div>`;
 if(D.sample)h+=sec('','<b class="u">샘플 화면: 모든 가격은 가짜 데이터입니다</b>');
 if(D.failed.length)h+=sec('',`<span class="u">수신 실패: ${D.failed.join(', ')}</span>`);
 h+=`<section style="border-left:4px solid ${s.verdict[1]}"><div class="s">3초 판단 · ${s.date}</div><div style="display:flex;justify-content:space-between;align-items:center"><b style="font-size:21px;color:${s.verdict[1]}">${s.verdict[0]}</b><b style="font-size:30px">${s.total}<small class="s">/100</small></b></div>
 <div class="s">매수조건 ${s.buy}/4 · 과열 ${s.sell}/4 · ${s.up?'100일선 위(눌림 기준)':'100일선 아래(패닉 기준)'}</div>
 <div style="font-size:30px;margin:10px 0"><b>$${$(p)}</b> <small style="font-size:15px">${pct(s.chg)}</small></div>
 <div class="s">시가 ${$(s.ohlv[0])} · 고가 ${$(s.ohlv[1])} · 저가 ${$(s.ohlv[2])} · 거래량 ${$(s.ohlv[3]/1e6,1)}M (20일 평균의 ${$(s.ohlv[4],1)}배)</div>
 ${s.sym=='TQQQ'?'<div class="s u">3배 레버리지: 장기 보유 시 변동성 손실에 유의</div>':''}${s.up?'':'<div class="s u">100일선 아래: 물타기 주의</div>'}</section>`;
 h+=sec('🎯 가격 기준',`<div class="g g2">${box('1차 매수','$'+$(L[0]),dist(L[0]))}${box('2차 매수','$'+$(L[1]),dist(L[1]))}${box('1차 목표(20일 고점)','$'+$(L[3]),dist(L[3]))}${box('2차 목표(60일 고점)','$'+$(L[4]),dist(L[4]))}${box('손절','$'+$(L[2]),dist(L[2]))}${box('손익비',L[0]>L[2]?'1 : '+((L[3]-L[0])/(L[0]-L[2])).toFixed(1):'-','1차 매수가 진입 시')}</div>
 <div class="s" style="margin-top:8px">100일선 $${$(s.ma100)} · 20주선 $${$(s.w20)} · 52주 고점 대비 ${pct((p/s.hi52-1)*100)} · ATR ${$(s.atr,1)}%</div>`);
 const f=s.fund,M=v=>v==null?'-':'$'+(Math.abs(v)>=1e9?$(v/1e9,1)+'B':$(v/1e6,0)+'M'),G=v=>v==null?'-':pct(v*100);
 if(f){const run=f.freeCashflow<0&&f.totalCash?f.totalCash/-f.freeCashflow:null;
  h+=sec('🏢 기업 체력',`<div class="g g3">${box('매출 성장(전년 동기)',G(f.revenueGrowth))}${box('연 매출',M(f.totalRevenue))}${box('시가총액',M(f.marketCap))}${box('현금',M(f.totalCash))}${box('부채',M(f.totalDebt))}${box('잉여현금흐름',M(f.freeCashflow),run?`현금 약 ${$(run,1)}년치`:'')}${box('PSR',$(f.priceToSalesTrailing12Months,1))}${box('선행 PER',$(f.forwardPE,1))}</div><div class="s">매출은 마일스톤 같은 일회성 수익에 크게 흔들릴 수 있습니다(특히 바이오).</div>`)}
 else if(s.sym!='TQQQ')h+=sec('🏢 기업 체력','<div class="s">데이터를 받지 못했습니다</div>');
 h+=sec('📅 다가오는 일정',`<table>${D.events.map(e=>`<tr><td>${e[0]}</td><td>${e[1]}</td><td>${e[2]}</td></tr>`).join('')}</table><div class="s">실적일은 바뀔 수 있습니다. 임상 일정은 자동 수집되지 않습니다.</div>`);
 h+=sec('📈 차트',chart(s));
 h+=sec('✔ 매수 조건 점검',`<table>${s.checks.map(c=>`<tr><td>${c[0]}</td><td>${$(c[1],1)}</td><td>기준 ${c[2]}</td><td>${c[3]?'✅':'—'}</td></tr>`).join('')}</table><div class="s">과열: %B≥96, %K≥88, CCI≥140, RSI≥75 중 3개 이상</div>`);
 h+=sec('🧭 4관점 스코어카드',Object.entries(s.scores).map(([n,v])=>meter(n,v)).join('')+'<div class="s">추세=20·60·100일선과 20주선 위 개수 / 역발상=RSI·%K·%B가 낮을수록 높음 / 가격=60일 범위 위치+거래량 / 매크로=시장환경 충족 비율</div>');
 const b=s.bt,row=(n,r)=>`<tr><td>${n}</td><td>${r.n}</td><td>${r.n?$(r.win,0)+'%':'-'}</td><td>${r.n?pct(r.avg):'-'}</td><td>${r.dd!=null?$(r.dd,0)+'%':'-'}</td></tr>`;
 h+=sec(`🧪 백테스트: 신호 후 20거래일 (${b.from}~)`,`<table><tr><th>구분</th><th>횟수</th><th>상승확률</th><th>평균</th><th>최악 하락</th></tr>${row('매수 4/4',b.buy4)}${row('매수 3/4 이상',b.buy3)}${row('과열 신호 후',b.sell)}${row('아무 날(비교)',b.base)}</table>
 <div class="s">매수 신호는 '아무 날'보다 높아야 의미가 있습니다. 횟수 30회 미만이면 참고만 하세요. 수수료·세금 미반영.</div>`);
 h+=sec('🕘 최근 신호',s.signals.length?`<table>${s.signals.map(g=>`<tr><td>${g[0]}</td><td>${g[1]}</td><td>$${$(g[2])}</td><td>이후 ${pct(g[3])}</td></tr>`).join('')}</table>`:'<div class="s">신호 없음</div>');
 h+=sec('💰 비중 계산기',size(s));
 h+=sec('🔍 신규 후보: $2~20 + 매출 성장',D.picks==null?'<div class="s">검색 실패</div>':D.picks.length?`<table><tr><th>종목</th><th>주가</th><th>매출성장</th><th>PSR</th><th>현금흐름</th></tr>${D.picks.map(c=>`<tr><td><b>${c.sym}</b><br><span class="s">${String(c.name).slice(0,18).replace(/</g,'')}</span></td><td>$${$(c.price)}</td><td>${c.g==null?'-':pct(c.g*100)}</td><td>${$(c.ps,1)}</td><td>${c.fcf==null?'-':c.fcf>0?'흑자':'<span class="d">적자</span>'}</td></tr>`).join('')}</table><div class="s">조건: 분기 매출 +25%↑, 연 매출 +20%↑·$100M↑, 시총 $300M↑, 거래량 50만주↑. 추천이 아니라 조사 대상 목록입니다.</div>`:'<div class="s">조건에 맞는 종목 없음</div>');
 h+=sec('🌐 시장 환경',`<div class="g g3">${D.market.map(m=>box(m[0],$(m[1]),pct(m[2])+' · '+m[3])).join('')}</div><p>${D.env.map(e=>`${e[1]?'✅':'⚠️'} ${e[0]}`).join('<br>')}</p>`);
 if(D.senti)h+=sec('😨 시장 심리 (자체 계산, CNN 지수 아님)',meter(D.senti.score<25?'극단 공포':D.senti.score<45?'공포':D.senti.score<56?'중립':D.senti.score<76?'탐욕':'극단 탐욕',D.senti.score)+Object.entries(D.senti.parts).map(([n,v])=>meter(n,v)).join(''));
 h+=`<div class="s">갱신 ${D.now} KST · 데이터 Yahoo Finance · 기계 계산 참고값이며 투자 권유가 아닙니다.</div>`;
 document.getElementById('app').innerHTML=h}
draw();</script></body></html>'''

if __name__ == "__main__":
    main()
