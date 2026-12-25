"""일봉 데이터를 받아 site/index.html 생성. `python build.py --sample` 은 가짜 데이터 미리보기."""
import sys, datetime as dt, pathlib
import numpy as np, pandas as pd

WATCH = ["ABCL", "MRVL", "PLTR", "TQQQ", "MRNA"]          # 관심종목: 여기만 고치면 됩니다
MACRO = {"QQQ": "QQQ", "^VIX": "VIX", "^TNX": "미 10년물", "DX-Y.NYB": "달러인덱스"}

def fetch(sym):
    import yfinance as yf
    d = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=False)
    return d[["High", "Low", "Close"]].dropna()

def sample(sym):
    r = np.random.default_rng(sum(map(ord, sym)))
    c = 100 * np.exp(np.cumsum(r.normal(0, .025, 300)))
    return pd.DataFrame({"High": c * 1.015, "Low": c * .985, "Close": c},
                        index=pd.bdate_range(end="2026-12-24", periods=300))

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

def judge(d):
    x = d.iloc[-1]
    up = x.Close > x.ma100
    t = (12, 22, -100, 36) if up else (2, 15, -130, 28)
    buy = sum([x.pb <= t[0], x.k <= t[1], x.cci <= t[2], x.rsi <= t[3]])
    sell = sum([x.pb >= 96, x.k >= 88, x.cci >= 140, x.rsi >= 75])
    if buy == 4: verdict, color = "매수 조건 충족 · 검토", "#3ddc97"
    elif sell >= 3: verdict, color = "과열 · 분할매도 검토", "#ff6b6b"
    else: verdict, color = "관망", "#f5a623"
    first = min(x.dn, x.Close)
    second = min(d.Low.tail(60).min(), first - x.atr)
    levels = [("1차 매수", first), ("2차 매수", second), ("손절", second - .5 * x.atr),
              ("1차 목표", d.High.tail(20).max()), ("2차 목표", d.High.tail(60).max())]
    return dict(x=x, up=up, buy=buy, sell=sell, verdict=verdict, color=color, levels=levels)

def chart(d, n=120):
    v = d.tail(n)
    cols = [("Close", "#e8ecf5"), ("ma20", "#22d3ee"), ("ma60", "#a78bfa"), ("ma100", "#f5a623")]
    lo = min(v[[c for c, _ in cols]].min().min(), v.dn.min()); hi = max(v[[c for c, _ in cols]].max().max(), v.up.max())
    def pts(col):
        return " ".join(f"{i/(len(v)-1)*320:.1f},{150-(y-lo)/(hi-lo)*140:.1f}" for i, y in enumerate(v[col]) if pd.notna(y))
    lines = "".join(f'<polyline fill="none" stroke="{k}" stroke-width="1.4" points="{pts(c)}"/>' for c, k in cols + [("up", "#4a5570"), ("dn", "#4a5570")])
    return (f'<svg viewBox="0 0 320 160">{lines}</svg><div class="s">{v.index[0]:%m/%d}~{v.index[-1]:%m/%d} · 흰색 종가 · '
            '<span style="color:#22d3ee">20일</span> · <span style="color:#a78bfa">60일</span> · <span style="color:#f5a623">100일</span></div>')

def card(sym, d):
    j = judge(d); x = j["x"]; chg = (x.Close / d.Close.iloc[-2] - 1) * 100
    lv = "".join(f'<div class="b"><span class="s">{n}</span><b>${v:,.2f}</b><span class="s">{(v/x.Close-1)*100:+.1f}%</span></div>' for n, v in j["levels"])
    warn = '<div class="s">⚠ 3배 레버리지: 장기 보유 시 변동성 손실에 유의</div>' if sym == "TQQQ" else ""
    return f'''<section style="border-left:4px solid {j["color"]}">
<h2>{sym} <b>${x.Close:,.2f}</b> <small style="color:{'#ff6b6b' if chg>=0 else '#5b9dff'}">{chg:+.2f}%</small></h2>
<h3 style="color:{j["color"]}">{j["verdict"]}</h3>
<div class="s">{'100일선 위 (눌림 기준)' if j["up"] else '100일선 아래 (패닉 기준)'} · 매수 {j["buy"]}/4 · 과열 {j["sell"]}/4 · 기준일 {d.index[-1]:%Y-%m-%d}</div>
<div class="g">{lv}</div>{chart(d)}
<div class="s">RSI {x.rsi:.0f} · %K {x.k:.0f} · CCI {x.cci:.0f} · %B {x.pb:.0f}</div>{warn}</section>'''

def main():
    is_sample = "--sample" in sys.argv
    get = sample if is_sample else fetch
    cards, ok = [], 0
    for s in WATCH:
        try:
            d = indicators(get(s))
            if len(d) < 120: raise ValueError("데이터 부족")
            cards.append(card(s, d)); ok += 1
        except Exception as e:
            print(s, e); cards.append(f"<section><h2>{s}</h2>데이터를 받지 못했습니다</section>")
    if not ok: sys.exit("모든 종목 수신 실패: 기존 페이지 유지")
    macro = ""
    for s, name in MACRO.items():
        try:
            d = get(s); c = d.Close
            macro += f'<div class="b"><span class="s">{name}</span><b>{c.iloc[-1]:,.2f}</b><span class="s">{(c.iloc[-1]/c.iloc[-2]-1)*100:+.2f}% · {d.index[-1]:%m/%d}</span></div>'
        except Exception as e:
            print(s, e)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    banner = '<section style="background:#5a1d24"><b>샘플 화면: 모든 가격은 가짜 데이터입니다</b></section>' if is_sample else ""
    html = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>내 관심종목</title><style>
body{{margin:0;background:#080b12;color:#e8ecf5;font:15px -apple-system,sans-serif;padding:12px;max-width:520px;margin:auto}}
section{{background:#121826;border-radius:14px;padding:14px;margin-bottom:12px}}h1{{font-size:20px}}h2{{margin:0;font-size:18px}}h3{{margin:8px 0 2px}}
.s{{color:#8a94ab;font-size:12px}}.g{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin:10px 0}}
.b{{background:#1a2233;border-radius:8px;padding:8px;display:flex;flex-direction:column}}svg{{width:100%}}</style></head><body>
<h1>내 관심종목</h1><div class="s">갱신 {now:%Y-%m-%d %H:%M} KST</div>{banner}<div class="g">{macro}</div>{"".join(cards)}
<div class="s">가격 기준은 지표로 기계 계산한 참고값이며 아직 백테스트 전입니다. 투자 권유가 아닙니다.</div></body></html>'''
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(html, encoding="utf-8")
    print("ok", ok)

if __name__ == "__main__":
    main()
