import os
import json
import html
import datetime
import feedparser
from google import genai

RSS_FEEDS = [
    {
        "name": "Myfxbook Latest Forex News",
        "url": "https://www.myfxbook.com/rss/latest-forex-news",
    },
    {
        "name": "FXStreet Analysis",
        "url": "https://www.fxstreet.com/rss/analysis",
    },
]

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_ID = "gemini-3.5-flash-lite"
MAX_ITEMS = 12

def fetch_fx_entries():
    entries = []
    for feed in RSS_FEEDS:
        parsed = feedparser.parse(feed["url"])
        for entry in getattr(parsed, "entries", [])[:MAX_ITEMS]:
            entries.append({
                "source": feed["name"],
                "title": entry.get("title", "No Title"),
                "link": entry.get("link", "#"),
                "published": entry.get("published", ""),
                "summary": entry.get("summary", "")[:400],
            })
        if len(entries) >= MAX_ITEMS:
            break
    return entries[:MAX_ITEMS]

def summarize_fx_entries(entries):
    if not entries:
        return []

    prompt = f"""
あなたは外国為替（FX）ニュースの編集者です。
以下の英語/海外RSSデータ（JSON）を読み、日本のトレーダー向けに分かりやすく要約・集約してください。
投資助言や売買推奨は書かないでください。

必ずJSON配列のみを出力してください（Markdownの ``` は付けないこと）。
[
  {{
    "title_ja": "日本語の簡潔な見出し",
    "link": "元のURLをそのまま",
    "source": "情報元名",
    "pairs": "関連通貨ペア（例：USD/JPY, EUR/USD, 全般）",
    "sentiment": "強気 / 弱気 / 中立 / 注目 のいずれか1つ",
    "summary_ja": "要点を1〜2文で簡潔に要約"
  }}
]

データ:
{json.dumps(entries, ensure_ascii=False, indent=2)}
"""
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
    )
    text = (response.text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())

def generate_html(items):
    jst = datetime.timezone(datetime.timedelta(hours=9))
    updated_at = datetime.datetime.now(jst).strftime("%Y/%m/%d %H:%M JST")

    cards = ""
    for item in items:
        title = html.escape(str(item.get("title_ja", "")))
        link = html.escape(str(item.get("link", "#")))
        source = html.escape(str(item.get("source", "")))
        pairs = html.escape(str(item.get("pairs", "全般")))
        sentiment = html.escape(str(item.get("sentiment", "注目")))
        summary = html.escape(str(item.get("summary_ja", "")))

        cards += f"""
        <article class="card">
          <div class="meta">
            <span class="badge">{pairs}</span>
            <span class="tag">{sentiment}</span>
          </div>
          <h2><a href="{link}" target="_blank" rel="noopener noreferrer">{title}</a></h2>
          <p class="summary">{summary}</p>
          <div class="foot">
            <span>出典: {source}</span>
            <a href="{link}" target="_blank" rel="noopener noreferrer">元記事 →</a>
          </div>
        </article>
        """

    page = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>毎朝の為替ニュース自動まとめ</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; line-height: 1.6; }}
    header {{ background: #1e293b; border-bottom: 1px solid #334155; padding: 24px 16px; text-align: center; }}
    header h1 {{ margin: 0 0 6px; font-size: 1.45rem; color: #f8fafc; }}
    header p {{ margin: 0; font-size: 0.88rem; color: #94a3b8; }}
    .layout {{ max-width: 1360px; margin: 24px auto; padding: 0 16px; display: grid; grid-template-columns: 380px 1fr; gap: 20px; align-items: start; }}
    .sidebar {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; position: sticky; top: 16px; min-width: 0; display: flex; flex-direction: column; gap: 14px; }}
    .sidebar h2 {{ margin: 0; font-size: 1rem; color: #f8fafc; }}
    .pin-box {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; }}
    .pin-label {{ font-size: 0.78rem; color: #94a3b8; margin-bottom: 8px; }}
    .pinned-list {{ display: flex; flex-wrap: wrap; gap: 6px; min-height: 32px; margin-bottom: 10px; }}
    .pin-chip {{ display: inline-flex; align-items: center; gap: 6px; background: #0ea5e9; color: #0f172a; font-weight: 700; font-size: 0.8rem; padding: 4px 8px; border-radius: 999px; }}
    .pin-chip button {{ background: transparent; border: none; color: #0f172a; font-weight: 700; cursor: pointer; padding: 0; line-height: 1; }}
    .picker-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-bottom: 10px; }}
    .picker-item {{ display: flex; align-items: center; gap: 6px; font-size: 0.82rem; background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; cursor: pointer; }}
    .picker-item input {{ accent-color: #0ea5e9; }}
    .pin-actions {{ display: flex; gap: 8px; }}
    .btn-primary {{ flex: 1; background: #0ea5e9; color: #0f172a; border: none; border-radius: 6px; padding: 8px 10px; font-weight: 700; cursor: pointer; }}
    .btn-ghost {{ background: #334155; color: #e2e8f0; border: none; border-radius: 6px; padding: 8px 10px; font-size: 0.8rem; cursor: pointer; }}
    .tv-wrap {{ width: 100%; overflow: hidden; border-radius: 8px; }}
    main {{ min-width: 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 16px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; display: flex; flex-direction: column; }}
    .meta {{ display: flex; justify-content: space-between; margin-bottom: 10px; font-size: 0.8rem; }}
    .badge {{ background: #0ea5e9; color: #0f172a; font-weight: 700; padding: 2px 8px; border-radius: 4px; }}
    .tag {{ background: #334155; color: #e2e8f0; padding: 2px 8px; border-radius: 4px; }}
    .card h2 {{ font-size: 1.02rem; margin: 0 0 10px; }}
    .card h2 a {{ color: #f8fafc; text-decoration: none; }}
    .card h2 a:hover {{ text-decoration: underline; }}
    .summary {{ font-size: 0.9rem; color: #cbd5e1; margin: 0 0 14px; flex-grow: 1; }}
    .foot {{ display: flex; justify-content: space-between; font-size: 0.78rem; color: #94a3b8; }}
    .foot a {{ color: #38bdf8; text-decoration: none; }}
    footer {{ text-align: center; padding: 24px 16px; font-size: 0.78rem; color: #64748b; }}
    @media (max-width: 980px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .sidebar {{ position: static; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>毎朝の為替ニュース自動まとめ</h1>
    <p>最終更新: {updated_at}（RSS＋Gemini API自動集約）</p>
  </header>
  <div class="layout">
    <aside class="sidebar" aria-label="為替レートとピン止め">
      <h2>為替ウォッチ（ピン止め）</h2>
      <div class="pin-box">
        <div class="pin-label">ピン止め中（クリックで主チャート切替 / ×で解除）</div>
        <div class="pinned-list" id="pinned-list"></div>
        <div class="picker-grid" id="picker-grid"></div>
        <div class="pin-actions">
          <button class="btn-primary" type="button" id="add-pins-btn">選択を追加</button>
          <button class="btn-ghost" type="button" id="reset-pins-btn">初期値</button>
        </div>
      </div>
      <div class="tv-wrap" id="tv-chart-host"></div>
    </aside>
    <main>
      <div class="grid">
        {cards if cards else "<p>現在表示できるニュースがありません。</p>"}
      </div>
    </main>
  </div>
  <footer>
    <p>※本ページは公開RSSをAIで自動要約したものです。レートはTradingView表示の参考値であり、投資判断・取引は自己責任で行ってください。</p>
  </footer>
  <script>
    const CANDIDATES = [
      {{ symbol: "FX:USDJPY", label: "USD/JPY" }},
      {{ symbol: "FX:EURJPY", label: "EUR/JPY" }},
      {{ symbol: "FX:GBPJPY", label: "GBP/JPY" }},
      {{ symbol: "FX:AUDJPY", label: "AUD/JPY" }},
      {{ symbol: "FX:EURUSD", label: "EUR/USD" }},
      {{ symbol: "FX:GBPUSD", label: "GBP/USD" }},
      {{ symbol: "FX:CHFJPY", label: "CHF/JPY" }},
      {{ symbol: "FX:CADJPY", label: "CAD/JPY" }},
    ];
    const STORAGE_KEY = "fx_pinned_symbols_v1";
    const DEFAULT_PINS = ["FX:USDJPY", "FX:EURJPY"];

    let pinned = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (!Array.isArray(pinned) || pinned.length === 0) pinned = [...DEFAULT_PINS];
    let activeSymbol = pinned[0];

    function savePins() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(pinned));
    }}

    function renderPicker() {{
      const el = document.getElementById("picker-grid");
      el.innerHTML = CANDIDATES.map((c) => {{
        const checked = pinned.includes(c.symbol) ? "checked" : "";
        return `<label class="picker-item"><input type="checkbox" value="${{c.symbol}}" ${{checked}} />${{c.label}}</label>`;
      }}).join("");
    }}

    function renderChart(symbol) {{
      const host = document.getElementById("tv-chart-host");
      host.innerHTML = `
        <div class="tradingview-widget-container">
          <div class="tradingview-widget-container__widget"></div>
        </div>
      `;
      const container = host.querySelector(".tradingview-widget-container");
      const script = document.createElement("script");
      script.type = "text/javascript";
      script.src = "https://s3.tradingview.com/external-embedding/embed-widget-mini-chart.js";
      script.async = true;
      script.text = JSON.stringify({{
        symbol: symbol,
        width: "100%",
        height: 240,
        locale: "ja",
        dateRange: "1D",
        colorTheme: "dark",
        isTransparent: true,
        autosize: false,
        largeChartUrl: ""
      }});
      container.appendChild(script);
    }}

    function renderPinned() {{
      const el = document.getElementById("pinned-list");
      if (!pinned.length) {{
        el.innerHTML = `<span class="pin-label">下から通貨を選んで追加してください</span>`;
        return;
      }}
      el.innerHTML = pinned.map((sym) => {{
        const found = CANDIDATES.find((c) => c.symbol === sym);
        const label = found ? found.label : sym;
        const ring = sym === activeSymbol ? 'style="outline:2px solid #f8fafc;"' : "";
        return `
          <span class="pin-chip" ${{ring}} data-sym="${{sym}}">
            <span style="cursor:pointer;" onclick="selectPin('${{sym}}')">${{label}}</span>
            <button type="button" aria-label="${{label}}を外す" onclick="removePin('${{sym}}')">×</button>
          </span>
        `;
      }}).join("");
    }}

    window.selectPin = function(sym) {{
      activeSymbol = sym;
      renderPinned();
      renderChart(sym);
    }};

    window.removePin = function(sym) {{
      pinned = pinned.filter((s) => s !== sym);
      if (activeSymbol === sym) activeSymbol = pinned[0] || "FX:USDJPY";
      savePins();
      renderPinned();
      renderPicker();
      renderChart(activeSymbol);
    }};

    document.getElementById("add-pins-btn").addEventListener("click", () => {{
      const checked = Array.from(document.querySelectorAll("#picker-grid input:checked")).map((i) => i.value);
      pinned = Array.from(new Set([...pinned, ...checked]));
      if (!pinned.includes(activeSymbol)) activeSymbol = pinned[0] || "FX:USDJPY";
      savePins();
      renderPinned();
      renderChart(activeSymbol);
    }});

    document.getElementById("reset-pins-btn").addEventListener("click", () => {{
      pinned = [...DEFAULT_PINS];
      activeSymbol = pinned[0];
      savePins();
      renderPinned();
      renderPicker();
      renderChart(activeSymbol);
    }});

    renderPinned();
    renderPicker();
    renderChart(activeSymbol);
  </script>
</body>
</html>
"""
    os.makedirs("docs", exist_ok=True)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(page)

if __name__ == "__main__":
    entries = fetch_fx_entries()
    if entries:
        summarized = summarize_fx_entries(entries)
        generate_html(summarized)
        print(f"{len(summarized)}件の為替ニュースを更新しました。")
    else:
        print("RSSからニュースを取得できませんでした。")
