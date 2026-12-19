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
    .layout {{ max-width: 1220px; margin: 24px auto; padding: 0 16px; display: grid; grid-template-columns: 270px 1fr; gap: 20px; align-items: start; }}
    .sidebar {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; position: sticky; top: 16px; }}
    .sidebar h2 {{ margin: 0 0 6px; font-size: 1rem; color: #f8fafc; }}
    .rate-meta {{ font-size: 0.75rem; color: #94a3b8; margin-bottom: 12px; }}
    .rate-list {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }}
    .rate-item {{ display: flex; justify-content: space-between; align-items: center; background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; font-size: 0.9rem; }}
    .rate-pair {{ font-weight: 700; color: #38bdf8; }}
    .rate-val {{ font-variant-numeric: tabular-nums; color: #f8fafc; }}
    .rate-btn {{ margin-top: 12px; width: 100%; background: #0ea5e9; color: #0f172a; border: none; border-radius: 6px; padding: 8px; font-weight: 700; cursor: pointer; }}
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
    @media (max-width: 860px) {{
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
    <aside class="sidebar" aria-label="為替レート">
      <h2>為替レート（TradingView）</h2>
      <div class="tradingview-widget-container">
        <div class="tradingview-widget-container__widget"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-market-quotes.js" async>
        {
          "width": "100%",
          "height": 420,
          "symbolsGroups": [
            {
              "name": "FX",
              "symbols": [
                { "name": "FX:USDJPY", "displayName": "USD/JPY" },
                { "name": "FX:EURJPY", "displayName": "EUR/JPY" },
                { "name": "FX:GBPJPY", "displayName": "GBP/JPY" },
                { "name": "FX:AUDJPY", "displayName": "AUD/JPY" }
              ]
            }
          ],
          "showSymbolLogo": true,
          "isTransparent": true,
          "colorTheme": "dark",
          "locale": "ja"
        }
        </script>
      </div>
    </aside>
    <main>
      <div class="grid">
        {cards if cards else "<p>現在表示できるニュースがありません。</p>"}
      </div>
    </main>
  </div>
  <footer>
    <p>※本ページは公開RSSをAIで自動要約したものです。レートは外部APIの参考値であり、投資判断・取引は自己責任で行ってください。</p>
  </footer>
  <script>
    const PAIRS = ["USD", "EUR", "GBP", "AUD", "CHF", "CAD"];
    async function loadRates() {{
      const metaEl = document.getElementById("rate-meta");
      const listEl = document.getElementById("rate-list");
      try {{
        const res = await fetch(`https://api.frankfurter.app/latest?from=JPY&to=${{PAIRS.join(",")}}`);
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        const rows = PAIRS.map((code) => {{
          const perJpy = data.rates?.[code];
          const val = perJpy ? (1 / perJpy).toFixed(2) : "--";
          return `<li class="rate-item"><span class="rate-pair">${{code}}/JPY</span><span class="rate-val">${{val}} 円</span></li>`;
        }}).join("");
        listEl.innerHTML = rows;
        metaEl.textContent = `基準日: ${{data.date}} / 画面取得: ${{new Date().toLocaleTimeString("ja-JP")}}`;
      }} catch (e) {{
        metaEl.textContent = "レート取得に失敗しました（時間をおいて再試行）";
      }}
    }}
    loadRates();
    setInterval(loadRates, 300000);
  </script>
</body>
</html>
"""
    os.makedirs("docs", exist_ok=True)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(page)
