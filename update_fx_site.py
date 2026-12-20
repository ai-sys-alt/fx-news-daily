import datetime as dt
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
# update_fx_site.py をリポジトリ直下に配置する前提（scripts/ 配下なら .parent.parent に変更）
ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
HISTORY_DIR = DOCS / "history"

PAIRS = ["USD/JPY", "EUR/JPY", "EUR/USD", "GBP/JPY"]
RSS_FEEDS = [
    ("Investing.com", "https://www.investing.com/rss/news_1.rss"),
    ("ForexCrunch", "https://www.forexcrunch.com/feed"),
]

# 主要イベントカレンダー（必要に応じて年次で更新・追記する固定ガード表：MM-DD -> 名称）
MAJOR_EVENTS_MMDD = {
    "01-09": "US NFP (参考)",
    "01-13": "US CPI (参考)",
    "01-28": "FOMC (参考)",
    "02-06": "US NFP (参考)",
    "02-11": "US CPI (参考)",
    "03-06": "US NFP (参考)",
    "03-11": "US CPI (参考)",
    "03-18": "FOMC (参考)",
    "04-03": "US NFP (参考)",
    "04-10": "US CPI (参考)",
    "05-01": "US NFP (参考)",
    "05-06": "FOMC (参考)",
    "05-12": "US CPI (参考)",
    "06-05": "US NFP (参考)",
    "06-10": "US CPI (参考)",
    "06-17": "FOMC (参考)",
    "07-02": "US NFP (参考)",
    "07-14": "US CPI (参考)",
    "07-29": "FOMC (参考)",
    "08-07": "US NFP (参考)",
    "08-12": "US CPI (参考)",
    "09-04": "US NFP (参考)",
    "09-10": "US CPI (参考)",
    "09-16": "FOMC (参考)",
    "10-02": "US NFP (参考)",
    "10-13": "US CPI (参考)",
    "10-28": "FOMC (参考)",
    "11-06": "US NFP (参考)",
    "11-10": "US CPI (参考)",
    "12-04": "US NFP (参考)",
    "12-09": "US CPI (参考)",
    "12-16": "FOMC (参考)",
}

HIGH_IMPACT_KEYWORDS = [
    "fomc", "fed", "powell", "cpi", "nfp", "nonfarm", "payroll",
    "boj", "ueda", "ecb", "lagarde", "rate hike", "rate cut",
    "intervention", "geopolitical", "war", "sanction", "emergency",
]

CAUTION_KEYWORDS = [
    "inflation", "gdp", "pmi", "retail sales", "treasury", "yield",
    "volatility", "tariff", "speech", "hawkish", "dovish",
]

EXCLUDED_MODEL_TOKENS = (
    "tts",
    "audio",
    "embedding",
    "imagen",
    "veo",
    "live",
    "aqa",
    "image",
)


def fetch_rss_items(limit_per_feed: int = 8) -> list[dict]:
    items = []
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; FXNewsBot/1.0; +https://github.com/)",
        "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    }
    for source, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            for elem in root.findall(".//item")[:limit_per_feed]:
                title = (elem.findtext("title") or "").strip()
                link = (elem.findtext("link") or "").strip()
                pub = (elem.findtext("pubDate") or "").strip()
                if title:
                    items.append({"source": source, "title": title, "link": link, "pub": pub})
        except Exception as e:
            print(f"[WARN] RSS fetch failed ({source}): {e}")
    return items


def list_gemini_models(api_key: str) -> list[str]:
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = []
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods", [])
            name = m.get("name", "").replace("models/", "")
            lower = name.lower()
            if "generateContent" not in methods or "gemini" not in lower:
                continue
            if any(tok in lower for tok in EXCLUDED_MODEL_TOKENS):
                continue
            models.append(name)
        print(f"[INFO] Text Gemini candidates: {models[:8]}")
        return models
    except Exception as e:
        print(f"[WARN] ListModels failed: {e}")
        return []


def call_gemini_with_retry(prompt: str, max_retries: int = 2) -> dict | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    discovered = list_gemini_models(api_key)

    candidates = []
    for m in [env_model, "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3-flash-preview"]:
        if m and m not in candidates:
            candidates.append(m)
    for m in discovered:
        if m not in candidates:
            candidates.append(m)

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    body = json.dumps(payload).encode("utf-8")

    for model in candidates[:5]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    parsed["_model"] = model
                    return parsed
            except urllib.error.HTTPError as e:
                if e.code in (400, 404):
                    print(f"[WARN] Gemini {e.code} for model={model}, skipping model")
                    break
                wait = min(20, 3 * (2 ** attempt))
                print(f"[WARN] Gemini ({model}) attempt {attempt + 1}/{max_retries} failed: {e} (sleep {wait}s)")
                time.sleep(wait)
            except Exception as e:
                if "timed out" in str(e).lower():
                    print(f"[WARN] Gemini ({model}) timeout on attempt {attempt + 1}/{max_retries}: {e}")
                    break
                wait = min(20, 3 * (2 ** attempt))
                print(f"[WARN] Gemini ({model}) attempt {attempt + 1}/{max_retries} failed: {e} (sleep {wait}s)")
                time.sleep(wait)
    return None


def rule_based_layer(items: list[dict], now_jst: dt.datetime) -> dict:
    corpus = " ".join(x["title"].lower() for x in items)
    high_hits = [k for k in HIGH_IMPACT_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", corpus)]
    caution_hits = [k for k in CAUTION_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", corpus)]

    # 第1層: 曜日・時間帯・イベントカレンダーガード
    weekend_pause = now_jst.weekday() == 5 and now_jst.hour >= 7
    sunday_gap_caution = now_jst.weekday() == 6 and now_jst.hour >= 18
    mmdd = now_jst.strftime("%m-%d")
    event_name = MAJOR_EVENTS_MMDD.get(mmdd)

    base_score = 20 + len(high_hits) * 18 + len(caution_hits) * 7
    if event_name:
        base_score = max(base_score, 72)
    if sunday_gap_caution:
        base_score = max(base_score, 48)
    if weekend_pause:
        base_score = max(base_score, 85)
    base_score = min(base_score, 95)

    reasons = []
    if weekend_pause:
        reasons.append("週末クローズ帯のためEA稼働停止を優先")
    if sunday_gap_caution:
        reasons.append("週明け窓開け警戒帯（日曜18時以降）のため慎重判定")
    if event_name:
        reasons.append(f"固定カレンダー警戒日: {event_name}")
    if high_hits:
        reasons.append(f"重要イベント/警戒ワード検知: {', '.join(high_hits[:4])}")
    if caution_hits:
        reasons.append(f"ボラ注意ワード: {', '.join(caution_hits[:3])}")
    if not reasons:
        reasons.append("直近ヘッドラインの重大イベント検知なし")

    return {"base_score": base_score, "reasons": reasons}


def score_to_stance(score: int) -> str:
    if score >= 70:
        return "PAUSE"
    if score >= 42:
        return "CAUTION"
    return "NORMAL"


def load_previous_json(path: Path, default: dict) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def build_track_record() -> dict:
    files = sorted(HISTORY_DIR.glob("*.json"))[-30:]
    counts = {"NORMAL": 0, "CAUTION": 0, "PAUSE": 0}
    scores = []
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            pairs = data.get("pairs") or {}
            usd = pairs.get("USD/JPY") or {}
            stance = usd.get("stance")
            if stance in counts:
                counts[stance] += 1
            if isinstance(usd.get("risk_score"), (int, float)):
                scores.append(float(usd["risk_score"]))
        except Exception:
            continue

    total = sum(counts.values())
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
    record = {
        "days_sampled": total,
        "stance_counts": counts,
        "avg_risk_score_usdjpy": avg_score,
        "pause_rate_pct": round((counts["PAUSE"] / total) * 100, 1) if total else 0.0,
    }
    (DOCS / "track_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    now_jst = dt.datetime.now(JST)
    date_str = now_jst.strftime("%Y-%m-%d")
    signal_path = DOCS / "signal.json"
    prev_signal = load_previous_json(signal_path, {})

    items = fetch_rss_items()
    layer12 = rule_based_layer(items, now_jst)

    headlines_txt = "\n".join(f"- [{x['source']}] {x['title']}" for x in items[:8])
    prompt = (
        "以下の為替ヘッドラインを分析し、ナンピン・レンジ系EAの運用リスクをJSONで返してください。\n"
        '出力形式: {"summary_ja": ["要約3点"], "pair_adjust": {"USD/JPY": 0, "EUR/JPY": 0, "EUR/USD": 0, "GBP/JPY": 0}, "note_ja": "1文"}\n'
        f"ヘッドライン:\n{headlines_txt}"
    )
    llm = call_gemini_with_retry(prompt)

    prev_summary = prev_signal.get("summary_ja") if isinstance(prev_signal.get("summary_ja"), list) else []
    llm_summary = (llm or {}).get("summary_ja") if isinstance((llm or {}).get("summary_ja"), list) else []

    summary_ja = llm_summary or [x["title"] for x in items[:3]] or prev_summary or layer12["reasons"]
    if not summary_ja:
        summary_ja = ["RSS取得待ちのためルール判定のみで更新中"]

    pair_adjust = (llm or {}).get("pair_adjust") if isinstance((llm or {}).get("pair_adjust"), dict) else {}
    if llm and llm.get("note_ja"):
        note_ja = f"Gemini補助（{llm.get('_model', 'auto')}）: {llm['note_ja']}"
    elif items:
        note_ja = "LLM補助はフォールバック中（RSS見出し＋ルール判定で算出）"
    else:
        note_ja = "RSS/LLMともフォールバック中（ルール判定ベースで算出）"

    pairs_out = {}
    for pair in PAIRS:
        raw_adj = pair_adjust.get(pair, 0)
        try:
            adj = int(raw_adj)
        except (TypeError, ValueError):
            adj = 0
        adj = max(-15, min(20, adj))

        score = max(5, min(98, layer12["base_score"] + adj))
        stance = score_to_stance(score)
        pair_reasons = list(layer12["reasons"])
        if pair.endswith("JPY") and any(
            k in " ".join(layer12["reasons"]).lower() for k in ["boj", "ueda", "intervention"]
        ):
            score = min(98, score + 8)
            stance = score_to_stance(score)
            pair_reasons.append("円関連ヘッドラインの感応度を加算")
        pairs_out[pair] = {
            "stance": stance,
            "risk_score": score,
            "regime": "HIGH_VOL" if stance == "PAUSE" else ("TREND_WATCH" if stance == "CAUTION" else "RANGE_OK"),
            "reasons": pair_reasons[:3],
        }

    news_out = items[:12] if items else (prev_signal.get("news") or [])

    signal_payload = {
        "updated_at": now_jst.isoformat(),
        "ea_profile": "grid_range_conservative",
        "note_ja": note_ja,
        "summary_ja": summary_ja[:5],
        "pairs": pairs_out,
        "news": news_out,
    }

    signal_path.write_text(json.dumps(signal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (HISTORY_DIR / f"{date_str}.json").write_text(
        json.dumps(signal_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    track_record = build_track_record()
    render_index_html(signal_payload, track_record)


def render_index_html(payload: dict, track_record: dict) -> None:
    updated = html.escape(payload["updated_at"][:16].replace("T", " "))
    note = html.escape(payload["note_ja"])
    summary_lis = "\n".join(f"<li>{html.escape(str(s))}</li>" for s in payload["summary_ja"])
    news_cards = "\n".join(
        f'<article class="news-card"><div class="meta">{html.escape(n.get("source", ""))}</div>'
        f'<a href="{html.escape(n.get("link", "#"))}" target="_blank" rel="noopener">{html.escape(n.get("title", ""))}</a></article>'
        for n in payload["news"]
    )
    signal_json_str = json.dumps(payload["pairs"], ensure_ascii=False)
    cnt = track_record["stance_counts"]
    tr_html = (
        f"直近{track_record['days_sampled']}日（USD/JPY基準）: "
        f"🟢 NORMAL {cnt['NORMAL']} / 🟡 CAUTION {cnt['CAUTION']} / 🔴 PAUSE {cnt['PAUSE']} "
        f"（停止率 {track_record['pause_rate_pct']}% / 平均スコア {track_record['avg_risk_score_usdjpy']}）"
    )

    template = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FX EA Stance & News</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  .layout {{ display: grid; grid-template-columns: 280px 1fr; min-height: 100vh; }}
  aside {{ background: #1e293b; padding: 16px; border-right: 1px solid #334155; }}
  main {{ padding: 20px; max-width: 1100px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 16px; }}
  .chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 999px; background: #0f172a; border: 1px solid #475569; cursor: pointer; font-size: 13px; }}
  .chip.active {{ border-color: #38bdf8; }}
  .chip button {{ background: none; border: none; color: #94a3b8; cursor: pointer; padding: 0; }}
  .stance-box {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .news-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 10px; }}
  .news-card a {{ color: #7dd3fc; text-decoration: none; }}
  .meta {{ font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}
  .cta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 16px; }}
  .cta-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; font-size: 13px; }}
  footer {{ margin-top: 28px; font-size: 12px; color: #94a3b8; border-top: 1px solid #334155; padding-top: 12px; }}
  @media (max-width: 820px) {{ .layout {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="layout">
  <aside>
    <h2>通貨ピン止め＆判定</h2>
    <div id="picker"></div>
    <button id="addBtn" type="button" style="margin-top:8px;width:100%;padding:8px;">選択を追加</button>
    <div id="pinnedChips" class="chips"></div>
    <div id="stanceDetail" class="stance-box"></div>
    <div class="stance-box">
      <strong>検証ログ（蓄積中）</strong>
      <div class="meta" style="margin-top:6px;">{html.escape(tr_html)}</div>
    </div>
  </aside>
  <main>
    <h1>EA稼働・停止判定ダッシュボード</h1>
    <div class="meta">更新: {updated} JST ｜ {note}</div>
    <div id="tvContainer" style="height:360px;margin:14px 0;"></div>
    <section class="stance-box">
      <strong>本日の要約</strong>
      <ul>{summary_lis}</ul>
    </section>
    <section>{news_cards}</section>
    <section class="cta-grid">
      <div class="cta-card"><strong>判定基準（ナンピン・レンジ系）</strong><br>🟢 NORMAL（〜41） / 🟡 CAUTION（42〜69） / 🔴 PAUSE（70〜）</div>
      <div class="cta-card"><strong>運用環境・VPS枠</strong><br>常時稼働EA向けのVPS・検証口座リンクをここに配置予定</div>
      <div class="cta-card"><strong>通知・会員導線枠</strong><br>日次ダイジェスト／Discord通知プランの案内枠</div>
    </section>
    <footer>
      ※本ツールはEA運用リスクの参考情報（投資助言ではありません）。最終判断は自己責任で行ってください。
    </footer>
  </main>
</div>
<script src="https://s3.tradingview.com/tv.js"></script>
<script>
const PAIRS = {signal_json_str};
const STORAGE_KEY = "fx_pinned_pairs_v1";
const TV_MAP = {{ "USD/JPY": "FX_IDC:USDJPY", "EUR/JPY": "FX_IDC:EURJPY", "EUR/USD": "FX_IDC:EURUSD", "GBP/JPY": "FX_IDC:GBPJPY" }};
const BADGE = {{ NORMAL: "🟢", CAUTION: "🟡", PAUSE: "🔴" }};

let pinned = JSON.parse(localStorage.getItem(STORAGE_KEY) || '["USD/JPY","EUR/JPY","EUR/USD"]');
let activePair = pinned[0] || "USD/JPY";

function renderPicker() {{
  const el = document.getElementById("picker");
  el.innerHTML = Object.keys(PAIRS).map(p =>
    `<label style="display:block;margin:4px 0;"><input type="checkbox" value="${{p}}" ${{pinned.includes(p) ? "checked" : ""}}> ${{p}}</label>`
  ).join("");
}}

function renderChart(pair) {{
  const box = document.getElementById("tvContainer");
  box.innerHTML = '<div id="tv_widget" style="height:100%;"></div>';
  new TradingView.widget({{
    autosize: true,
    symbol: TV_MAP[pair] || "FX_IDC:USDJPY",
    interval: "60",
    timezone: "Asia/Tokyo",
    theme: "dark",
    style: "1",
    container_id: "tv_widget"
  }});
}}

function renderStance(pair) {{
  const info = PAIRS[pair];
  const el = document.getElementById("stanceDetail");
  if (!info) return;
  el.innerHTML = `<div><strong>${{BADGE[info.stance] || ""}} ${{pair}}：${{info.stance}}</strong>（スコア ${{info.risk_score}}）</div>` +
    `<ul style="margin:6px 0 0 18px;padding:0;">${{info.reasons.map(r => `<li>${{r}}</li>`).join("")}}</ul>`;
}}

function renderChips() {{
  const el = document.getElementById("pinnedChips");
  el.innerHTML = pinned.map(p => {{
    const st = PAIRS[p]?.stance || "CAUTION";
    return `<span class="chip ${{p === activePair ? "active" : ""}}" data-pair="${{p}}">${{BADGE[st]}} ${{p}}<button type="button" data-remove="${{p}}">×</button></span>`;
  }}).join("");
  el.querySelectorAll(".chip").forEach(chip => {{
    chip.addEventListener("click", (e) => {{
      if (e.target.dataset.remove) {{
        pinned = pinned.filter(x => x !== e.target.dataset.remove);
        if (activePair === e.target.dataset.remove) activePair = pinned[0] || "USD/JPY";
        localStorage.setItem(STORAGE_KEY, JSON.stringify(pinned));
        renderAll();
        return;
      }}
      activePair = chip.dataset.pair;
      renderAll();
    }});
  }});
}}

function renderAll() {{
  renderPicker();
  renderChips();
  renderStance(activePair);
  renderChart(activePair);
}}

document.getElementById("addBtn").addEventListener("click", () => {{
  const checked = [...document.querySelectorAll("#picker input:checked")].map(i => i.value);
  pinned = checked.length ? checked : ["USD/JPY"];
  if (!pinned.includes(activePair)) activePair = pinned[0];
  localStorage.setItem(STORAGE_KEY, JSON.stringify(pinned));
  renderAll();
}});

renderAll();
</script>
</body>
</html>"""
    (DOCS / "index.html").write_text(template, encoding="utf-8")


if __name__ == "__main__":
    main()
