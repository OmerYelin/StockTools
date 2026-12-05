"""Private research dashboard (Streamlit). Reads files produced by the daily GitHub run.
Only secret used: GEMINI_API_KEY (Streamlit Secrets) for the chat tab."""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:  # expose Streamlit Secrets to the stock_tools config
    if "GEMINI_API_KEY" in st.secrets:
        os.environ.setdefault("GEMINI_API_KEY", str(st.secrets["GEMINI_API_KEY"]))
except Exception:
    pass

from stock_tools import analyze, backtest, config, events as ev, features  # noqa: E402

st.set_page_config(page_title="מחקר מניות", layout="wide")
st.markdown("""<style>
.stMarkdown, .stCaption, .stAlert, h1, h2, h3 {direction: rtl; text-align: right;}
</style>""", unsafe_allow_html=True)

OUT = "output"
LABELS = {"invest_now": "✅ להשקיע עכשיו", "wait": "⏳ להמתין", "avoid": "⛔ להימנע",
          "no_recommendation": "⚪ אין המלצה", "no_ai": "⚪ נתונים בלבד"}
CONF_HE = {"Low": "נמוך", "Medium": "בינוני", "High": "גבוה"}
HOR_HE = {"short": "קצר", "medium": "בינוני", "long": "ארוך"}
REGIME_HE = {"risk_on": "🟢 שוק חיובי", "neutral": "🟡 שוק ניטרלי", "risk_off": "🔴 שוק בסיכון", "unknown": "⚪ לא ידוע"}
QLABEL_HE = {"strong": "חזק", "neutral": "ניטרלי", "weak": "חלש"}


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df):
    try:
        st.dataframe(df, width="stretch")
    except TypeError:
        st.dataframe(df, use_container_width=True)


@st.cache_data(ttl=900)
def load_prices():
    p = f"{OUT}/prices.csv"
    if os.path.exists(p):
        return pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    return pd.DataFrame()


def load_json(name):
    p = f"{OUT}/{name}"
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}%}"


prices = load_prices()
latest = load_json("latest.json")
events_now = load_json("events.json")
watch = ([c for c in prices.columns if c not in ev.SECTOR_ETFS and c != "SPY"] if not prices.empty
         else [r["ticker"] for r in latest.get("results", [])])


def need_prices():
    st.info("עדיין אין קובץ מחירים. הרץ את daily-analysis ב-GitHub (Run workflow) ורענן.")


t1, t2, t3, t4, t5, t6 = st.tabs(["המלצות", "גרפים", "Backtest", "אירועים וסקטורים",
                                  "שאל את ה-AI", "יומן וכיול"])

# ---------------------------------------------------------------- recommendations
with t1:
    st.caption("כלי מחקר, לא ייעוץ השקעות.")
    if not latest:
        st.info("עדיין אין נתונים. הרץ את daily-analysis ב-GitHub.")
    else:
        st.title(f"המלצות - {latest['date']}")
        rg = latest.get("regime", {})
        if rg:
            st.info(f"{REGIME_HE.get(rg.get('label'), '')} | SPY מעל ממוצע 200: {rg.get('spy_above_ma200')} | "
                    f"63 ימים: {pct(rg.get('spy_ret_63d'))} | תנודתיות 20 ימים: "
                    f"{(rg.get('spy_vol_20d') or 0):.0%} | מקדם גודל פוזיציה: {rg.get('size_mult')}")
        bud = latest.get("ai_budget")
        if bud:
            st.caption(f"נותחו בעומק ב-AI: {bud['used']} מתוך {bud['of']} מניות (שאר המניות: ציון כמותי בלבד).")
        rows = []
        for r in latest["results"]:
            f, q = r.get("features", {}), r.get("quant", {})
            rows.append({"מניה": r["ticker"], "החלטה": LABELS.get(r["decision"], r["decision"]),
                         "ביטחון": CONF_HE.get(r.get("confidence"), ""), "ציון כמותי": q.get("score"),
                         "21 ימים": pct(f.get("ret_21d")), "מהשיא": pct(f.get("dd_from_52w_high"), 0),
                         "טריגרים": "; ".join(r.get("triggers", []))})
        if rows:
            table(pd.DataFrame(rows))
        for r in latest["results"]:
            f, sz = r.get("features", {}), r.get("sizing", {})
            head = (f"{r['ticker']}  {LABELS.get(r['decision'], r['decision'])}  "
                    f"ביטחון: {CONF_HE.get(r.get('confidence'), '')}  אופק: {HOR_HE.get(r.get('horizon'), '')}")
            with st.expander(head, expanded=r["decision"] == "invest_now"):
                if r.get("reason"):
                    st.warning(r["reason"])
                if f.get("last_price"):
                    c = st.columns(4)
                    c[0].metric("מחיר", f"{f['last_price']:.2f}", pct(f.get("ret_1d")))
                    c[1].metric("מהשיא ל-52 שבועות", pct(f.get("dd_from_52w_high"), 0))
                    c[2].metric("תנודתיות שנתית", f"{f['vol_ann']:.0%}")
                    c[3].metric("סכום מוצע", f"${sz.get('amount_usd', 0):,.0f}")
                q = r.get("quant")
                if q:
                    st.write(f"**ציון כמותי:** {q['score']}/100 ({QLABEL_HE.get(q['label'], q['label'])}) "
                             f"| רכיבים: {q.get('components')}")
                if r.get("triggers"):
                    st.write("**למה עכשיו:** " + "; ".join(r["triggers"]))
                if r.get("priced_in"):
                    st.write(f"**מה כבר מגולם במחיר:** {r['priced_in']}")
                if sz.get("math"):
                    st.caption("חישוב: " + sz["math"] + (f" | סטופ ~{sz['stop_price']}" if sz.get("stop_price") else ""))
                for title, key in (("בעד", "bull"), ("נגד", "bear")):
                    if r.get(key):
                        st.write(f"**{title}**")
                        for p in r[key]:
                            st.write(f"- {p['text']}  `{', '.join(p['evidence'])}`")
                for title, key in (("הסיכון העיקרי", "main_risk"), ("מה ישנה את דעתי", "change_my_mind"),
                                   ("כניסה טובה יותר", "entry_condition")):
                    if r.get(key):
                        st.write(f"**{title}:** {r[key]}")
                sk = r.get("skeptic")
                if sk:
                    st.write(f"**הסקפטיקן ({sk.get('strength')}):** " + "; ".join(x["text"] for x in sk.get("flaws", [])))
                if r.get("notes"):
                    st.caption("הערות: " + "; ".join(r["notes"]))
                br = r.get("base_rate", {})
                if br.get("stats"):
                    st.write(f"**היסטוריה, {br['label']}:**")
                    table(pd.DataFrame(br["stats"]).T)
                if r.get("evidence"):
                    with st.expander("הראיות שנעשה בהן שימוש"):
                        for k, v in r["evidence"].items():
                            st.write(f"`{k}` {v}")

# ---------------------------------------------------------------- charts
with t2:
    if prices.empty or not watch:
        need_prices()
    else:
        c1, c2 = st.columns([2, 1])
        tk = c1.selectbox("מניה", watch)
        rng = c2.selectbox("טווח", ["3 חודשים", "6 חודשים", "שנה", "3 שנים", "הכל"], index=2)
        days = {"3 חודשים": 63, "6 חודשים": 126, "שנה": 252, "3 שנים": 756, "הכל": None}[rng]
        full = prices[tk].dropna()
        view = full.iloc[-days:] if days else full
        f = features.compute(full)
        if f.get("last_price"):
            m = st.columns(5)
            m[0].metric("מחיר", f"{f['last_price']:.2f}", pct(f.get("ret_1d")))
            m[1].metric("5 ימים", pct(f.get("ret_5d")))
            m[2].metric("21 ימים", pct(f.get("ret_21d")))
            m[3].metric("מהשיא", pct(f.get("dd_from_52w_high"), 0))
            m[4].metric("RSI", f"{f['rsi14']:.0f}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view.index, y=view, name="מחיר", line=dict(width=2)))
        for n in (50, 200):
            ma = full.rolling(n).mean().reindex(view.index)
            fig.add_trace(go.Scatter(x=ma.index, y=ma, name=f"ממוצע {n}", line=dict(width=1, dash="dot")))
        fig.update_layout(title=f"{tk}: מחיר וממוצעים נעים", height=420, margin=dict(l=10, r=10, t=40, b=10))
        show(fig)

        a, b = st.columns(2)
        rel = pd.concat([view, prices["SPY"].reindex(view.index)], axis=1).dropna()
        rel = rel / rel.iloc[0] * 100
        fig2 = go.Figure()
        for col in rel.columns:
            fig2.add_trace(go.Scatter(x=rel.index, y=rel[col], name=col))
        fig2.update_layout(title="ביצועים יחסיים מול SPY (בסיס 100)", height=320, margin=dict(l=10, r=10, t=40, b=10))
        with a:
            show(fig2)
        dd = (full / full.rolling(252, min_periods=60).max() - 1).reindex(view.index)
        fig3 = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="ירידה משיא"))
        fig3.update_layout(title="ירידה מהשיא (52 שבועות)", yaxis_tickformat=".0%", height=320,
                           margin=dict(l=10, r=10, t=40, b=10))
        with b:
            show(fig3)
        vol = (full.pct_change().rolling(60).std() * np.sqrt(252)).reindex(view.index)
        fig4 = go.Figure(go.Scatter(x=vol.index, y=vol, name="תנודתיות"))
        fig4.update_layout(title="תנודתיות שנתית (חלון 60 ימים)", yaxis_tickformat=".0%", height=280,
                           margin=dict(l=10, r=10, t=40, b=10))
        show(fig4)

        st.subheader("מתאם בין המניות (120 ימים אחרונים)")
        corr = prices[watch].pct_change().dropna().iloc[-120:].corr()
        figc = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                    colorscale="RdBu", reversescale=True))
        figc.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
        show(figc)
        st.caption("מתאם גבוה אומר שהמניות זזות יחד: פיזור חלש. המערכת מקטינה סכום למניה שמתואמת מעל 0.8 עם הצעה אחרת.")

# ---------------------------------------------------------------- backtest
with t3:
    st.caption("בודק כלל על היסטוריה: קונים אחרי ירידה חדה, יוצאים בסטופ או אחרי תקופת החזקה. "
               "הכניסה בסגירה של היום שאחרי האיתות (בלי הצצה לעתיד).")
    if prices.empty or not watch:
        need_prices()
    else:
        sel = st.multiselect("מניות לבדיקה", watch, default=watch)
        c = st.columns(5)
        drop = c[0].slider("ירידה (%)", 5, 40, 15) / 100
        window = c[1].slider("בתוך כמה ימים", 5, 63, 21)
        hold = c[2].slider("החזקה (ימים)", 5, 252, 63)
        stop = c[3].slider("סטופ (%, 0=בלי)", 0, 30, 15) / 100
        cost = c[4].slider("עלות עסקה (bps)", 0, 50, 10)
        if not sel:
            st.info("בחר לפחות מניה אחת.")
        else:
            trades, s = backtest.run_backtest(prices[sel], prices["SPY"], drop, window, hold, stop, cost, cooldown=window)
            if s.get("n", 0) == 0:
                st.warning("לא נמצאו עסקאות עם ההגדרות האלה.")
            else:
                m = st.columns(6)
                m[0].metric("עסקאות", s["n"])
                m[1].metric("אחוז הצלחה", f"{s['win_rate']:.0%}")
                m[2].metric("תשואה ממוצעת", pct(s["avg_return"]))
                m[3].metric("עודף מול SPY", pct(s["avg_excess_vs_spy"]))
                m[4].metric("ניצחו את SPY", f"{s['beat_spy_rate']:.0%}")
                m[5].metric("ירידה מרבית (בערך)", pct(s["approx_max_drawdown"], 0))
                if s["weak_evidence"]:
                    st.warning("פחות מ-30 עסקאות: ראיה חלשה, אל תסמוך על המספרים.")
                st.caption("שים לב: בדיקה על מניות גדולות של היום מוטה כלפי מעלה (survivorship bias). "
                           "סטופ מחושב לפי סגירה ולא לפי פערי פתיחה.")
                a, b = st.columns(2)
                eq = (1 + 0.10 * trades.sort_values("exit")["ret"]).cumprod()
                fig = go.Figure(go.Scatter(x=trades.sort_values("exit")["exit"], y=eq))
                fig.update_layout(title="עקומת הון משוערת (10% מההון לעסקה)", height=320,
                                  margin=dict(l=10, r=10, t=40, b=10))
                with a:
                    show(fig)
                fig2 = go.Figure(go.Histogram(x=trades["excess"], nbinsx=30))
                fig2.update_layout(title="התפלגות עודף מול SPY לכל עסקה", xaxis_tickformat=".0%", height=320,
                                   margin=dict(l=10, r=10, t=40, b=10))
                with b:
                    show(fig2)
                if s.get("out_of_sample"):
                    ins, oos = s["in_sample"], s["out_of_sample"]
                    st.write(f"**מדגם פנימי מול מחוץ למדגם** (חיתוך בתאריך {s['split_date']}):")
                    table(pd.DataFrame({"פנימי (60% הראשונים)": ins, "מחוץ למדגם (40% האחרונים)": oos}))
                    if oos["avg_excess_vs_spy"] < 0 < ins["avg_excess_vs_spy"]:
                        st.warning("הכלל עבד רק בחלק הראשון: סימן אפשרי ל-overfitting.")
                st.write("**לפי שנה (בדיקת יציבות):**")
                table(pd.DataFrame(s["by_year"]).T)
                st.write("**העסקאות האחרונות:**")
                table(trades.sort_values("entry", ascending=False).head(50))

# ---------------------------------------------------------------- events & sectors
with t4:
    st.subheader("אירועי עולם אחרונים")
    if events_now.get("events"):
        df = pd.DataFrame(events_now["events"])
        df["type"] = df["type"].map(lambda x: ev.TYPE_HE.get(x, x))
        df["sectors_up"] = df["sectors_up"].map(lambda l: ", ".join(ev.SECTOR_HE.get(x, x) for x in l))
        df["sectors_down"] = df["sectors_down"].map(lambda l: ", ".join(ev.SECTOR_HE.get(x, x) for x in l))
        df = df.rename(columns={"date": "תאריך", "importance": "חשיבות", "type": "סוג", "summary_he": "סיכום",
                                "sectors_up": "סקטורים עולים", "sectors_down": "סקטורים יורדים", "headline": "כותרת"})
        table(df[["תאריך", "חשיבות", "סוג", "סיכום", "סקטורים עולים", "סקטורים יורדים", "כותרת"]])
        st.caption("סיווג וההשפעה על סקטורים הם הערכת AI ולא עובדה.")
    else:
        st.info("אין עדיין אירועים מסווגים (דורש מפתח Finnhub ו-Gemini והרצה אחת).")

    if prices.empty:
        need_prices()
    else:
        st.subheader("ביצועי סקטורים מול השוק")
        w = st.radio("חלון", [5, 21, 63], horizontal=True, format_func=lambda x: f"{x} ימי מסחר")
        etfs = [e for e in ev.SECTOR_ETFS if e in prices.columns]
        px = prices[etfs + ["SPY"]].dropna(how="all")
        r = px.iloc[-1] / px.iloc[-1 - w] - 1
        exc = (r[etfs] - r["SPY"]).sort_values()
        fig = go.Figure(go.Bar(x=[ev.SECTOR_HE[e] for e in exc.index], y=exc.values))
        fig.update_layout(title=f"עודף תשואה מול SPY ב-{w} ימים (SPY: {pct(r['SPY'])})", yaxis_tickformat=".1%",
                          height=340, margin=dict(l=10, r=10, t=40, b=10))
        show(fig)

        st.subheader("מעבדת אירועים: איך סקטורים הגיבו בעבר")
        st.caption("הרשימה נכתבה ידנית כנקודת התחלה (תאריכי יום התגובה בשוק). בדוק תאריכים ועדכן ב-stock_tools/events.py. "
                   "מדגם קטן: זה מצביע על דפוס אפשרי, לא על חוק.")
        names = [f"{e['date']} | {ev.TYPE_HE[e['type']]} | {e['name']}" for e in ev.EVENTS]
        choice = st.selectbox("אירוע", names + ["תאריך מותאם אישית"])
        if choice == "תאריך מותאם אישית":
            date = st.date_input("תאריך יום התגובה", value=prices.index[-30].date())
        else:
            date = pd.Timestamp(choice.split(" | ")[0])
        res, spy = ev.reaction(prices, date)
        if res is None:
            st.warning("אין נתונים לתאריך הזה.")
        else:
            win = st.radio("חלון תגובה", list(ev.WINDOWS), horizontal=True, format_func=lambda x: ev.WINDOW_HE[x])
            col = res[win].dropna().sort_values()
            fig = go.Figure(go.Bar(x=[ev.SECTOR_HE[e] for e in col.index], y=col.values))
            fig.update_layout(title=f"עודף מול SPY: {ev.WINDOW_HE[win]} (SPY עצמו: {pct(spy.get(win))})",
                              yaxis_tickformat=".1%", height=340, margin=dict(l=10, r=10, t=40, b=10))
            show(fig)
            tbl = (res * 100).round(2)
            tbl.index = [ev.SECTOR_HE[i] for i in tbl.index]
            tbl.columns = [ev.WINDOW_HE[c] for c in tbl.columns]
            table(tbl)

        st.subheader("לפי סוג אירוע (ממוצע על כל האירועים מהסוג)")
        typ = st.selectbox("סוג", list(ev.TYPE_HE), format_func=lambda x: ev.TYPE_HE[x], index=0)
        agg, n = ev.aggregate(prices, typ)
        if agg is None:
            st.info("אין אירועים מהסוג הזה ברשימה.")
        else:
            if n < 5:
                st.warning(f"רק {n} אירועים: מדגם קטן מאוד.")
            else:
                st.caption(f"{n} אירועים.")
            tbl = (agg * 100).round(2)
            tbl.index = [ev.SECTOR_HE[i] for i in tbl.index]
            tbl.columns = [ev.WINDOW_HE[c] for c in tbl.columns]
            table(tbl)

# ---------------------------------------------------------------- AI chat
SYSTEM = ("אתה עוזר מחקר מניות. ענה בעברית, בקצרה ובבהירות. השתמש רק בנתונים שבהקשר שמסופק. "
          "אם המידע חסר, אמור שאין לך אותו. אל תמציא מספרים ואל תבטיח תשואה. "
          "ציין תמיד את הסיכון העיקרי כשאתה מציע כיוון. זה כלי מחקר ולא ייעוץ השקעות.")


def build_context() -> str:
    lines = [f"תאריך נתונים: {latest.get('date', 'לא ידוע')}"]
    rg = latest.get("regime", {})
    if rg:
        lines.append(f"מצב שוק: {rg.get('label')} (63י {pct(rg.get('spy_ret_63d'))}, תנודתיות 20י {rg.get('spy_vol_20d')})")
    for r in latest.get("results", []):
        f = r.get("features", {})
        line = (f"{r['ticker']}: החלטה={r['decision']}, ביטחון={r.get('confidence')}, אופק={r.get('horizon')}, "
                f"מחיר={f.get('last_price')}, תשואה 5י={pct(f.get('ret_5d'))}, 21י={pct(f.get('ret_21d'))}, "
                f"מהשיא={pct(f.get('dd_from_52w_high'), 0)}, תנודתיות={f.get('vol_ann')}, "
                f"סכום מוצע={r.get('sizing', {}).get('amount_usd')}, ציון כמותי={r.get('quant', {}).get('score')}")
        if r.get("main_risk"):
            line += f", סיכון עיקרי: {r['main_risk']}"
        if r.get("triggers"):
            line += f", טריגרים: {'; '.join(r['triggers'])}"
        if r.get("reason"):
            line += f", הערה: {r['reason']}"
        lines.append(line)
    for e in events_now.get("events", [])[:15]:
        lines.append(f"אירוע ({e['type']}, {e['importance']}): {e['headline']} | עולים: {e['sectors_up']} יורדים: {e['sectors_down']}")
    return "\n".join(lines)[:14000]


with t5:
    st.caption("שואל את Gemini על הנתונים שבדשבורד בלבד. לדוגמה: למה אפל בהמתנה? איזה סיכון הכי גדול? מה השתנה היום?")
    if not config.GEMINI_API_KEY:
        st.warning("חסר GEMINI_API_KEY. ב-Streamlit: Manage app, Settings, Secrets, והוסף: GEMINI_API_KEY = \"המפתח שלך\"")
    elif not latest:
        st.info("עדיין אין נתונים לשאול עליהם.")
    else:
        st.session_state.setdefault("chat", [])
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        q = st.chat_input("שאל על המניות, האירועים או ההמלצות...")
        if q:
            if sum(1 for m in st.session_state.chat if m["role"] == "user") >= 30:
                st.warning("הגעת למגבלת 30 שאלות בסשן הזה (כדי לא לחרוג ממכסת Gemini). רענן את הדף.")
            else:
                st.session_state.chat.append({"role": "user", "content": q})
                history = "\n".join(f"{'משתמש' if m['role'] == 'user' else 'עוזר'}: {m['content']}"
                                    for m in st.session_state.chat[-7:-1])
                prompt = f"הנתונים:\n{build_context()}\n\nשיחה עד כה:\n{history}\n\nשאלה: {q}"
                try:
                    ans = analyze.gemini_text(prompt, SYSTEM)
                except Exception as e:
                    ans = f"שגיאה בפנייה ל-Gemini: {e}"
                st.session_state.chat.append({"role": "assistant", "content": ans})
                st.rerun()

# ---------------------------------------------------------------- log & calibration
with t6:
    st.subheader("יומן המלצות")
    if os.path.exists(f"{OUT}/log.csv"):
        table(pd.read_csv(f"{OUT}/log.csv").sort_values("date", ascending=False))
    else:
        st.info("היומן מתמלא אחרי הריצה הראשונה.")
    st.subheader("כיול: האם רמת הביטחון אומרת משהו?")
    if os.path.exists(f"{OUT}/calibration.json"):
        table(pd.read_json(f"{OUT}/calibration.json"))
        st.caption("האם 'High' מנצח את SPY יותר מ-'Low'? אם לא, הביטחון עדיין לא אומר כלום.")
    else:
        st.info("הכיול מופיע אחרי שעוברים 5/21/63 ימי מסחר מההמלצות הראשונות.")
    st.subheader("כיול הציון הכמותי: האם ציון גבוה באמת מנצח?")
    if os.path.exists(f"{OUT}/calibration_quant.json"):
        table(pd.read_json(f"{OUT}/calibration_quant.json"))
        st.caption("אם 'חזק' לא מנצח את SPY יותר מ'חלש' לאורך זמן, הציון הכמותי לא מוסיף ערך ושווה לשנות משקלים.")
    else:
        st.info("יופיע אחרי שעוברים מספיק ימי מסחר.")
