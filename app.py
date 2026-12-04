"""Private dashboard (Streamlit). Reads output/*.json|csv produced by the daily run.
Contains NO API keys: it only displays files."""
import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Stock research", layout="wide")
st.caption("Research tool, not financial advice.")

LABELS = {"invest_now": "✅ Invest now", "wait": "⏳ Wait", "avoid": "⛔ Avoid",
          "no_recommendation": "⚪ No recommendation", "no_ai": "⚪ Data only"}

tab1, tab2, tab3 = st.tabs(["Recommendations", "Log", "Calibration"])

with tab1:
    path = "output/latest.json"
    if not os.path.exists(path):
        st.info("No data yet. Run the daily workflow on GitHub (Actions tab).")
    else:
        d = json.load(open(path))
        st.title(f"Recommendations - {d['date']}")
        if not d["results"]:
            st.write("No stock showed an unusual move today.")
        for r in d["results"]:
            f, sz = r.get("features", {}), r.get("sizing", {})
            head = f"{r['ticker']}  {LABELS.get(r['decision'], r['decision'])}  {r.get('confidence', '')}  {r.get('horizon', '')}"
            with st.expander(head, expanded=r["decision"] == "invest_now"):
                if r.get("reason"):
                    st.warning(r["reason"])
                if f.get("last_price"):
                    c = st.columns(4)
                    c[0].metric("Price", f"{f['last_price']:.2f}", f"{(f.get('ret_1d') or 0):+.1%}")
                    c[1].metric("From 52w high", f"{f['dd_from_52w_high']:.0%}")
                    c[2].metric("Volatility", f"{f['vol_ann']:.0%}")
                    c[3].metric("Suggested amount", f"${sz.get('amount_usd', 0):,.0f}")
                if r.get("triggers"):
                    st.write("**Why now:** " + "; ".join(r["triggers"]))
                if sz.get("math"):
                    st.caption("Sizing: " + sz["math"] + (f" | stop ~{sz['stop_price']}" if sz.get("stop_price") else ""))
                for title, key in (("Bull case", "bull"), ("Bear case", "bear")):
                    if r.get(key):
                        st.write(f"**{title}**")
                        for p in r[key]:
                            st.write(f"- {p['text']}  `{', '.join(p['evidence'])}`")
                for title, key in (("Main risk", "main_risk"), ("What would change my mind", "change_my_mind"),
                                   ("Better entry", "entry_condition")):
                    if r.get(key):
                        st.write(f"**{title}:** {r[key]}")
                sk = r.get("skeptic")
                if sk:
                    st.write(f"**Skeptic ({sk.get('strength')}):** " + "; ".join(x["text"] for x in sk.get("flaws", [])))
                if r.get("notes"):
                    st.caption("Notes: " + "; ".join(r["notes"]))
                br = r.get("base_rate", {})
                if br.get("stats"):
                    st.write(f"**History - {br['label']}:**")
                    st.dataframe(pd.DataFrame(br["stats"]).T)
                if r.get("evidence"):
                    with st.expander("Evidence used"):
                        for k, v in r["evidence"].items():
                            st.write(f"`{k}` {v}")

with tab2:
    if os.path.exists("output/log.csv"):
        st.dataframe(pd.read_csv("output/log.csv").sort_values("date", ascending=False), use_container_width=True)
    else:
        st.info("The log fills after the first run.")

with tab3:
    if os.path.exists("output/calibration.json"):
        st.dataframe(pd.read_json("output/calibration.json"), use_container_width=True)
        st.caption("Does High confidence beat SPY more often than Low? If not, confidence means nothing yet.")
    else:
        st.info("Calibration appears after enough days pass (5/21/63 trading days).")
