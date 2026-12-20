import html
import time
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents import AGENTS, risk_level, run_ai, run_demo

st.set_page_config(page_title="FreelanceGuard AI", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ CSS
st.markdown(
    """
<style>
@keyframes fadeUp {from{opacity:0;transform:translateY(24px)} to{opacity:1;transform:translateY(0)}}
@keyframes shimmer {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
@keyframes pulse {0%{box-shadow:0 0 0 0 var(--c)} 70%{box-shadow:0 0 0 18px transparent} 100%{box-shadow:0 0 0 0 transparent}}
@keyframes float {0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)}}
@keyframes grow {from{width:0} }

.hero{background:linear-gradient(120deg,#4f46e5,#7c3aed,#0ea5e9,#4f46e5);background-size:300% 300%;
  animation:shimmer 8s ease infinite;border-radius:20px;padding:34px 30px;color:#fff;margin-bottom:18px}
.hero h1{margin:0;font-size:2.4rem;color:#fff}
.hero p{margin:6px 0 0;opacity:.92;font-size:1.05rem}
.shield{display:inline-block;animation:float 3s ease-in-out infinite}

.agent-card{border-radius:16px;padding:16px 18px;margin-bottom:12px;border:1px solid rgba(128,128,128,.25);
  background:rgba(128,128,128,.06);animation:fadeUp .6s ease both}
.agent-card h4{margin:0 0 4px 0}
.bar{height:9px;border-radius:6px;background:rgba(128,128,128,.25);overflow:hidden;margin:8px 0 10px}
.bar>div{height:100%;border-radius:6px;animation:grow 1.2s ease}
.chip{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.78rem;margin:2px 4px 2px 0;color:#fff}
.chip.red{background:#dc2626}.chip.green{background:#16a34a}

.badge{display:inline-block;padding:10px 26px;border-radius:30px;font-weight:700;font-size:1.3rem;color:#fff;
  animation:pulse 2s infinite;--c:rgba(0,0,0,.25)}
.reply-box{border-left:5px solid #4f46e5;padding:12px 16px;border-radius:8px;background:rgba(79,70,229,.08);animation:fadeUp .8s ease both}
.step{animation:fadeUp .5s ease both;padding:4px 0}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1><span class="shield">🛡️</span> FreelanceGuard AI</h1>
  <p>Multi-agent AI that checks clients, job offers, payments and contracts <b>before</b> you start working.</p>
</div>
""",
    unsafe_allow_html=True,
)

COLORS = {"Low": "#16a34a", "Medium": "#f59e0b", "High": "#ea580c", "Critical": "#dc2626"}
PLATFORMS = ["Upwork", "Fiverr", "Freelancer.com", "LinkedIn", "Direct / Email", "WhatsApp / Telegram"]
PAYMENTS = ["Platform escrow", "PayPal", "Bank transfer (company)", "Personal bank transfer", "Crypto", "Gift cards", "Cheque"]
AGES = ["Less than 1 week", "1-4 weeks", "1-6 months", "Over 6 months"]

SAMPLES = {
    "🚩 Fake job offer": dict(
        msg="URGENT!! Dear freelancer, we need data entry done TODAY ONLY. Pay is $300 per hour, no experience needed. "
            "Please contact me on WhatsApp +1 555 0100. First you must send registration fee $50 for our software. "
            "We will send you a cheque and you refund the extra amount.",
        contract="The Client may terminate this agreement at its sole discretion without payment. Unlimited revisions apply. "
                 "Ownership transfers upon delivery. Payment net 90 days upon client satisfaction.",
        platform="WhatsApp / Telegram", budget=3000, payment="Cheque", acc_age="Less than 1 week",
        verified="No", offplat="Yes", upfront="Yes"),
    "✅ Genuine client": dict(
        msg="Hi, we're a small marketing agency and need a 5-page WordPress site. Budget is $800 split into 3 milestones "
            "through Upwork escrow. Scope is attached. Could you share 2 portfolio links and your availability next week?",
        contract="Scope: 5 pages, 2 rounds of revisions. Milestone payments within 7 days of approval. "
                 "Freelancer keeps ownership until final payment is received.",
        platform="Upwork", budget=800, payment="Platform escrow", acc_age="Over 6 months",
        verified="Yes", offplat="No", upfront="No"),
    "⚠️ Unclear offer": dict(
        msg="Hello, I need a mobile app like Uber but cheap. Can you start tomorrow? Payment after delivery.",
        contract="", platform="LinkedIn", budget=1500, payment="PayPal", acc_age="1-4 weeks",
        verified="No", offplat="No", upfront="No"),
}

DEFAULTS = dict(msg="", contract="", platform="Upwork", budget=500, payment="Platform escrow",
                acc_age="1-6 months", verified="Yes", offplat="No", upfront="No")
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)


def load_sample(name):
    st.session_state.update(SAMPLES[name])


# -------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    secret_key = st.secrets.get("OPENAI_API_KEY", "") if hasattr(st, "secrets") else ""
    try:
        secret_key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        secret_key = ""
    api_key = st.text_input("OpenAI API key", type="password", value=secret_key,
                            help="Leave empty to use Demo mode (rule-based, no AI).")
    model = st.text_input("Model", value="openai/gpt-oss-120b")
    base_url = st.text_input("Base URL (optional)", value="https://api.groq.com/openai/v1",
                             help="For OpenAI-compatible providers, e.g. Groq or OpenRouter.")
    demo_forced = st.toggle("Force Demo mode", value=False)
    st.divider()
    st.subheader("🧪 Try a sample")
    for name in SAMPLES:
        st.button(name, on_click=load_sample, args=(name,), use_container_width=True)
    st.caption("Tip: never share real client secrets or personal IDs in this app.")

tab_analyze, tab_dash, tab_about = st.tabs(["🔍 Analyze", "📊 Dashboard", "🤖 How it works"])

# --------------------------------------------------------------- analyze
with tab_analyze:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.text_area("💬 Client message / job post", key="msg", height=170,
                     placeholder="Paste the client's message or job description here...")
        up = st.file_uploader("📎 Contract (optional: .txt or .pdf)", type=["txt", "pdf"])
        if up is not None:
            try:
                if up.name.lower().endswith(".pdf"):
                    from pypdf import PdfReader
                    st.session_state["contract"] = "\n".join(
                        (p.extract_text() or "") for p in PdfReader(up).pages)
                else:
                    st.session_state["contract"] = up.read().decode("utf-8", errors="ignore")
            except Exception as e:
                st.warning(f"Could not read file: {e}")
        st.text_area("📜 Contract / agreement text", key="contract", height=150,
                     placeholder="Paste contract text (or upload above)...")
    with c2:
        st.selectbox("Platform", PLATFORMS, key="platform")
        st.number_input("Budget (USD)", min_value=0, step=50, key="budget")
        st.selectbox("Payment method offered", PAYMENTS, key="payment")
        st.selectbox("Client account age", AGES, key="acc_age")
        st.radio("Client payment verified?", ["Yes", "No"], key="verified", horizontal=True)
        st.radio("Asked to chat/pay outside platform?", ["No", "Yes"], key="offplat", horizontal=True)
        st.radio("Asked YOU to pay money first?", ["No", "Yes"], key="upfront", horizontal=True)

    go_btn = st.button("🚀 Analyze with AI agents", type="primary", use_container_width=True)

    if go_btn:
        data = {k: st.session_state[k] for k in DEFAULTS}
        if not (data["msg"].strip() or data["contract"].strip()):
            st.warning("Please paste a client message or contract first.")
        else:
            use_demo = demo_forced or not api_key
            box = st.container()
            prog = box.progress(0, text="Starting agents...")
            status = box.empty()
            try:
                if use_demo:
                    names = list(AGENTS.values())
                    for i, a in enumerate(names, 1):
                        status.info(f"{a['icon']} {a['name']} is analysing...")
                        time.sleep(0.5)
                        prog.progress(int(i / (len(names) + 1) * 100), text=f"{a['name']} done")
                    results, final = run_demo(data)
                else:
                    status.info("🧠 4 agents are working in parallel...")

                    def on_progress(key, i, n):
                        prog.progress(int(i / (n + 1) * 100), text=f"{AGENTS[key]['icon']} {AGENTS[key]['name']} finished")

                    results, final = run_ai(api_key, base_url, model, data, on_progress)
                status.info("🎯 Orchestrator agent is combining the reports...")
                time.sleep(0.4)
                prog.progress(100, text="Analysis complete")
                time.sleep(0.3)
                prog.empty(); status.empty()
                st.session_state["result"] = dict(results=results, final=final, demo=use_demo)
                st.session_state["history"].append(dict(
                    time=datetime.now().strftime("%H:%M:%S"), platform=data["platform"],
                    score=final["overall_score"], level=final["risk_level"],
                    **{k: v["score"] for k, v in results.items()}))
                st.toast("Analysis complete!", icon="✅")
                if final["risk_level"] == "Low":
                    st.balloons()
            except Exception as e:
                prog.empty(); status.empty()
                st.error(f"Something went wrong: {e}")
                st.caption("Check your API key / model name, or switch on Demo mode.")

    # ------------------------------------------------------------ results
    res = st.session_state["result"]
    if res:
        results, final = res["results"], res["final"]
        lvl = final["risk_level"]
        color = COLORS.get(lvl, "#6b7280")
        if res["demo"]:
            st.info("Demo mode: rule-based result. Add an OpenAI API key in the sidebar for full AI analysis.")
        st.markdown("---")
        g1, g2 = st.columns([1, 1], gap="large")
        with g1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=final["overall_score"],
                title={"text": "Overall Risk Score"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                       "steps": [{"range": [0, 30], "color": "#bbf7d0"},
                                 {"range": [30, 55], "color": "#fef08a"},
                                 {"range": [55, 80], "color": "#fed7aa"},
                                 {"range": [80, 100], "color": "#fecaca"}]}))
            fig.update_layout(height=320, margin=dict(t=60, b=10, l=20, r=20),
                              transition={"duration": 800})
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f'<div style="text-align:center"><span class="badge" style="background:{color};--c:{color}66">'
                        f'{lvl.upper()} RISK</span></div>', unsafe_allow_html=True)
        with g2:
            labels = [AGENTS[k]["name"] for k in AGENTS]
            vals = [results[k]["score"] for k in AGENTS]
            radar = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1],
                                              fill="toself", line_color=color, name="Risk"))
            radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=320,
                                margin=dict(t=40, b=10, l=40, r=40), title="Risk by agent", showlegend=False)
            st.plotly_chart(radar, use_container_width=True)

        st.subheader("📝 Summary")
        st.write(final["summary"])

        b1, b2 = st.columns(2, gap="large")
        with b1:
            flags = pd.DataFrame(
                [{"Agent": AGENTS[k]["name"], "Red flags": len(results[k]["red_flags"]),
                  "Green flags": len(results[k]["green_flags"])} for k in AGENTS]
            ).melt("Agent", var_name="Type", value_name="Count")
            bar = px.bar(flags, x="Agent", y="Count", color="Type", barmode="group",
                         color_discrete_map={"Red flags": "#dc2626", "Green flags": "#16a34a"},
                         title="Red vs green flags")
            bar.update_layout(height=320, xaxis_title=None)
            st.plotly_chart(bar, use_container_width=True)
        with b2:
            st.subheader("✅ What you should do")
            for i, a in enumerate(final["recommended_actions"]):
                st.markdown(f'<div class="step" style="animation-delay:{i*0.15}s">▪️ {html.escape(a)}</div>',
                            unsafe_allow_html=True)

        st.subheader("🤖 Agent reports")
        cols = st.columns(2, gap="large")
        for i, k in enumerate(AGENTS):
            r, a = results[k], AGENTS[k]
            col = COLORS[risk_level(r["score"])]
            reds = "".join(f'<span class="chip red">{html.escape(x)}</span>' for x in r["red_flags"])
            greens = "".join(f'<span class="chip green">{html.escape(x)}</span>' for x in r["green_flags"])
            cols[i % 2].markdown(
                f"""<div class="agent-card" style="animation-delay:{i*0.2}s">
<h4>{a['icon']} {a['name']} <span style="float:right;color:{col}">{r['score']}/100</span></h4>
<div class="bar"><div style="width:{r['score']}%;background:{col}"></div></div>
<b>{html.escape(r['verdict'])}</b><br>
<small>{html.escape(r['explanation'])}</small><br>{reds}{greens}</div>""",
                unsafe_allow_html=True)

        st.subheader("✉️ Safe reply you can send")
        st.markdown(f'<div class="reply-box">{html.escape(final["safe_reply"])}</div>', unsafe_allow_html=True)
        st.code(final["safe_reply"], language=None)

        report = f"# FreelanceGuard AI Report\n\nRisk: {lvl} ({final['overall_score']}/100)\n\n{final['summary']}\n\n## Actions\n" + \
                 "\n".join(f"- {a}" for a in final["recommended_actions"]) + "\n\n## Agents\n" + \
                 "\n".join(f"### {AGENTS[k]['name']} ({results[k]['score']}/100)\n{results[k]['verdict']}\n"
                           + "\n".join(f"- RED: {x}" for x in results[k]['red_flags']) for k in AGENTS)
        st.download_button("⬇️ Download report (.md)", report, file_name="freelanceguard_report.md")

# ------------------------------------------------------------- dashboard
with tab_dash:
    hist = st.session_state["history"]
    if not hist:
        st.info("Run at least one analysis to see your dashboard.")
    else:
        df = pd.DataFrame(hist)
        df["#"] = range(1, len(df) + 1)
        m1, m2, m3 = st.columns(3)
        m1.metric("Offers checked", len(df))
        m2.metric("Average risk", f"{df['score'].mean():.0f}/100")
        m3.metric("High / Critical", int(df["level"].isin(["High", "Critical"]).sum()))
        d1, d2 = st.columns(2, gap="large")
        line = px.line(df, x="#", y="score", markers=True, title="Risk score over analyses", range_y=[0, 100])
        line.update_traces(line_color="#7c3aed")
        d1.plotly_chart(line, use_container_width=True)
        pie = px.pie(df, names="level", title="Risk level distribution", hole=0.5,
                     color="level", color_discrete_map=COLORS)
        d2.plotly_chart(pie, use_container_width=True)
        st.dataframe(df.drop(columns="#"), use_container_width=True)

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("Agentic workflow")
    st.markdown(
        """
1. **💬 Message Scam Analyst** reads the client message for scam language.
2. **🕵️ Client Profile Verifier** checks account age, verification and platform.
3. **💸 Payment Risk Analyst** checks payment method, upfront fees and budget.
4. **📜 Contract Reviewer** looks for unfair clauses.
5. **🎯 Orchestrator** merges all 4 reports into one score, actions and a safe reply.

The 4 specialists run **in parallel**, then the orchestrator makes the final decision.
"""
    )
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e0e7ff"];
  Input -> Message; Input -> Profile; Input -> Payment; Input -> Contract;
  Message -> Orchestrator; Profile -> Orchestrator; Payment -> Orchestrator; Contract -> Orchestrator;
  Orchestrator -> Report;
}""")
    st.caption("FreelanceGuard AI gives guidance, not legal advice. Always verify before sending money or signing.")
