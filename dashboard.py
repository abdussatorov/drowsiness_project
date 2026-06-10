"""
dashboard.py — Live Streamlit Dashboard for Drowsiness Detection v4
====================================================================
Run alongside main.py:
  streamlit run dashboard.py

Reads outputs/state.json written by main.py every frame.
Auto-refreshes every 2 seconds.
"""

import streamlit as st
import json, os, time, datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

STATE_FILE = "outputs/state.json"

st.set_page_config(
    page_title="Drowsiness Detection Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---- Dark theme CSS ----
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #e0e0e0; }
    .metric-card {
        background: #1a1d27; border-radius: 12px; padding: 16px 20px;
        border-left: 4px solid #00cfff; margin-bottom: 8px;
    }
    .metric-value { font-size: 2.2em; font-weight: 700; color: #00cfff; }
    .metric-label { font-size: 0.85em; color: #888; margin-top: 4px; }
    .status-NORMAL  { color: #32de84; font-weight: 800; font-size: 1.6em; }
    .status-WARNING { color: #ffaa00; font-weight: 800; font-size: 1.6em; }
    .status-DANGER  { color: #ff4444; font-weight: 800; font-size: 1.6em; animation: blink 0.8s infinite; }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
    .alert-row { padding: 6px 10px; border-radius: 6px; margin-bottom: 4px; font-size:0.85em; }
    .alert-DANGER     { background:#3a0f0f; border-left:3px solid #ff4444; }
    .alert-PRE-ALERT  { background:#2a2000; border-left:3px solid #ffaa00; }
    .alert-DISTRACTION{ background:#001a2a; border-left:3px solid #44aaff; }
    div[data-testid="stMetric"] { background:#1a1d27; border-radius:10px; padding:12px; }
</style>
""", unsafe_allow_html=True)

def load_state():
    if not os.path.isfile(STATE_FILE):
        return None
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return None

def status_color(s):
    return {"NORMAL":"#32de84","WARNING":"#ffaa00","DANGER":"#ff4444"}.get(s,"#888")

def fatigue_gauge(fatigue_pct, status):
    color = status_color(status)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fatigue_pct,
        domain={'x':[0,1],'y':[0,1]},
        title={'text':"Fatigue Score", 'font':{'color':'#ccc','size':14}},
        number={'suffix':"%", 'font':{'color':color,'size':36}},
        gauge={
            'axis':{'range':[0,100],'tickcolor':'#555','tickfont':{'color':'#888'}},
            'bar':{'color':color,'thickness':0.25},
            'bgcolor':'#1a1d27',
            'bordercolor':'#333',
            'steps':[
                {'range':[0,30],  'color':'#0d2b0d'},
                {'range':[30,60], 'color':'#2b2200'},
                {'range':[60,100],'color':'#2b0000'},
            ],
            'threshold':{'line':{'color':color,'width':3},'thickness':0.75,'value':fatigue_pct}
        }
    ))
    fig.update_layout(
        paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
        height=220, margin=dict(t=40,b=10,l=20,r=20)
    )
    return fig

def fatigue_timeline(history):
    if not history:
        return go.Figure()
    t0  = history[0][0]
    ts  = [(t - t0) / 60 for t, _ in history]
    vs  = [v for _, v in history]
    fig = go.Figure()
    # Shaded zones
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(50,222,132,0.06)", line_width=0)
    fig.add_hrect(y0=30, y1=60,  fillcolor="rgba(255,170,0,0.08)",  line_width=0)
    fig.add_hrect(y0=60, y1=100, fillcolor="rgba(255,68,68,0.08)",  line_width=0)
    # Threshold lines
    fig.add_hline(y=30, line_dash="dash", line_color="#ffaa00", line_width=1,
                  annotation_text="WARNING", annotation_font_color="#ffaa00",
                  annotation_font_size=10)
    fig.add_hline(y=60, line_dash="dash", line_color="#ff4444", line_width=1,
                  annotation_text="DANGER", annotation_font_color="#ff4444",
                  annotation_font_size=10)
    # Filled area
    fig.add_trace(go.Scatter(
        x=ts, y=vs, mode='lines',
        line=dict(color='#00cfff', width=2),
        fill='tozeroy', fillcolor='rgba(0,207,255,0.08)',
        name='Fatigue %'
    ))
    fig.update_layout(
        paper_bgcolor='#0e1117', plot_bgcolor='#1a1d27',
        xaxis=dict(title="Drive time (min)", color='#888', gridcolor='#2a2a3a'),
        yaxis=dict(title="Fatigue %", range=[0,100], color='#888', gridcolor='#2a2a3a'),
        height=280, margin=dict(t=20,b=40,l=50,r=20),
        showlegend=False, font=dict(color='#ccc')
    )
    return fig

def alert_history_chart(alerts):
    if not alerts:
        return go.Figure()
    df = pd.DataFrame(alerts)
    color_map = {"DANGER":"#ff4444","PRE-ALERT":"#ffaa00","DISTRACTION":"#44aaff"}
    fig = px.scatter(
        df, x="drive_min", y="fatigue_pct",
        color="level", color_discrete_map=color_map,
        size=[14]*len(df),
        labels={"drive_min":"Drive time (min)","fatigue_pct":"Fatigue at alert"},
        title=""
    )
    fig.update_layout(
        paper_bgcolor='#0e1117', plot_bgcolor='#1a1d27',
        xaxis=dict(color='#888', gridcolor='#2a2a3a'),
        yaxis=dict(color='#888', gridcolor='#2a2a3a', range=[0,100]),
        height=220, margin=dict(t=10,b=40,l=50,r=20),
        legend=dict(font=dict(color='#ccc'), bgcolor='#1a1d27'),
        font=dict(color='#ccc')
    )
    return fig

# ============================================================
# LAYOUT
# ============================================================
st.markdown("## 🚗 Driver Drowsiness Detection — Live Dashboard")
st.markdown("---")

placeholder = st.empty()

while True:
    state = load_state()

    with placeholder.container():
        if state is None:
            st.warning("⏳ Waiting for main.py to start… Make sure you run `python main.py` first.")
            time.sleep(2); st.rerun()

        status      = state.get("status","NORMAL")
        fatigue_pct = state.get("fatigue_pct",0)
        ts          = state.get("timestamp","--:--:--")
        drive_min   = state.get("drive_min",0.0)
        fps         = state.get("fps",0.0)
        alerts      = state.get("alert_log",[])
        history     = state.get("fatigue_history",[])

        # ---- Header ----
        col_s, col_t, col_d, col_f = st.columns([2,1,1,1])
        with col_s:
            sc = status_color(status)
            st.markdown(f'<div class="metric-card"><div class="metric-label">Current Status</div>'
                        f'<div class="status-{status}">{status}</div></div>',
                        unsafe_allow_html=True)
        with col_t:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Drive Time</div>'
                        f'<div class="metric-value">{int(drive_min)}m</div></div>',
                        unsafe_allow_html=True)
        with col_d:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Alerts Total</div>'
                        f'<div class="metric-value">{len(alerts)}</div></div>',
                        unsafe_allow_html=True)
        with col_f:
            st.markdown(f'<div class="metric-card"><div class="metric-label">FPS</div>'
                        f'<div class="metric-value">{fps:.0f}</div></div>',
                        unsafe_allow_html=True)

        st.markdown("")

        # ---- Row 2: gauge + timeline ----
        col_g, col_l = st.columns([1, 2])
        with col_g:
            st.plotly_chart(fatigue_gauge(fatigue_pct, status),
                            use_container_width=True, key="gauge")
        with col_l:
            st.markdown("##### Fatigue Over Time")
            st.plotly_chart(fatigue_timeline(history),
                            use_container_width=True, key="timeline")

        st.markdown("")

        # ---- Row 3: metrics + alert scatter ----
        col_m, col_a = st.columns([1, 2])
        with col_m:
            st.markdown("##### Live Metrics")
            ear_v   = state.get("ear",   0.0)
            mar_v   = state.get("mar",   0.0)
            blink_v = state.get("blink_rate", 0.0)
            roll_v  = state.get("roll",  0.0)
            em      = state.get("env_mult", 1.0)
            el      = state.get("env_label","Normal")
            trend   = state.get("trend_slope", 0.0)
            yawns   = state.get("yawn_count", 0)
            closes  = state.get("eye_closure_count", 0)

            metrics = [
                ("👁️ EAR",         f"{ear_v:.3f}"),
                ("👄 MAR",         f"{mar_v:.3f}"),
                ("💤 Blinks/min",  f"{blink_v:.0f}"),
                ("🤕 Head Roll",   f"{roll_v:.1f}°"),
                ("🌍 ENV Mult",    f"×{em:.1f}  {el}"),
                ("📈 Trend",       f"{trend:+.3f}/min"),
                ("😮 Yawns",       str(yawns)),
                ("😴 Eye Closes",  str(closes)),
            ]
            for label, val in metrics:
                c1, c2 = st.columns([2,1])
                with c1: st.markdown(f"<small style='color:#888'>{label}</small>",
                                     unsafe_allow_html=True)
                with c2: st.markdown(f"<b style='color:#e0e0e0'>{val}</b>",
                                     unsafe_allow_html=True)

        with col_a:
            st.markdown("##### Alert History")
            if alerts:
                st.plotly_chart(alert_history_chart(alerts),
                                use_container_width=True, key="alerts_chart")
            else:
                st.info("No alerts yet — drive safely! 🟢")

        # ---- Row 4: recent alert log ----
        st.markdown("##### Recent Alerts")
        if alerts:
            recent = list(reversed(alerts[-10:]))
            for a in recent:
                lvl = a.get("level","?")
                css = f"alert-{lvl}"
                icon = {"DANGER":"🔴","PRE-ALERT":"🟡","DISTRACTION":"🔵"}.get(lvl,"⚪")
                st.markdown(
                    f'<div class="alert-row {css}">'
                    f'{icon} <b>{lvl}</b> &nbsp;|&nbsp; '
                    f'Fatigue: <b>{a.get("fatigue_pct","?")}%</b> &nbsp;|&nbsp; '
                    f'Drive: <b>{a.get("drive_min","?")} min</b> &nbsp;|&nbsp; '
                    f'ENV: ×{a.get("env_mult","?")} &nbsp;|&nbsp; '
                    f'{a.get("timestamp","")}'
                    f'</div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown("<small style='color:#555'>No alerts logged yet.</small>",
                        unsafe_allow_html=True)

        st.markdown(f"<small style='color:#444'>Last update: {ts} &nbsp;|&nbsp; "
                    f"Auto-refresh every 2s</small>", unsafe_allow_html=True)

    time.sleep(2)
    st.rerun()
