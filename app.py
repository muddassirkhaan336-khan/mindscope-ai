# ==================================================
# 🧠 MindScope AI – Personality DNA Analyzer
# ==================================================
import datetime
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="MindScope AI", page_icon="🧠", layout="wide")

GREEN, LIGHT_GREEN, BROWN, TAN, BG = "#2d6a4f", "#52b788", "#7f5539", "#b08968", "#2d2d2d"

# ==================================================
# STYLE + ANIMATIONS
# ==================================================
st.markdown("""
<style>
@keyframes gradientMove {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes fadeUp {from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:translateY(0)}}
@keyframes grow {from{width:0}to{width:var(--w)}}
@keyframes pop {0%{opacity:0;transform:scale(.3) rotate(-8deg)}70%{transform:scale(1.12) rotate(2deg)}100%{opacity:1;transform:scale(1) rotate(0)}}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(82,183,136,.55)}70%{box-shadow:0 0 0 16px rgba(82,183,136,0)}100%{box-shadow:0 0 0 0 rgba(82,183,136,0)}}
@keyframes float {0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}

.main-title{font-size:3rem;font-weight:800;text-align:center;margin:0;
  background:linear-gradient(90deg,#52b788,#b08968,#52b788,#b08968);background-size:300% 300%;
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:gradientMove 6s ease infinite;}
.sub-title{text-align:center;color:#bdbdbd;margin-bottom:1.2rem;animation:fadeUp .9s ease both;}
.brain{display:inline-block;animation:float 3s ease-in-out infinite;}

.hero{background:linear-gradient(135deg,#2d6a4f 0%,#1f1f1f 70%);border:1px solid #52b78855;border-radius:20px;
  padding:28px;text-align:center;animation:fadeUp .8s ease both;margin-bottom:18px;}
.letters{display:flex;gap:14px;justify-content:center;flex-wrap:wrap;margin:10px 0 6px;}
.letter{background:#1f1f1f;border:2px solid #52b788;border-radius:16px;padding:10px 22px;min-width:96px;opacity:0;
  animation:pop .7s cubic-bezier(.2,1.2,.3,1) forwards;}
.letter b{display:block;font-size:2.8rem;color:#52b788;line-height:1.1}
.letter span{font-size:.78rem;color:#cfcfcf;letter-spacing:.06em;text-transform:uppercase}
.archetype{font-size:1.5rem;font-weight:700;margin-top:10px}
.tagline{color:#d0d0d0;font-style:italic}

.card{background:#2d2d2d;border-radius:14px;padding:16px 18px;border:1px solid #3d3d3d;margin-bottom:12px;animation:fadeUp .7s ease both;}
.card h4{margin:0 0 6px 0}
.bar-row{margin:9px 0}
.bar-head{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:3px}
.bar-bg{background:#1f1f1f;border-radius:10px;height:14px;overflow:hidden}
.bar-fill{height:100%;border-radius:10px;width:0;animation:grow 1.3s cubic-bezier(.2,.8,.2,1) forwards;}
.badge{padding:2px 10px;border-radius:12px;font-size:.75rem;font-weight:700;color:#fff}
.b-elite{background:#2d6a4f}.b-avg{background:#b7791f}.b-low{background:#a4343a}
.career{display:flex;justify-content:space-between;align-items:center}
.pct{font-size:1.6rem;font-weight:800;color:#52b788}
.phase{border-left:4px solid #52b788;padding:6px 14px;margin:8px 0;background:#262626;border-radius:0 10px 10px 0;animation:fadeUp .7s ease both;}

div.stButton>button[kind="primary"]{background:linear-gradient(90deg,#2d6a4f,#52b788);border:none;font-weight:800;
  font-size:1.15rem;padding:.7rem 1rem;border-radius:14px;animation:pulse 2.2s infinite;transition:transform .2s;}
div.stButton>button[kind="primary"]:hover{transform:scale(1.03);}
[data-testid="stMetric"]{background:#2d2d2d;border:1px solid #3d3d3d;border-radius:14px;padding:12px 16px;animation:fadeUp .7s ease both;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title"><span class="brain">🧠</span> MindScope AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Discover your Personality DNA · AI confidence · Career match · Growth roadmap</p>',
            unsafe_allow_html=True)

# ==================================================
# QUESTION BANK  (key, label, dimension, direction)
# direction +1 : high score -> E / N / T / J      -1 : high score -> I / S / F / P
# ==================================================
QUESTIONS = {
    "👥 Social Intelligence": [
        ("social_energy", "I feel energised after spending time with lots of people", "IE", +1),
        ("meet_people", "I easily start conversations with strangers", "IE", +1),
        ("teamwork", "I prefer working in a group rather than alone", "IE", +1),
        ("empathy", "I quickly notice and care about other people's feelings", "TF", -1),
        ("communication", "I explain my ideas clearly and confidently", None, 0),
    ],
    "🧠 Personality Core": [
        ("curiosity", "I love exploring abstract ideas and theories", "NS", +1),
        ("big_picture", "I focus on future possibilities more than present details", "NS", +1),
        ("logic", "I decide with logic and facts more than feelings", "TF", +1),
        ("organization", "I keep my life planned and organised", "JP", +1),
        ("adaptability", "I adapt quickly when plans suddenly change", "JP", -1),
        ("stability", "I stay calm and balanced under pressure", None, 0),
    ],
    "🚀 Leadership": [
        ("decisiveness", "I make decisions quickly and stick to them", "JP", +1),
        ("initiative", "I take the first step without waiting to be told", None, 0),
        ("vision", "I can picture where a team or project should be in 5 years", "NS", +1),
        ("responsibility", "I take ownership of results – good or bad", "JP", +1),
        ("influence", "People naturally listen to me and follow my lead", "IE", +1),
    ],
    "🎯 Growth & Goals": [
        ("goal_clarity", "I have clear written goals for my future", "JP", +1),
        ("discipline", "I follow through on routines even when I'm not motivated", "JP", +1),
        ("learning", "I constantly learn new skills and concepts", "NS", +1),
        ("resilience", "I bounce back quickly after failure", None, 0),
        ("risk_taking", "I'm comfortable taking risks and trying the unknown", "JP", -1),
    ],
}

# Personality DNA traits = average of these sliders
TRAIT_MAP = {
    "Social Intelligence": ["social_energy", "meet_people", "teamwork"],
    "Empathy": ["empathy"],
    "Communication": ["communication", "influence"],
    "Analytical Thinking": ["logic", "curiosity"],
    "Creativity": ["curiosity", "big_picture", "learning"],
    "Leadership": ["decisiveness", "initiative", "influence", "responsibility"],
    "Discipline": ["organization", "discipline", "goal_clarity"],
    "Adaptability": ["adaptability", "risk_taking"],
    "Resilience": ["stability", "resilience"],
    "Vision": ["vision", "big_picture", "goal_clarity"],
}

DIM_INFO = {
    "IE": (("E", "Extrovert"), ("I", "Introvert")),
    "NS": (("N", "Intuitive"), ("S", "Sensing")),
    "TF": (("T", "Thinking"), ("F", "Feeling")),
    "JP": (("J", "Judging"), ("P", "Perceiving")),
}

TYPES = {  # name, tagline, strengths, watch-out
    "INTJ": ("The Architect", "Strategic minds with a plan for everything.", "Long-term strategy, independence, high standards", "Can seem cold or overly critical"),
    "INTP": ("The Logician", "Inventive thinkers with a thirst for knowledge.", "Analysis, originality, problem solving", "May overthink and delay action"),
    "ENTJ": ("The Commander", "Bold leaders who find a way – or make one.", "Leadership, efficiency, decisiveness", "May be impatient or domineering"),
    "ENTP": ("The Debater", "Quick-witted innovators who love a challenge.", "Creativity, debate, adaptability", "May struggle to finish projects"),
    "INFJ": ("The Advocate", "Quiet visionaries with deep convictions.", "Insight, empathy, purpose-driven focus", "Perfectionism and burnout risk"),
    "INFP": ("The Mediator", "Gentle idealists guided by their values.", "Imagination, authenticity, compassion", "Can be self-critical or avoid conflict"),
    "ENFJ": ("The Protagonist", "Charismatic mentors who inspire others.", "Communication, motivation, empathy", "May neglect own needs"),
    "ENFP": ("The Campaigner", "Enthusiastic, creative free spirits.", "Energy, creativity, connecting with people", "Can lose focus on routine tasks"),
    "ISTJ": ("The Logistician", "Reliable and fact-minded – the backbone of any team.", "Dependability, organisation, integrity", "Resistance to sudden change"),
    "ISFJ": ("The Defender", "Warm protectors always ready to help.", "Loyalty, patience, attention to detail", "Difficulty saying no"),
    "ESTJ": ("The Executive", "Excellent administrators who manage people and things.", "Structure, leadership, clarity", "Can be rigid or blunt"),
    "ESFJ": ("The Consul", "Caring, social people who love to help.", "Teamwork, warmth, reliability", "Sensitive to criticism"),
    "ISTP": ("The Virtuoso", "Bold, practical experimenters and tool masters.", "Hands-on problem solving, calm in a crisis", "May seem detached or take risks"),
    "ISFP": ("The Adventurer", "Flexible artists ready to explore new things.", "Creativity, curiosity, kindness", "May avoid long-term planning"),
    "ESTP": ("The Entrepreneur", "Energetic doers who live on the edge.", "Action, persuasion, quick thinking", "Can be impulsive"),
    "ESFP": ("The Entertainer", "Spontaneous, energetic and fun to be around.", "Enthusiasm, people skills, optimism", "Short-term focus"),
}

CAREERS = {
    "Software Engineer / Data Scientist": {"Analytical Thinking": 85, "Creativity": 65, "Discipline": 70, "Adaptability": 55, "Vision": 55},
    "Entrepreneur / Founder": {"Leadership": 85, "Vision": 85, "Resilience": 85, "Adaptability": 75, "Communication": 70},
    "Psychologist / Counselor": {"Empathy": 90, "Communication": 75, "Social Intelligence": 70, "Resilience": 70, "Analytical Thinking": 55},
    "Teacher / Trainer": {"Communication": 85, "Empathy": 75, "Discipline": 70, "Social Intelligence": 75},
    "Project / Operations Manager": {"Discipline": 85, "Leadership": 80, "Communication": 75, "Adaptability": 65, "Analytical Thinking": 65},
    "Marketing / Creative Director": {"Creativity": 90, "Communication": 80, "Social Intelligence": 75, "Adaptability": 75, "Vision": 70},
    "Researcher / Scientist": {"Analytical Thinking": 90, "Creativity": 75, "Discipline": 75, "Vision": 65, "Resilience": 65},
    "Doctor / Healthcare Professional": {"Empathy": 80, "Resilience": 85, "Discipline": 85, "Analytical Thinking": 75, "Communication": 70},
    "Sales / Business Development": {"Social Intelligence": 90, "Communication": 85, "Resilience": 80, "Adaptability": 70, "Leadership": 60},
    "Writer / Designer": {"Creativity": 90, "Vision": 70, "Empathy": 65, "Discipline": 60, "Adaptability": 60},
    "Lawyer / Business Analyst": {"Analytical Thinking": 85, "Communication": 85, "Discipline": 80, "Resilience": 70, "Leadership": 60},
    "HR / People Leader": {"Empathy": 85, "Social Intelligence": 85, "Leadership": 70, "Communication": 80, "Discipline": 60},
}

TIPS = {
    "Social Intelligence": ("Build your social muscle", ["Start one short conversation a day (cashier, classmate, colleague).", "Join a club, meetup or study group and attend weekly.", "Host or organise one small event and introduce two people."]),
    "Empathy": ("Strengthen emotional awareness", ["Practise active listening: repeat back what you heard before replying.", "Ask 'How are you really?' to one person each week.", "Keep a journal of other people's emotions you noticed and why."]),
    "Communication": ("Sharpen your message", ["Explain one idea per day in 3 sentences or less.", "Record yourself presenting for 2 minutes and review it.", "Give a short talk or lead a meeting."]),
    "Analytical Thinking": ("Train structured thinking", ["Solve one logic puzzle or data problem daily.", "Write pros/cons and evidence before each big decision.", "Learn a basic analysis tool (Excel, SQL or Python)."]),
    "Creativity": ("Unlock creative flow", ["Write 10 ideas every morning – quantity over quality.", "Try one new hobby or medium each month.", "Build a small personal project and share it."]),
    "Leadership": ("Grow as a leader", ["Volunteer to lead one small task or meeting.", "Practise giving clear, kind feedback.", "Find a mentor and lead a project end-to-end."]),
    "Discipline": ("Build consistency", ["Pick ONE daily 20-minute habit and track it.", "Use a weekly plan with 3 priorities.", "Add accountability: a partner or public commitment."]),
    "Adaptability": ("Become more flexible", ["Change one routine each week on purpose.", "When plans break, list 3 alternatives before reacting.", "Take on a task outside your comfort zone."]),
    "Resilience": ("Bounce back stronger", ["After a setback write: what happened, what I control, next step.", "Build a sleep, exercise and breathing routine.", "Set a stretch goal and treat failures as data."]),
    "Vision": ("Sharpen your long-term vision", ["Write where you want to be in 1, 3 and 5 years.", "Break the 1-year goal into quarterly milestones.", "Review the vision monthly and adjust."]),
}


# ==================================================
# HELPERS
# ==================================================
def dark_layout(fig, height=380, **kw):
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font_color="white", height=height,
                      margin=dict(l=10, r=20, t=50, b=10), **kw)
    return fig


def bar_html(label, pct, color, delay=0.0, right=None, badge=None):
    right = right if right is not None else f"{pct:.0f}%"
    b = f' <span class="badge {badge[1]}">{badge[0]}</span>' if badge else ""
    return (f'<div class="bar-row"><div class="bar-head"><span>{label}{b}</span><b>{right}</b></div>'
            f'<div class="bar-bg"><div class="bar-fill" style="--w:{pct:.0f}%;background:{color};'
            f'animation-delay:{delay:.2f}s"></div></div></div>')


def level(score):
    if score >= 80:
        return "Elite", "b-elite", LIGHT_GREEN
    if score >= 60:
        return "Average", "b-avg", "#d9a441"
    return "Needs Improvement", "b-low", "#d2555c"


def analyse(name):
    vals = {k: st.session_state[k] for qs in QUESTIONS.values() for k, *_ in qs}

    # --- MBTI dimensions
    dim_scores = {}
    for d in DIM_INFO:
        items = [(vals[k], sgn) for qs in QUESTIONS.values() for k, _, dm, sgn in qs if dm == d]
        adj = [v if s > 0 else 11 - v for v, s in items]
        dim_scores[d] = (np.mean(adj) - 1) / 9 * 100          # 0-100 toward E / N / T / J
    ptype = ""
    for d, (a, b) in DIM_INFO.items():
        ptype += a[0] if dim_scores[d] >= 50 else b[0]
    clarity = np.mean([abs(s - 50) * 2 for s in dim_scores.values()])
    confidence = float(min(98, 50 + clarity * 0.5))

    # --- traits
    traits = {t: float(np.mean([vals[k] for k in ks]) * 10) for t, ks in TRAIT_MAP.items()}
    cats = {c: float(np.mean([vals[k] for k, *_ in qs]) * 10) for c, qs in QUESTIONS.items()}

    # --- careers
    careers = {}
    for c, req in CAREERS.items():
        gaps = [max(0, r - traits[t]) + 0.25 * max(0, traits[t] - r) for t, r in req.items()]
        careers[c] = float(np.clip(100 - np.mean(gaps), 0, 100))
    careers = dict(sorted(careers.items(), key=lambda x: -x[1]))

    return dict(name=name or "Explorer", type=ptype, dim=dim_scores, confidence=confidence, traits=traits,
                cats=cats, careers=careers, date=datetime.date.today().isoformat())


def build_report(r):
    nm, tg, st_, wo = TYPES[r["type"]][0], TYPES[r["type"]][1], TYPES[r["type"]][2], TYPES[r["type"]][3]
    low = sorted(r["traits"].items(), key=lambda x: x[1])[:3]
    L = ["=" * 56, "        MINDSCOPE AI – PERSONALITY REPORT", "=" * 56,
         f"Name : {r['name']}", f"Date : {r['date']}", "",
         f"PERSONALITY TYPE : {r['type']} – {nm}", f"AI CONFIDENCE   : {r['confidence']:.0f}%", f"Summary         : {tg}",
         f"Strengths       : {st_}", f"Watch-out       : {wo}", "", "CATEGORY SCORES"]
    L += [f"  {c.split(' ', 1)[1]:<22}{s:5.0f}/100" for c, s in r["cats"].items()]
    L += ["", "PERSONALITY DNA"]
    L += [f"  {t:<22}{s:5.0f}%  [{level(s)[0]}]" for t, s in sorted(r["traits"].items(), key=lambda x: -x[1])]
    L += ["", "TOP CAREER MATCHES"]
    L += [f"  {i + 1}. {c:<36}{s:5.0f}%" for i, (c, s) in enumerate(list(r["careers"].items())[:5])]
    L += ["", "PERSONAL GROWTH ROADMAP (90 days)"]
    for t, s in low:
        L.append(f"  * {t} ({s:.0f}%) – {TIPS[t][0]}")
        for ph, tip in zip(("Days 1-30", "Days 31-60", "Days 61-90"), TIPS[t][1]):
            L.append(f"      {ph}: {tip}")
    L += ["", "Note: self-assessment for reflection and fun – not a clinical or hiring tool.", "=" * 56]
    return "\n".join(L)


# ==================================================
# SIDEBAR
# ==================================================
with st.sidebar:
    st.header("👤 Profile")
    user_name = st.text_input("Your name (for the report)", placeholder="e.g. Ayesha")
    st.caption("Tip: answer honestly – how you ARE, not how you want to be.")
    if st.button("🔄 Reset assessment"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

tab_assess, tab_ml = st.tabs(["🧬 Personality DNA Assessment", "🤖 AI Text Analyzer (ML)"])

# ==================================================
# TAB 1 – ASSESSMENT
# ==================================================
with tab_assess:
    st.subheader("Step 1 · Move the sliders")
    cat_tabs = st.tabs(list(QUESTIONS.keys()))
    for ct, (cat, qs) in zip(cat_tabs, QUESTIONS.items()):
        with ct:
            for key, label, _, _ in qs:
                st.slider(label, 1, 10, 5, key=key)

    st.write("")
    go_btn = st.button("🚀 GENERATE PERSONALITY DNA", type="primary", width="stretch")

    if go_btn:
        box = st.empty()
        prog = st.progress(0)
        steps = ["🔍 Reading your social patterns…", "🧠 Decoding personality core…", "🚀 Measuring leadership signals…",
                 "🎯 Mapping growth & goals…", "🧬 Assembling your Personality DNA…"]
        for i, s in enumerate(steps):
            box.info(s)
            for p in range(i * 20, (i + 1) * 20 + 1, 5):
                prog.progress(min(p, 100))
                time.sleep(0.05)
        box.empty()
        prog.empty()
        st.session_state["result"] = analyse(user_name)
        st.session_state["celebrate"] = True

    r = st.session_state.get("result")
    if r:
        if st.session_state.pop("celebrate", False) and r["confidence"] >= 70:
            st.balloons()
        nm, tagline, strengths, watch = TYPES[r["type"]]
        st.markdown("---")

        # ---------- HERO ----------
        letters_html = ""
        for i, (d, (a, b)) in enumerate(DIM_INFO.items()):
            win = a if r["dim"][d] >= 50 else b
            letters_html += (f'<div class="letter" style="animation-delay:{i * 0.25:.2f}s"><b>{win[0]}</b>'
                             f'<span>{win[1]}</span></div>')
        st.markdown(f"""
        <div class="hero">
          <div style="color:#bdbdbd">{r['name']}, your personality type is</div>
          <div class="letters">{letters_html}</div>
          <div class="archetype">{r['type']} · {nm}</div>
          <div class="tagline">“{tagline}”</div>
        </div>""", unsafe_allow_html=True)

        # ---------- KPI CARDS ----------
        st.subheader("📌 Key Scores")
        k = st.columns(5)
        k[0].metric("🎯 AI Confidence", f"{r['confidence']:.0f}%")
        for col, (cat, sc) in zip(k[1:], r["cats"].items()):
            col.metric(cat, f"{sc:.0f}%", delta=f"{sc - 50:+.0f} vs average")

        c1, c2 = st.columns([1, 1.2])
        with c1:
            g = go.Figure(go.Indicator(mode="gauge+number", value=r["confidence"],
                                       title={"text": "AI Confidence Score"},
                                       number={"suffix": "%"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": LIGHT_GREEN},
                                              "steps": [{"range": [0, 60], "color": "#4a3a2e"},
                                                        {"range": [60, 80], "color": "#3d4f3f"},
                                                        {"range": [80, 100], "color": "#2d6a4f"}]}))
            st.plotly_chart(dark_layout(g, 300), width="stretch")
            st.caption("How clearly your answers point to one type (self-assessment, not a clinical measure).")
        with c2:
            st.markdown("##### ⚖️ Your four dimensions")
            html = ""
            for i, (d, (a, b)) in enumerate(DIM_INFO.items()):
                p = r["dim"][d]
                win, lose, strength = (a, b, p) if p >= 50 else (b, a, 100 - p)
                html += bar_html(f"{win[1]} <span style='color:#888'>vs {lose[1]}</span>", strength,
                                 f"linear-gradient(90deg,{GREEN},{LIGHT_GREEN})", i * 0.2, right=f"{strength:.0f}%")
            st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card"><h4>💪 Strengths</h4>{strengths}<br><br><h4>⚠️ Watch-out</h4>{watch}</div>',
                        unsafe_allow_html=True)

        # ---------- DNA HORIZONTAL BARS ----------
        st.subheader("🧬 Personality DNA")
        dna = pd.DataFrame({"Trait": list(r["traits"].keys()), "Score": list(r["traits"].values())}) \
            .sort_values("Score")
        fig = px.bar(dna, x="Score", y="Trait", orientation="h", color="Score", text=dna.Score.round(0).astype(int).astype(str) + "%",
                     color_continuous_scale=[BROWN, TAN, GREEN, LIGHT_GREEN], range_color=[0, 100], range_x=[0, 100])
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(dark_layout(fig, 430), width="stretch")

        # ---------- STRENGTH METER ----------
        st.subheader("🏅 Strength Meter")
        mc = st.columns(2)
        items = sorted(r["traits"].items(), key=lambda x: -x[1])
        for idx, col in enumerate(mc):
            html = ""
            for j, (t, s) in enumerate(items[idx::2]):
                lv, cls, color = level(s)
                html += bar_html(t, s, color, j * 0.15, badge=(lv, cls))
            col.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)

        # ---------- CAREERS ----------
        st.subheader("💼 Career Match Analysis")
        top = list(r["careers"].items())[:5]
        cc = st.columns(3)
        for i, (cname, pct) in enumerate(top[:3]):
            cc[i].markdown(f'<div class="card" style="animation-delay:{i * .2}s"><div class="career"><div>'
                           f'<small>#{i + 1} MATCH</small><br><b>{cname}</b></div><div class="pct">{pct:.0f}%</div></div></div>',
                           unsafe_allow_html=True)
        cdf = pd.DataFrame(list(r["careers"].items()), columns=["Career", "Match"]).sort_values("Match").tail(8)
        cf = px.bar(cdf, x="Match", y="Career", orientation="h", color="Match", range_x=[0, 100],
                    text=cdf.Match.round(0).astype(int).astype(str) + "%",
                    color_continuous_scale=[BROWN, GREEN, LIGHT_GREEN])
        cf.update_traces(textposition="outside")
        cf.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(dark_layout(cf, 380), width="stretch")

        # ---------- ROADMAP ----------
        st.subheader("🛣️ Personal Growth Roadmap (90 days)")
        best = max(r["traits"].items(), key=lambda x: x[1])
        st.success(f"⭐ Your superpower: **{best[0]}** ({best[1]:.0f}%) – use it in every goal below.")
        for t, s in sorted(r["traits"].items(), key=lambda x: x[1])[:3]:
            head, steps = TIPS[t]
            with st.expander(f"🎯 Focus: {t} ({s:.0f}%) – {head}", expanded=True):
                for ph, tip in zip(("Days 1-30 · Foundation", "Days 31-60 · Practice", "Days 61-90 · Mastery"), steps):
                    st.markdown(f'<div class="phase"><b>{ph}</b><br>{tip}</div>', unsafe_allow_html=True)

        # ---------- DOWNLOAD ----------
        st.subheader("📄 Download")
        d1, d2 = st.columns(2)
        d1.download_button("📄 Download Personality Report", build_report(r), file_name=f"MindScope_Report_{r['name']}.txt",
                           mime="text/plain", width="stretch")
        csv = pd.DataFrame({"Trait": list(r["traits"]), "Score": [round(v, 1) for v in r["traits"].values()]}).to_csv(index=False)
        d2.download_button("📊 Download Scores (CSV)", csv, file_name=f"MindScope_Scores_{r['name']}.csv",
                           mime="text/csv", width="stretch")

# ==================================================
# TAB 2 – ML TEXT ANALYZER
# ==================================================
@st.cache_resource(show_spinner="Loading ML model…")
def get_model():
    import ml_engine
    if not os.path.exists("mindscope_model.joblib"):
        return None, "mindscope_model.joblib not found. Put it next to app.py (or run `python train_model.py mbti_1.csv`)."
    try:
        return ml_engine.load_model("mindscope_model.joblib"), None
    except Exception as e:  # version mismatch etc.
        return None, f"Model could not be loaded ({type(e).__name__}). Re-create it with `python train_model.py mbti_1.csv`."


with tab_ml:
    st.subheader("🤖 Predict personality from your writing")
    st.write("Paste **10+ messages, tweets or forum posts** (one per line). The model was trained on 8,675 people "
             "(MBTI forum dataset) using TF-IDF text + 32 engineered features (sentiment, punctuation, vocabulary, word-groups).")
    text = st.text_area("Your posts (one per line)", height=220, placeholder="I love planning trips with friends...\nHonestly I'd rather stay home with a book...")
    if st.button("🔮 Analyze my writing", type="primary", key="ml_btn"):
        posts = [p for p in text.split("\n") if len(p.strip()) > 3]
        model, err = get_model()
        if err:
            st.error(err)
        elif len(posts) < 10:
            st.warning(f"Please enter at least 10 posts (you entered {len(posts)}). Short input gives unreliable results.")
        else:
            import ml_engine
            with st.spinner("Analysing your writing style…"):
                ptype, probs, feats = ml_engine.predict_from_posts(model, posts)
                time.sleep(0.6)
            st.markdown(f'<div class="hero"><div style="color:#bdbdbd">Your writing suggests</div>'
                        f'<div class="archetype" style="font-size:2.6rem;color:#52b788">{ptype}</div>'
                        f'<div class="archetype">{TYPES[ptype][0]}</div><div class="tagline">“{TYPES[ptype][1]}”</div></div>',
                        unsafe_allow_html=True)
            names = {lt: nm_ for pair in DIM_INFO.values() for lt, nm_ in pair}
            html = ""
            for i, (d, p) in enumerate(probs.items()):
                p = float(np.clip(p, 0.02, 0.98))
                first, second = ml_engine.LETTERS[d]
                win, pct = (first, p) if p >= .5 else (second, 1 - p)
                html += bar_html(names[win], pct * 100, f"linear-gradient(90deg,{GREEN},{LIGHT_GREEN})", i * .2)
            st.markdown(f'<div class="card"><h4>Model certainty per letter</h4>{html}</div>', unsafe_allow_html=True)
            m = st.columns(4)
            m[0].metric("😊 Avg sentiment", f"{feats['avg_sentiment']:+.2f}")
            m[1].metric("📚 Lexical diversity", f"{feats['lexical_diversity']:.2f}")
            m[2].metric("🧠 Think vs Feel", f"{feats['think_vs_feel'] * 100:.0f}% T")
            m[3].metric("❓ Questions / post", f"{feats['questions_per_post']:.2f}")
            r = st.session_state.get("result")
            if r:
                same = sum(a == b for a, b in zip(ptype, r["type"]))
                st.info(f"Compared with your slider result **{r['type']}**: {same}/4 letters match.")
            st.caption("Per-letter accuracy of this model on unseen data is roughly 64–79% (all 16 types ≈ 30%). Treat it as a fun hint, not a diagnosis.")

# ==================================================
# HOW TO USE
# ==================================================
st.markdown("---")

with st.expander("📖 How To Use MindScope AI"):
    st.subheader("Step 1")
    st.write("Move each slider according to your personality, habits and behaviour.")

    st.subheader("Step 2")
    st.write("Complete all assessment sections:")
    st.markdown("""
    - 👥 Social Intelligence
    - 🧠 Personality Core
    - 🚀 Leadership
    - 🎯 Growth & Goals
    """)

    st.subheader("Step 3")
    st.write("Click **🚀 GENERATE PERSONALITY DNA**")

    st.subheader("Step 4")
    st.write("View your results:")
    st.markdown("""
    - 🎯 Personality Type
    - 📊 AI Confidence Score
    - 🧬 Personality DNA bars + strength meter
    - 💼 Career Match Analysis
    - 🚀 Growth Roadmap
    """)

    st.subheader("Step 5")
    st.write("Download your report using the **📄 Download Personality Report** button.")

    st.subheader("Score Guide")
    score_guide = pd.DataFrame({
        "Score": ["1-2", "3-4", "5", "6-7", "8-9", "10"],
        "Meaning": ["Very Low", "Low", "Average", "Good", "High", "Exceptional"],
    })
    st.table(score_guide)

    st.subheader("Required Libraries")
    st.code("streamlit\npandas\nnumpy\nplotly\nscikit-learn\nscipy\njoblib\nvaderSentiment", language="text")

    st.subheader("Run Application")
    st.code("streamlit run app.py", language="bash")

st.caption("MindScope AI · for self-reflection and learning – not a clinical, hiring or diagnostic tool.")
