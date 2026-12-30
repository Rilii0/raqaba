import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="RAQABA Terminal", page_icon="✈️", layout="wide")

# مكان ملفات البيانات
FOLDER = Path(__file__).parent

# ألوان المشروع
BLUE, SKY, INK, GREY = "#004AAD", "#9DB7DD", "#1B2A41", "#5B6B84"

# الخدمات الست وأسماؤها في الصفحة
SERVICES = {
    "seat_comfort": "Seat comfort",
    "cabin_service": "Cabin crew",
    "food_bev": "Food & drinks",
    "entertainment": "Entertainment",
    "ground_service": "Ground service",
    "value_for_money": "Value for money",
}

# ---------------------------------------------------------------- الشكل
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=B612+Mono:wght@400;700&family=Poppins:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .tag span, .say, .say small, .note, .pass small, .stApp label, .stApp button, .stApp input {font-family:'Poppins',sans-serif;}
.stApp h1, .stApp h2, .stApp h3 {font-family:'Poppins',sans-serif; color:#1B2A41; letter-spacing:-.01em;}
.block-container {padding-top:3.2rem; max-width:1180px;}

/* القائمة الجانبية: لوحات البوابات */
[data-testid="stSidebar"] {background:#0E1A2E;}
[data-testid="stSidebar"] * {color:#E9EEF7;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.4rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:.6rem .75rem; border-radius:8px; background:#17263F; cursor:pointer;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#21365A;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#FFC629;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {color:#0E1A2E; font-weight:600;}
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] [role="radiogroup"], [data-testid="stSidebar"] [role="radiogroup"] > div {width:100%;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not(:only-child) {display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:focus-within {outline:2px solid #FFC629; outline-offset:2px;}
.brand {font:700 1.5rem 'B612 Mono',monospace; letter-spacing:.12em; margin:0;}
.brandsub {font-size:.82rem; color:#A9B8D0 !important; margin:.1rem 0 1.1rem;}

/* الواجهة الرئيسية */
.hero {background:#0E1A2E; border-radius:16px; padding:2.4rem 2.4rem 1.4rem; overflow:hidden;}
.hero h1 {color:#fff !important; font-size:clamp(1.8rem,4vw,2.9rem); line-height:1.15; margin:0; padding:0; max-width:22ch;}
.hero p {color:#C9D5E8; max-width:58ch; margin:.9rem 0 0; font-size:1.02rem;}
.hero svg {display:block; width:100%; height:auto; margin-top:.6rem;}
.plane {offset-path:path('M20,92 C240,10 640,10 1000,70'); animation:fly 9s ease-in-out infinite;}
@keyframes fly {from{offset-distance:0%} to{offset-distance:100%}}
@media (prefers-reduced-motion:reduce){.plane{animation:none; offset-distance:60%}}

/* بطاقات الأرقام على شكل بطاقة شنطة */
.tags {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:1.1rem 0 .4rem;}
.tag {background:#fff; border-radius:12px; padding:1rem 1.1rem 1rem 2.7rem; position:relative;}
.tag:before {content:""; position:absolute; left:1.05rem; top:1.3rem; width:13px; height:13px; border-radius:50%; background:#F4F1EB; box-shadow:inset 0 0 0 2px #9DB7DD;}
.tag b {display:block; font:700 1.6rem 'B612 Mono',monospace; color:#004AAD; line-height:1.2;}
.tag span {font-size:.88rem; color:#5B6B84;}

/* لوحة الرحلات */
.board {background:#0B1220; border-radius:12px; padding:.5rem 1.1rem 1rem; overflow-x:auto; margin:.4rem 0 1rem;}
.board table {width:100%; border-collapse:collapse; font-family:'B612 Mono',monospace; min-width:520px;}
.board th {color:#8FA3C2; font-size:.76rem; font-weight:400; text-align:left; padding:.75rem .5rem; border:0;}
.board td {color:#FFD25A; font-size:.95rem; padding:.55rem .5rem; border:0; border-top:1px solid #1C2A42; white-space:nowrap;}
.board .n {text-align:right;}
.good {color:#7BE0A3 !important;} .mid {color:#FFD25A !important;} .low {color:#FF9A8B !important;}

/* بطاقة الصعود */
.pass {display:flex; background:#fff; border-radius:16px; overflow:hidden; margin:.3rem 0 1rem;}
.pass .main {flex:1; padding:1.3rem 1.5rem; min-width:0;}
.pass .stub {width:34%; min-width:150px; padding:1.3rem 1.2rem; border-left:2px dashed #C9D5E8;}
.pass .top {background:#004AAD; color:#fff; margin:-1.3rem -1.5rem 1.1rem; padding:.7rem 1.5rem; font:700 .95rem 'B612 Mono',monospace;}
.pass .stub .top {margin:-1.3rem -1.2rem 1.1rem; padding:.7rem 1.2rem;}
.pass.no .top {background:#A8322A;}
.pass small {display:block; color:#5B6B84; font-size:.8rem;}
.pass .big {font:700 1.55rem 'B612 Mono',monospace; color:#1B2A41; line-height:1.25; margin-bottom:.8rem;}
.pass .rate {font:700 2.5rem 'B612 Mono',monospace; color:#1B2A41; line-height:1.1;}
.seats {display:grid; grid-template-columns:repeat(3,1fr); gap:.6rem .8rem;}
.seats b {font:700 1.02rem 'B612 Mono',monospace;}
.bar {height:38px; margin-top:.9rem; background:repeating-linear-gradient(90deg,#1B2A41 0 2px,transparent 2px 5px,#1B2A41 5px 9px,transparent 9px 11px);}
@media (max-width:640px){.pass{flex-direction:column}.pass .stub{width:auto;border-left:0;border-top:2px dashed #C9D5E8}.hero{padding:1.6rem 1.2rem 1rem}}

.say {background:#fff; border-radius:12px; padding:1rem 1.2rem; margin:.6rem 0; color:#1B2A41; line-height:1.6;}
.say small {display:block; color:#5B6B84; margin-bottom:.35rem;}
.note {background:#DFE8F6; border-radius:12px; padding:.95rem 1.2rem; margin:.7rem 0; color:#1B2A41;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- البيانات والمودلز
@st.cache_data
def load_data():
    df = pd.read_parquet(FOLDER / "reviews_data.parquet")
    df["recommended_number"] = (df["recommended"] == "yes").astype(int)
    return df, pd.read_parquet(FOLDER / "contradiction_reviews.parquet")


@st.cache_data
def load_answers():
    with open(FOLDER / "notebook_answers.json", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def train_models(df):
    # نفس خطوات النوتبوك: حذف التقييم العام الناقص، التقسيم، ثم الوسيط من التدريب
    data = df.dropna(subset=["overall"])
    x = data[list(SERVICES)]
    x_tr, x_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        x, data["overall"], data["recommended_number"], test_size=0.2, random_state=42)
    x_tr = x_tr.fillna(x_tr.median())
    reg = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=20, max_depth=5, random_state=42)).fit(x_tr, yr_tr)
    clf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)).fit(x_tr, yc_tr)
    return reg, clf


@st.cache_data
def passenger_groups(df):
    # تقسيم المسافرين إلى 3 مجموعات مثل النوتبوك
    people = df.dropna(subset=list(SERVICES)).copy()
    scaled = StandardScaler().fit_transform(people[list(SERVICES)])
    people["group"] = KMeans(n_clusters=3, random_state=42).fit_predict(PCA(n_components=2).fit_transform(scaled))
    table = people.groupby("group")[list(SERVICES) + ["recommended_number"]].mean()
    table["size"] = people["group"].value_counts()
    table = table.sort_values("recommended_number", ascending=False)
    table.index = ["Satisfied", "Hesitant", "Unsatisfied"]
    return table


@st.cache_resource
def build_search(texts):
    # تقسيم التعليقات إلى أجزاء ثم تحويلها إلى أرقام
    parts, source = [], []
    for i, text in enumerate(texts):
        for start in range(0, len(text), 500):
            part = text[start:start + 500]
            if len(part) >= 200:
                parts.append(part)
                source.append(i)
    words = list(ENGLISH_STOP_WORDS) + ["flight", "flights", "airline", "airlines", "plane", "passengers", "passenger", "happened"]
    tfidf = TfidfVectorizer(stop_words=words, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return tfidf, tfidf.fit_transform(parts), source


df, contradiction = load_data()
reg, clf = train_models(df)


def show(fig, height=360):
    top = 40 if len(fig.data) > 1 else 5  # مساحة فوق الرسمة للتوضيح
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=top, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins", color=INK, size=13), legend=dict(orientation="h", y=1.12, x=0), bargap=0.35)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#DDD8CD", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def compare_bars(names, no, yes, label_no="Did not recommend", label_yes="Recommended"):
    fig = go.Figure()
    fig.add_bar(name=label_no, x=names, y=no, marker_color=SKY, text=[f"{v:.2f}" for v in no], textposition="outside")
    fig.add_bar(name=label_yes, x=names, y=yes, marker_color=BLUE, text=[f"{v:.2f}" for v in yes], textposition="outside")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 5.6], title="Average rating (out of 5)")
    return fig


def rate_bars(rate):
    fig = go.Figure(go.Bar(x=rate.values, y=rate.index, orientation="h", marker_color=BLUE,
                           text=[f"{v:.1f}%" for v in rate.values], textposition="outside"))
    fig.update_xaxes(range=[0, 100], visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def status(rate):
    if rate >= 60:
        return "RECOMMENDED", "good"
    if rate >= 40:
        return "MIXED", "mid"
    return "NOT RECOMMENDED", "low"


# ---------------------------------------------------------------- القائمة
PAGES = ["Check-in hall", "Departures board", "Boarding pass", "The contradiction", "Control tower", "Information desk"]
with st.sidebar:
    st.markdown('<p class="brand">RAQABA</p><p class="brandsub">Airline passenger experience</p>', unsafe_allow_html=True)
    page = st.radio("Choose a gate", PAGES, label_visibility="collapsed",
                    format_func=lambda p: f"Gate {PAGES.index(p) + 1}  ·  {p}")
    st.caption("Skytrax airline reviews, 2002 to June 2019")

# ================================================================ 1
if page == "Check-in hall":
    st.markdown(
        """
<div class="hero">
<h1>They liked the seat and the crew. Why did they say no?</h1>
<p>Some passengers give the seat and the crew a high rating, but they do not recommend the airline.
RAQABA studies this contradiction and predicts the recommendation from the ratings.</p>
<svg viewBox="0 0 1040 120" role="img" aria-label="A plane flying along its route">
<path d="M20,92 C240,10 640,10 1000,70" fill="none" stroke="#5C7299" stroke-width="2" stroke-dasharray="3 9" stroke-linecap="round"/>
<circle cx="20" cy="92" r="6" fill="#FFC629"/><circle cx="1000" cy="70" r="6" fill="#FFC629"/>
<g class="plane"><path d="M22 0 L4 -5 L-6 -20 L-12 -20 L-7 -5 L-17 -4 L-22 -10 L-26 -10 L-23 0 L-26 10 L-22 10 L-17 4 L-7 5 L-12 20 L-6 20 L4 5 Z" fill="#fff"/></g>
</svg>
</div>""", unsafe_allow_html=True)

    st.markdown(
        f"""<div class="tags">
<div class="tag"><b>{len(df):,}</b><span>reviews from {df['airline'].nunique()} airlines</span></div>
<div class="tag"><b>{df['recommended_number'].mean() * 100:.1f}%</b><span>of passengers recommend the airline</span></div>
<div class="tag"><b>{len(contradiction):,}</b><span>liked the seat and crew but said no</span></div>
<div class="tag"><b>94%</b><span>accuracy of the recommendation model</span></div>
</div>""", unsafe_allow_html=True)

    st.subheader("Where do you want to go?")
    rows = [
        ("Gate 2", "Departures board", "Compare the airlines"),
        ("Gate 3", "Boarding pass", "Predict if a passenger will recommend"),
        ("Gate 4", "The contradiction", "See why satisfied passengers said no"),
        ("Gate 5", "Control tower", "Explore the main results"),
        ("Gate 6", "Information desk", "Ask a question to the reviews"),
    ]
    body = "".join(f"<tr><td>{g}</td><td>{n}</td><td class='good'>{d}</td></tr>" for g, n, d in rows)
    st.markdown(f"<div class='board'><table><tr><th>Gate</th><th>Destination</th><th>What you can do there</th></tr>{body}</table></div>",
                unsafe_allow_html=True)
    st.caption("Use the menu on the side to go to a gate.")

# ================================================================ 2
elif page == "Departures board":
    st.title("Departures board")
    st.write("Compare the airlines by the share of passengers who recommend them.")
    a, b, c = st.columns(3)
    cabin = a.selectbox("Cabin class", ["All"] + sorted(set(df["cabin"]) - {"Not specified"}))
    traveller = b.selectbox("Traveller type", ["All"] + sorted(set(df["traveller_type"]) - {"Not specified"}))
    order = c.selectbox("Show first", ["Highest rate", "Lowest rate", "Most reviews"])
    minimum = st.slider("Minimum number of reviews for each airline", 50, 1000, 500, 50)

    view = df
    if cabin != "All":
        view = view[view["cabin"] == cabin]
    if traveller != "All":
        view = view[view["traveller_type"] == traveller]
    table = view.groupby("airline")["recommended_number"].agg(reviews="count", rate="mean")
    table["rate"] *= 100
    table = table[table["reviews"] >= minimum]

    if table.empty:
        st.info("No airline has this many reviews with these filters. Lower the minimum number of reviews.")
    else:
        key = "reviews" if order == "Most reviews" else "rate"
        table = table.sort_values(key, ascending=order == "Lowest rate")
        body = ""
        for name, row in table.head(10).iterrows():
            text, color = status(row["rate"])
            body += (f"<tr><td>{html.escape(name)}</td><td class='n'>{int(row['reviews']):,}</td>"
                     f"<td class='n'>{row['rate']:.1f}%</td><td class='{color}'>{text}</td></tr>")
        st.markdown("<div class='board'><table><tr><th>Airline</th><th class='n'>Reviews</th><th class='n'>Rate</th><th>Status</th></tr>"
                    + body + "</table></div>", unsafe_allow_html=True)
        st.caption(f"Showing {min(10, len(table))} of {len(table)} airlines. Recommended: 60% or more. Mixed: 40% to 60%. Not recommended: less than 40%.")

        st.subheader("Look closer at one airline")
        airline = st.selectbox("Airline", sorted(table.index))
        mine = view[view["airline"] == airline][list(SERVICES)].mean()
        show(compare_bars(list(SERVICES.values()), view[list(SERVICES)].mean(), mine, "All airlines", airline))

# ================================================================ 3
elif page == "Boarding pass":
    st.title("Boarding pass")
    st.write("Rate a trip and the model will predict if this passenger recommends the airline.")

    examples = {
        "Weak ground service and price": [5, 5, 4, 4, 1, 2],
        "Everything was good": [5, 5, 4, 4, 5, 5],
        "Average trip": [3, 3, 3, 3, 3, 3],
    }
    for s in SERVICES:
        st.session_state.setdefault(s, dict(zip(SERVICES, examples["Weak ground service and price"]))[s])

    def use_example(values):
        for s, v in zip(SERVICES, values):
            st.session_state[s] = v

    cols = st.columns(3)
    for col, (name, values) in zip(cols, examples.items()):
        col.button(name, on_click=use_example, args=(values,), width="stretch")

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        ratings = {s: st.slider(label, 1, 5, key=s) for s, label in SERVICES.items()}

    trip = pd.DataFrame([ratings])
    rating = reg.predict(trip)[0]
    says_yes = clf.predict(trip)[0] == 1

    with right:
        seats = "".join(f"<div><small>{label}</small><b>{ratings[s]} / 5</b></div>" for s, label in SERVICES.items())
        st.markdown(
            f"""<div class="pass {'' if says_yes else 'no'}">
<div class="main"><div class="top">BOARDING PASS</div>
<small>Will the passenger recommend the airline?</small>
<div class="big">{'YES, RECOMMENDS' if says_yes else 'NO, DOES NOT RECOMMEND'}</div>
<div class="seats">{seats}</div></div>
<div class="stub"><div class="top">RESULT</div><small>Expected rating</small>
<div class="rate">{rating:.1f}</div><small>out of 10</small><div class="bar"></div></div></div>""", unsafe_allow_html=True)

        # أي خدمة لو تغيرت لحالها يتغير الجواب؟
        changes = []
        for s, label in SERVICES.items():
            steps = range(ratings[s] - 1, 0, -1) if says_yes else range(ratings[s] + 1, 6)
            for v in steps:
                if (clf.predict(trip.assign(**{s: v}))[0] == 1) != says_yes:
                    changes.append((label, ratings[s], v))
                    break
        st.markdown(f"**What would change the answer to {'no' if says_yes else 'yes'}?**")
        if changes:
            body = "".join(f"<tr><td>{l}</td><td class='n'>{o}</td><td class='n {'low' if says_yes else 'good'}'>{n}</td></tr>" for l, o, n in changes)
            st.markdown(f"<div class='board'><table style='min-width:0'><tr><th>Change only this service</th><th class='n'>From</th><th class='n'>To</th></tr>{body}</table></div>",
                        unsafe_allow_html=True)
        else:
            st.info("Changing one service is not enough. More than one service has to change.")
    st.caption("The model learned from past reviews. It shows what is related to the recommendation, not a proven cause.")

# ================================================================ 4
elif page == "The contradiction":
    st.title("The contradiction")
    st.write("These passengers rated the seat and the crew 4 or 5 out of 5. Most of them recommend the airline, but some of them said no.")

    liked = df[(df["seat_comfort"] >= 4) & (df["cabin_service"] >= 4)]
    count = liked[liked["recommended"] == "no"]["airline"].value_counts()
    airline = st.selectbox("Airline", ["All airlines"] + list(count.index),
                           format_func=lambda n: n if n == "All airlines" else f"{n} ({count[n]})")
    if airline != "All airlines":
        liked = liked[liked["airline"] == airline]
        texts = contradiction[contradiction["airline"] == airline]
    else:
        texts = contradiction
    no, yes = liked[liked["recommended"] == "no"], liked[liked["recommended"] == "yes"]

    st.markdown(
        f"""<div class="tags">
<div class="tag"><b>{len(liked):,}</b><span>liked the seat and the crew</span></div>
<div class="tag"><b>{len(no):,}</b><span>of them did not recommend</span></div>
<div class="tag"><b>{len(no) / len(liked) * 100:.1f}%</b><span>contradiction rate</span></div></div>""", unsafe_allow_html=True)

    st.subheader("What was different for them?")
    others = ["ground_service", "value_for_money", "food_bev", "entertainment"]
    show(compare_bars([SERVICES[s] for s in others], no[others].mean(), yes[others].mean()))
    gap = (yes[others].mean() - no[others].mean()).dropna()
    if len(no) >= 10 and len(gap):
        st.markdown(f"<div class='note'>The biggest difference is in <b>{SERVICES[gap.idxmax()].lower()}</b>, "
                    f"{gap.max():.2f} points lower for the passengers who said no.</div>", unsafe_allow_html=True)
    elif len(no) < 10:
        st.caption("This airline has fewer than 10 of these passengers, so read the averages with care.")

    st.subheader("Read what they wrote")
    if st.button("Show another review") or st.session_state.get("review_airline") != airline:
        st.session_state["review_airline"] = airline
        st.session_state["review_row"] = int(texts.sample(1).index[0])
    r = contradiction.loc[st.session_state["review_row"]]
    st.markdown(f"<div class='say'><small>{html.escape(r['airline'])}, {r['review_date']:%B %Y}. Seat {r['seat_comfort']:.0f}/5, crew {r['cabin_service']:.0f}/5</small>"
                f"{html.escape(r['customer_review'])}</div>", unsafe_allow_html=True)

# ================================================================ 5
elif page == "Control tower":
    st.title("Control tower")
    st.write("The main results of the project in one place.")

    st.subheader("The recommendation rate went down over the years")
    s = df.set_index("review_date")["recommended_number"].resample("MS").mean()["2011":"2019-06"] * 100
    years = st.slider("Years", 2011, 2019, (2011, 2019))
    s = s[str(years[0]):str(years[1])]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, line=dict(color=BLUE, width=2.5), hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
    fig.update_yaxes(title="Recommendation rate (%)", range=[0, 100])
    show(fig, 320)

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("By cabin class")
        show(rate_bars(df[df["cabin"] != "Not specified"].groupby("cabin")["recommended_number"].mean().sort_values(ascending=False) * 100), 250)
    with b:
        st.subheader("By traveller type")
        show(rate_bars(df[df["traveller_type"] != "Not specified"].groupby("traveller_type")["recommended_number"].mean().sort_values(ascending=False) * 100), 250)

    st.subheader("Three types of passengers")
    groups = passenger_groups(df)
    about = {"Satisfied": "High ratings in all services", "Hesitant": "Average ratings, their opinion is not decided", "Unsatisfied": "Low ratings in all services"}
    st.markdown('<div class="tags">' + "".join(
        f"<div class='tag'><b>{row['recommended_number'] * 100:.0f}%</b><span><strong>{name}</strong>, {int(row['size']):,} passengers<br>{about[name]}</span></div>"
        for name, row in groups.iterrows()) + "</div>", unsafe_allow_html=True)
    st.caption("The number is the share of each group that recommends the airline. It covers passengers who rated all six services.")

    st.subheader("What does the model look at the most?")
    imp = pd.Series(clf.named_steps["randomforestclassifier"].feature_importances_ * 100, index=SERVICES.values()).sort_values(ascending=False)
    show(rate_bars(imp), 300)

# ================================================================ 6
else:
    st.title("Information desk")
    st.write("Ask about the passengers who liked the seat and the crew but did not recommend the airline.")
    saved_tab, search_tab = st.tabs(["Answers from the notebook", "Search the reviews yourself"])

    # أسئلة الـ RAG الثلاثة مع إجاباتها المحفوظة من النوتبوك
    with saved_tab:
        saved = load_answers()
        choice = st.radio("Choose a question", range(len(saved)), format_func=lambda n: saved[n]["question"])
        item = saved[choice]

        st.subheader("1. The closest reviews")
        for col, (n, r) in zip(st.columns(3), enumerate(item["reviews"], 1)):
            text = html.escape(r["text"].lstrip(". "))
            col.markdown(f"<div class='say' style='font-size:.9rem'><small>[{n}] {html.escape(r['airline'])}, {r['date']}</small>{text}</div>",
                         unsafe_allow_html=True)
        st.caption("Each one is a part of a longer review, so it can start or end in the middle of a sentence.")

        st.subheader("2. The answer from Gemini")
        st.markdown("\n".join(f"- {line}" for line in item["answer"]))
        st.markdown(f"**Interpretation:** {item['meaning']}")
        st.markdown(f"**Recommendation:** {item['advice']}")

        st.subheader("3. My opinion as the analyst")
        st.markdown(f"<div class='note'><b>Is the answer correct?</b><br>{html.escape(item['right'])}<br><br>"
                    f"<b>My decision</b><br>{html.escape(item['decision'])}</div>", unsafe_allow_html=True)
        st.caption("These answers are saved from the project notebook, translated from Arabic and shortened. Nothing is generated live here.")

    # بحث حر في التعليقات
    with search_tab:
        question = st.text_input("Your question in English", placeholder="Example: What happened with lost baggage?")
        tfidf, vectors, source = build_search(contradiction["customer_review"].tolist())
        if question.strip():
            scores = cosine_similarity(tfidf.transform([question]), vectors)[0]
            found = []
            for i in scores.argsort()[::-1]:
                if scores[i] <= 0 or len(found) == 3:
                    break
                if source[i] not in found:
                    found.append(source[i])
            if not found:
                st.info("No review matches this question. Try other words, for example: delay, refund, baggage, food.")
            for n, i in enumerate(found, 1):
                r = contradiction.iloc[i]
                st.markdown(f"<div class='say'><small>Review {n}. {html.escape(r['airline'])}, {r['review_date']:%B %Y}</small>{html.escape(r['customer_review'])}</div>",
                            unsafe_allow_html=True)
        st.caption("You get the closest real reviews, without a written answer. This search matches words (TF-IDF), while the notebook uses a language model that matches the meaning.")
