"""DermaSync - web app (landing page + 3-step skin check).

Run:  .venv\\Scripts\\streamlit run app.py      (opens http://localhost:8501)

Home     landing page: what it does, how it works, start button
Step 1   Photo      take / upload / sample photo -> automatic photo check
Step 2   Questions  6 short lifestyle questions
Step 3   Result     plain-language result, how sure we are, why, what to do
Technical details (zones, probabilities, tables, lighting method, manual scores)
live in collapsed "details" and "expert settings" sections.
Theme colours are set in .streamlit/config.toml (white + blue).
"""
from __future__ import annotations

import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import diagnosis as dx
import vision_utils as vu

ROOT = Path(__file__).parent
SAMPLE_DIRS = [ROOT / "test_images", ROOT / "test_images" / "synthetic"]
BLUE = "#1E66F5"
STEPS = ["Photo", "Questions", "Result"]

UPLOAD, CAMERA, SAMPLE = "Upload a photo", "Take a photo", "Use a sample"
SOURCES = [UPLOAD, CAMERA, SAMPLE]      # upload first: the camera only turns on if chosen
LIGHTING = {
    "Automatic (recommended)": "white_paper",   # white paper if found, else Gray-World
    "Gray-World only": "gray_world",
    "No colour correction": "none",
}
WATER = ["Filtered / bottled", "Tap or borewell (hard water)"]
SMOG = ["Mostly clean air", "Often smoggy / polluted"]
CREAM = ["No", "Yes"]
DEFAULT_ANSWERS = {"sleep_hours": 7, "water_glasses": 8, "stress_level": 4,
                   "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 0}

# Short, friendly versions of the photo-check messages (keyed by vision_utils issue code).
FRIENDLY_ISSUES = {
    "invalid": "This file is not a photo we can read. Try a JPG or PNG.",
    "no_face": "We couldn't find a face. Show your whole face and look at the camera.",
    "too_small": "Your face is too small in the photo. Move closer to the camera.",
    "too_dark": "The photo is too dark. Stand near a window or turn on a light.",
    "no_cheeks": "We can't see your cheeks. Move hair or hands away from your face.",
    "no_undereye": "We can't see under your eyes. Take off your glasses and try again.",
    "multi_face": "More than one face. We used the biggest one.",
    "small_face": "Your face is a bit small. Moving closer helps.",
    "dark": "The photo is a bit dark. More light helps.",
    "bright": "The photo is very bright. Move away from strong light.",
    "glare": "There is shine on your face. Avoid flash and lamps.",
    "blur": "The photo is blurry. Hold the camera still.",
    "turned": "Your head is turned. Look straight at the camera.",
    "glasses": "Glasses found. Taking them off gives a better result.",
    "covered_forehead": "Hair covers your forehead.",
    "covered_jawline": "A beard or shadow covers your jaw.",
    "partial_forehead": "Some hair is over your forehead.",
    "partial_jawline": "A beard covers part of your jaw.",
    "paper_overexposed": "The white paper is too bright. Tilt it away from the light.",
    "partial_face": "Only part of your face is visible. Show your whole face for a better result.",
    "no_background": "Very little background, so colours were used as taken.",
}

st.set_page_config(page_title="DermaSync - Skin check", page_icon="🩺", layout="centered")
st.markdown(f"""
<style>
  #MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
  .block-container {{ padding-top: 1.5rem; max-width: 780px; }}
  div.stButton > button, div.stFormSubmitButton > button {{
      border-radius: 12px; padding: .65rem 1.2rem; font-weight: 600; }}
  .ds-nav {{ display: flex; align-items: center; justify-content: space-between;
             padding-bottom: .9rem; border-bottom: 1px solid #EEF2F7; margin-bottom: 1.4rem; }}
  .ds-brand {{ font-weight: 800; font-size: 1.35rem; color: {BLUE}; letter-spacing: -.01em; }}
  .ds-brand span {{ color: #0F172A; }}
  .ds-tag {{ color: #64748B; font-size: .85rem; }}
  .ds-hero {{ text-align: center; padding: 2.8rem 1.2rem 2rem; border-radius: 24px;
              background: linear-gradient(180deg, #EEF4FF 0%, #FFFFFF 100%); }}
  .ds-pill {{ display: inline-block; background: #E0EAFF; color: {BLUE}; padding: .25rem .85rem;
              border-radius: 999px; font-size: .8rem; font-weight: 600; margin-bottom: 1rem; }}
  .ds-hero h1 {{ font-size: 2.5rem; line-height: 1.15; margin: 0 0 .8rem; color: #0F172A; }}
  .ds-hero h1 em {{ font-style: normal; color: {BLUE}; }}
  .ds-hero p {{ font-size: 1.1rem; color: #475569; max-width: 540px; margin: 0 auto; }}
  .ds-section {{ font-weight: 700; font-size: 1.15rem; margin: 2rem 0 .8rem; color: #0F172A; }}
  .ds-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; }}
  .ds-card {{ border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.1rem; background: #fff; }}
  .ds-ic {{ width: 38px; height: 38px; border-radius: 10px; background: #E0EAFF; color: {BLUE};
            display: flex; align-items: center; justify-content: center; font-weight: 700;
            margin-bottom: .6rem; }}
  .ds-card h4 {{ margin: 0 0 .3rem; font-size: 1rem; color: #0F172A; }}
  .ds-card p {{ margin: 0; color: #64748B; font-size: .9rem; line-height: 1.45; }}
  .ds-note {{ background: #F7FAFF; border: 1px solid #DBE5FF; border-radius: 14px; padding: .9rem 1.1rem;
              color: #334155; font-size: .92rem; }}
  .ds-steps {{ display: flex; gap: .5rem; margin: 0 0 1.6rem; }}
  .ds-step {{ flex: 1; text-align: center; font-size: .85rem; color: #94A3B8; font-weight: 600; }}
  .ds-dot {{ width: 32px; height: 32px; border-radius: 50%; margin: 0 auto .35rem; display: flex;
             align-items: center; justify-content: center; border: 2px solid #CBD5E1; }}
  .ds-step.active {{ color: {BLUE}; }}
  .ds-step.active .ds-dot {{ background: {BLUE}; border-color: {BLUE}; color: #fff; }}
  .ds-step.done {{ color: #334155; }}
  .ds-step.done .ds-dot {{ background: #E0EAFF; border-color: {BLUE}; color: {BLUE}; }}
  .ds-tips {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin-bottom: 1rem; }}
  .ds-tip {{ background: #F7FAFF; border-radius: 12px; padding: .7rem .5rem; text-align: center;
             font-size: .85rem; color: #334155; }}
  .ds-tip b {{ display: block; color: {BLUE}; font-size: 1.1rem; margin-bottom: .15rem; }}
  .ds-check {{ list-style: none; padding: 0; margin: 0; }}
  .ds-check li {{ padding: .45rem 0; border-bottom: 1px solid #F1F5F9; font-size: .95rem; color: #334155; }}
  .ds-check .i {{ display: inline-block; width: 1.4rem; font-weight: 800; }}
  .ok {{ color: #16A34A; }} .warn {{ color: #D97706; }} .err {{ color: #DC2626; }} .info {{ color: {BLUE}; }}
  .ds-result {{ border: 1px solid #DBE5FF; background: #F7FAFF; border-radius: 20px;
                padding: 1.6rem 1.2rem; text-align: center; }}
  .ds-label {{ color: #64748B; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
  .ds-result-name {{ margin: .35rem 0 .2rem; color: #0F172A; font-size: 1.9rem; }}
  .ds-sub {{ color: #64748B; font-size: .9rem; margin-bottom: .8rem; }}
  .ds-badge {{ display: inline-block; padding: .3rem .9rem; border-radius: 999px; font-weight: 600;
               font-size: .9rem; margin: 0 .2rem; }}
  .ds-badge.high {{ background: #DCFCE7; color: #166534; }}
  .ds-badge.moderate {{ background: #FEF9C3; color: #854D0E; }}
  .ds-badge.low {{ background: #FEE2E2; color: #991B1B; }}
  .ds-badge.neutral {{ background: #E0EAFF; color: {BLUE}; }}
  .ds-meaning {{ color: #334155; margin-top: .9rem; }}
  .ds-footer {{ color: #94A3B8; font-size: .8rem; text-align: center; margin-top: 2.2rem;
                padding-top: 1rem; border-top: 1px solid #EEF2F7; }}
  @media (max-width: 640px) {{
      .ds-cards {{ grid-template-columns: 1fr; }} .ds-tips {{ grid-template-columns: repeat(2, 1fr); }}
      .ds-hero h1 {{ font-size: 2rem; }} }}
</style>
""", unsafe_allow_html=True)


def html(markup: str):
    """Render our own fixed HTML snippets (never user-supplied text)."""
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Getting ready...")
def get_model():
    return dx.load_model()


@st.cache_resource(show_spinner=False)
def get_visual_model():
    return dx.load_visual_model()


@st.cache_data(show_spinner=False)
def get_reference():
    return dx.load_reference()


@st.cache_data(show_spinner=False, max_entries=20)
def run_vision(image_bytes: bytes, calibration: str) -> vu.AnalysisResult:
    bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    return vu.analyze_image(bgr, calibration=calibration)


def sample_photos() -> dict[str, Path]:
    photos = {}
    for d in SAMPLE_DIRS:
        for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            photos[str(p.relative_to(ROOT / "test_images"))] = p
    return photos


# ---------------------------------------------------------------------------
# State and navigation
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("page", "home")             # "home" or "check"
ss.setdefault("step", 0)                  # 0 photo, 1 questions, 2 result
ss.setdefault("photo", None)              # (bytes, name)
ss.setdefault("answers", dict(DEFAULT_ANSWERS))
# Settings that must survive moving between steps. Streamlit forgets a widget's value
# when the widget is not on screen, so widgets use "w_*" keys and copy into these.
ss.setdefault("lighting", "Automatic (recommended)")
ss.setdefault("source", UPLOAD)
ss.setdefault("sample", None)
ss.setdefault("use_manual", False)
ss.setdefault("manual", {k: 30 for k in dx.VISUAL_KEYS})


def keep(widget_key: str, store_key: str):
    ss[store_key] = ss[widget_key]


def keep_manual(k: str):
    ss.manual[k] = ss[f"w_manual_{k}"]


def toggle_manual():
    ss.use_manual = ss.w_use_manual
    res = current_analysis()
    if ss.use_manual and res is not None and res.ok:      # start from the measured scores
        ss.manual = dict(res.features)


def go(step: int):
    ss.page, ss.step = "check", step


def start_check(source: str | None = None):
    if source:
        ss.source = source
    go(0)


def go_home():
    ss.page = "home"


def start_over():
    ss.step, ss.photo, ss.answers = 0, None, dict(DEFAULT_ANSWERS)
    ss.use_manual = False


def current_analysis():
    if ss.photo is None:
        return None
    return run_vision(ss.photo[0], LIGHTING[ss.lighting])


def manual_scores():
    return dict(ss.manual) if ss.use_manual else None


try:
    bundle = get_model()
except FileNotFoundError as e:
    st.error(f"{e}. Run `.venv\\Scripts\\python.exe train_model.py` and reload this page.")
    st.stop()


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
def nav():
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.markdown("<div class='ds-brand'>Derma<span>Sync</span></div>"
                  "<div class='ds-tag'>Smart skin check</div>", unsafe_allow_html=True)
    if ss.page == "check":
        right.button("Home", key="nav_home", on_click=go_home, width="stretch")
    html("<div style='border-bottom:1px solid #EEF2F7;margin:.2rem 0 1.4rem'></div>")


def stepper():
    parts = []
    for i, name in enumerate(STEPS):
        cls = "active" if i == ss.step else ("done" if i < ss.step else "")
        mark = "✓" if i < ss.step else str(i + 1)
        parts.append(f"<div class='ds-step {cls}'><div class='ds-dot'>{mark}</div>{name}</div>")
    html(f"<div class='ds-steps'>{''.join(parts)}</div>")


def footer():
    html("<div class='ds-footer'>DermaSync is an educational tool, not a medical diagnosis. "
         "Your photo is only used to work out your result and is never saved.</div>")


# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------
def landing():
    html("""
    <div class='ds-hero'>
      <div class='ds-pill'>Free · 2 minutes · No sign-up</div>
      <h1>Understand your skin,<br><em>find the real cause.</em></h1>
      <p>Take a photo and answer six quick questions. DermaSync looks at your skin and your
         daily habits together to explain what may be causing the problem.</p>
    </div>""")
    st.write("")
    _, mid, _ = st.columns([1, 2, 1])
    mid.button("Start skin check", type="primary", key="start_check",
               on_click=start_check, width="stretch")
    mid.button("Try with a sample photo", key="start_sample",
               on_click=start_check, args=(SAMPLE,), width="stretch")

    html("""
    <div class='ds-section'>How it works</div>
    <div class='ds-cards'>
      <div class='ds-card'><div class='ds-ic'>1</div><h4>Take a photo</h4>
        <p>We correct the room lighting and measure five areas of your face.</p></div>
      <div class='ds-card'><div class='ds-ic'>2</div><h4>Answer 6 questions</h4>
        <p>Sleep, water, stress, the water you wash with, air pollution and creams.</p></div>
      <div class='ds-card'><div class='ds-ic'>3</div><h4>Get your result</h4>
        <p>A clear answer, how sure we are, why, and simple steps to help.</p></div>
    </div>

    <div class='ds-section'>What it looks for</div>
    <div class='ds-cards'>
      <div class='ds-card'><h4>Acne breakouts</h4><p>Red spots and pimples from blocked pores, found and counted in your photo.</p></div>
      <div class='ds-card'><h4>Stress breakouts</h4><p>Spots on the jaw and chin linked to stress and hormones.</p></div>
      <div class='ds-card'><h4>Dry, irritated skin</h4><p>Barrier damage from hard water and smog.</p></div>
      <div class='ds-card'><h4>Cream reactions</h4><p>Redness from whitening creams with hidden steroids.</p></div>
      <div class='ds-card'><h4>Tired under-eyes</h4><p>Dark circles from short sleep and too little water.</p></div>
      <div class='ds-card'><h4>Healthy skin</h4><p>Confirms when everything looks normal.</p></div>
    </div>
    <div class='ds-note' style='margin-top:.9rem'>Built for Pakistan: it accounts for borewell
      water, winter smog and unregulated formula creams. Photo measurements were checked on
      real, labelled acne, rosacea and eczema photos.</div>

    <div class='ds-section'>For the best result</div>
    <div class='ds-note'>Use daylight, take off glasses and makeup, and look straight at the camera.
      Holding a plain white sheet of paper beside your face makes the colours most accurate.</div>
    """)


# ---------------------------------------------------------------------------
# Step 1 - Photo
# ---------------------------------------------------------------------------
def step_photo():
    st.subheader("Add a photo of your face")
    html("<div class='ds-tips'>"
         "<div class='ds-tip'><b>☀</b>Good light</div><div class='ds-tip'><b>◯</b>No glasses</div>"
         "<div class='ds-tip'><b>✦</b>No makeup</div><div class='ds-tip'><b>▭</b>White paper (best)</div>"
         "</div>")

    source = st.radio("How do you want to add your photo?", SOURCES, horizontal=True,
                      index=SOURCES.index(ss.source), key="w_source",
                      on_change=keep, args=("w_source", "source"))
    new_photo = None
    if source == CAMERA:
        cam = st.camera_input("Look at the camera and click the button", key="camera")
        if cam is not None:
            new_photo = (cam.getvalue(), "webcam photo")
    elif source == UPLOAD:
        up = st.file_uploader("Choose a photo (JPG or PNG)", type=["jpg", "jpeg", "png"], key="upload")
        if up is not None:
            new_photo = (up.getvalue(), up.name)
    else:
        photos = sample_photos()
        if photos:
            names = list(photos)
            idx = names.index(ss.sample) if ss.sample in names else 0
            choice = st.selectbox("Pick a sample photo", names, index=idx, key="w_sample",
                                  on_change=keep, args=("w_sample", "sample"))
            ss.sample = choice
            new_photo = (photos[choice].read_bytes(), choice)
        else:
            st.info("No sample photos yet. Run `test_vision.py` to create them.")
    if new_photo is not None:
        ss.photo = new_photo

    with st.expander("Expert settings"):
        st.radio("Colour correction", list(LIGHTING), index=list(LIGHTING).index(ss.lighting),
                 key="w_lighting", on_change=keep, args=("w_lighting", "lighting"),
                 help="Automatic uses a white sheet of paper if it is in the photo, "
                      "otherwise it estimates the light colour from the background.")
        st.checkbox("Skip the photo and type the 6 skin scores myself (for demos)",
                    value=ss.use_manual, key="w_use_manual", on_change=toggle_manual)
        if ss.use_manual:
            cols = st.columns(3)
            for i, k in enumerate(dx.VISUAL_KEYS):
                cols[i % 3].number_input(dx.FEATURE_LABELS[k], 0, 100, int(ss.manual.get(k, 30)),
                                     key=f"w_manual_{k}", on_change=keep_manual, args=(k,))

    if ss.use_manual:
        st.info("Using the skin scores you typed in expert settings.")
        st.button("Continue", type="primary", key="next_photo", on_click=go, args=(1,), width="stretch")
        return
    if ss.photo is None:
        st.info("Add a photo to continue.")
        return

    with st.spinner("Checking your photo..."):
        res = current_analysis()
    show_photo_check(res)
    if res.ok:
        st.button("Continue", type="primary", key="next_photo", on_click=go, args=(1,), width="stretch")


def show_photo_check(res: vu.AnalysisResult):
    st.markdown("##### Photo check")
    left, right = st.columns([1, 1.25], gap="medium")
    if res.annotated is not None:
        left.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width="stretch",
                   caption="Coloured areas are what we measure")
    items = []
    if res.features:
        items.append(("ok", "✓", "Face found"))
    if res.calibration == "white_paper":
        items.append(("ok", "✓", "White paper found: colours corrected exactly"))
    elif res.calibration == "gray_world":
        items.append(("info", "i", "No white paper: colours estimated from the background"))
    for i in res.issues:
        if i.get("code") == "no_paper":
            continue
        cls, mark = ("err", "✕") if i["level"] == "error" else ("warn", "!")
        items.append((cls, mark, FRIENDLY_ISSUES.get(i.get("code"), i["message"])))
    right.markdown("<ul class='ds-check'>" + "".join(
        f"<li><span class='i {c}'>{m}</span>{t}</li>" for c, m, t in items) + "</ul>",
        unsafe_allow_html=True)

    codes = [i.get("code") for i in res.issues]
    if not res.ok:
        st.error("We can't use this photo. Please fix the problem marked ✕ and try again.")
    elif set(codes) & dx.MAJOR_PHOTO_ISSUES:
        st.warning("You can continue, but fixing the points marked ! gives a more accurate result.")
    else:
        st.success("Great photo.")


# ---------------------------------------------------------------------------
# Step 2 - Questions
# ---------------------------------------------------------------------------
def step_questions():
    st.subheader("A few quick questions")
    a = ss.answers
    with st.form("questions", border=False):
        sleep = st.slider("How many hours do you sleep at night?", 3, 10, a["sleep_hours"], key="q_sleep")
        water = st.slider("How many glasses of water do you drink in a day?", 1, 12,
                          a["water_glasses"], key="q_water")
        stress = st.select_slider(
            "How stressed or worried do you feel?", options=list(range(1, 11)),
            value=a["stress_level"], key="q_stress",
            format_func=lambda v: {1: "1 · calm", 5: "5 · a bit", 10: "10 · very"}.get(v, str(v)))
        water_src = st.radio("What water do you wash your face with?", WATER,
                             index=a["water_source"], horizontal=True, key="q_water_src")
        smog = st.radio("Is the air where you live smoky or polluted?", SMOG,
                        index=a["smog_exposure"], horizontal=True, key="q_smog")
        cream = st.radio("Do you use a whitening or 'formula' cream?", CREAM,
                         index=a["uses_formula_cream"], horizontal=True, key="q_cream",
                         help="Creams sold loose, mixed at a shop, or without a brand label count as formula creams.")
        st.write("")
        submitted = st.form_submit_button("See my result", type="primary", width="stretch")
    if submitted:
        ss.answers = {"sleep_hours": sleep, "water_glasses": water, "stress_level": stress,
                      "water_source": WATER.index(water_src), "smog_exposure": SMOG.index(smog),
                      "uses_formula_cream": CREAM.index(cream)}
        go(2)
        st.rerun()
    st.button("Back", key="back_photo", on_click=go, args=(0,))


# ---------------------------------------------------------------------------
# Step 3 - Result
# ---------------------------------------------------------------------------
def step_result():
    manual = manual_scores()
    res = None if manual else current_analysis()
    if manual is None and (res is None or not res.ok):
        st.info("Please add a usable photo first.")
        st.button("Back to photo", key="back_photo_missing", on_click=go, args=(0,))
        return
    visual = manual or res.features

    t0 = time.perf_counter()
    x = dx.build_features(visual, ss.answers, bundle)
    ranked = dx.predict(bundle, x)
    model_ms = (time.perf_counter() - t0) * 1000
    features = x.iloc[0].to_dict()
    looks = dx.visual_opinion(get_visual_model(), features)
    report = dx.explain(ranked, features, looks)
    codes = [] if res is None else [i.get("code") for i in res.issues]
    sure = dx.overall_certainty(report["probability"], codes)
    _, name, meaning = dx.FRIENDLY[report["diagnosis"]]
    pattern = ""
    if looks:
        lk, lp = looks[0]
        pattern = (f"<div class='ds-sub' style='margin-top:.7rem'>Photo pattern (real-photo model): "
                   f"looks most like <b>{dx.VISUAL_FRIENDLY.get(lk, lk)}</b> ({lp:.0%})</div>")

    html(f"""
    <div class='ds-result'>
      <div class='ds-label'>Your result</div>
      <h2 class='ds-result-name'>{name}</h2>
      <div class='ds-sub'>{report['diagnosis']}</div>
      <span class='ds-badge {sure['level']}'>{sure['label']}</span>
      <span class='ds-badge neutral'>Model confidence {report['probability']:.0%}</span>
      <div class='ds-meaning'>{meaning}</div>
      {pattern}
    </div>""")
    st.write("")

    for flag in report["flags"]:
        (st.error if "steroid" in flag.lower() else st.warning)(flag)
    if sure["photo_problems"]:
        problems = "; ".join(FRIENDLY_ISSUES[c].rstrip(".") for c in sure["photo_problems"])
        st.info(f"We are less sure because of the photo: {problems}. Retaking it can help.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Why we think so")
        st.markdown("\n".join(f"- {f}" for f in report["factors"][:3]))
    with c2:
        st.markdown("##### What you can do")
        st.markdown("\n".join(f"- {a}" for a in report["advice"]))
    st.caption("This is a helper tool, not a doctor. If you are worried about your skin, "
               "please see a dermatologist.")

    b1, b2, b3 = st.columns(3)
    b1.button("New photo", key="retake", on_click=go, args=(0,), width="stretch")
    b2.button("Change answers", key="change_answers", on_click=go, args=(1,), width="stretch")
    b3.button("Start again", key="start_over", on_click=start_over, type="primary", width="stretch")

    with st.expander("See the details"):
        show_details(res, report, ranked, features, model_ms, manual is not None, looks)


def show_details(res, report, ranked, features, model_ms, manual, looks=None):
    st.markdown("**Full explanation**")
    st.write(report["root_cause"])
    if len(report["factors"]) > 3:
        st.markdown("\n".join(f"- {f}" for f in report["factors"][3:]))

    st.markdown("**Probability of each condition**")
    prob_df = pd.DataFrame(ranked, columns=["Condition", "Probability"])
    chart = (
        alt.Chart(prob_df).mark_bar(cornerRadiusEnd=4)
        .encode(x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Condition:N", sort="-x", title=None),
                color=alt.condition(alt.datum.Condition == report["diagnosis"],
                                    alt.value(BLUE), alt.value("#C7D7FB")),
                tooltip=["Condition", alt.Tooltip("Probability:Q", format=".1%")])
        .properties(height=190)
    )
    st.altair_chart(chart, width="stretch")

    if looks:
        vm = get_visual_model()
        st.markdown("**Photo pattern (real-photo model)**")
        st.dataframe(pd.DataFrame([{"Pattern": c, "Probability": f"{p:.0%}"} for c, p in looks]),
                     hide_index=True, width="stretch")
        st.caption("A second model trained on real, labelled DermNet photos (acne, eczema, rosacea). "
                   f"Balanced accuracy on unseen test photos: "
                   f"{vm['metrics']['test']['test_balanced_accuracy']:.0%} (guessing: 33%).")

    reference = get_reference()
    rows = []
    for k in dx.VISUAL_KEYS + dx.FORM_KEYS:
        binary = k in ("water_source", "smog_exposure", "uses_formula_cream")
        row = {"Input": dx.FEATURE_LABELS[k],
               "From": ("Typed in" if manual else "Photo") if k in dx.VISUAL_KEYS else "Questions",
               "You": ("Yes" if features[k] == 1 else "No") if binary else int(features[k])}
        if reference is not None:
            v = reference.loc[dx.HEALTHY, k]
            row["Typical healthy"] = f"{v:.0%} yes" if binary else v
        rows.append(row)
    st.markdown(f"**Your {len(rows)} inputs**")
    st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")

    if res is not None:
        if res.annotated is not None:
            st.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width=320,
                     caption="R = redness, D = under-eye darkness (0-100), red circles = spots found")
        zdf = pd.DataFrame([
            {"Zone": z.replace("_", " ").capitalize(), "Redness": s["redness_score"],
             "Roughness": s["roughness_score"], "Spots": s.get("spots", "-"),
             "Visible skin": f"{s['coverage']:.0%}"}
            for z, s in res.zone_stats.items()])
        st.markdown("**Zone measurements (0-100)**")
        st.dataframe(zdf.astype(str), hide_index=True, width="stretch")
        used = {"white_paper": "white paper", "gray_world": "Gray-World", "none": "none"}[res.calibration]
        st.caption(f"Colour correction: {used} (B/G/R gains {res.gains}). "
                   f"Photo analysis {res.elapsed_ms:.0f} ms, model {model_ms:.0f} ms.")
    m = bundle["metrics"]
    st.caption(f"Model: Random Forest on 10,500 synthetic records. Test accuracy "
               f"{m['test_accuracy']:.1%}, macro F1 {m['test_macro_f1']:.3f}.")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
nav()
if ss.page == "home":
    landing()
else:
    stepper()
    [step_photo, step_questions, step_result][ss.step]()
footer()
