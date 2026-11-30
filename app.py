"""Adaptive Tutor: HMM (Bayesian Knowledge Tracing) + Decision Network. Run: streamlit run app.py"""
import random
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Adaptive Tutor", page_icon="🎓", layout="wide")

# ---------- Model settings (same as the Colab notebook) ----------
SKILLS = ["Fractions", "Decimals", "Percentages", "Ratios"]
DIFFS = ["Easy", "Medium", "Hard"]
P_INIT, P_LEARN, MASTERY = 0.30, 0.15, 0.95
SLIP = [0.05, 0.10, 0.20]     # knows it, answers wrong
GUESS = [0.30, 0.20, 0.10]    # doesn't know, answers right
U_NO = [6, 3, -3]             # utility if NOT known (Easy, Medium, Hard)
U_YES = [1, 5, 9]             # utility if known


# ---------- HMM: update belief after one answer ----------
def update(p, correct, d):
    if correct:
        num, other = p * (1 - SLIP[d]), (1 - p) * GUESS[d]
    else:
        num, other = p * SLIP[d], (1 - p) * (1 - GUESS[d])
    post = num / (num + other)              # Bayes' rule
    return post + (1 - post) * P_LEARN      # chance of learning


# ---------- Decision network: expected utility of each difficulty ----------
def expected_utility(p):
    return [p * U_YES[d] + (1 - p) * U_NO[d] for d in range(3)]


# ---------- Question generators [skill][difficulty] ----------
ri = random.randint
def q_frac(d):
    if d == 0: n = 2 * ri(2, 10); return f"What is 1/2 of {n}?", n / 2
    if d == 1: n = 4 * ri(2, 10); return f"What is 3/4 of {n}?", 3 * n / 4
    a, b = 3 * ri(2, 8), 4 * ri(2, 8); return f"What is 2/3 of {a} plus 1/4 of {b}?", 2 * a / 3 + b / 4
def q_dec(d):
    if d == 0: x, y = ri(11, 99) / 10, ri(11, 99) / 10; return f"{x} + {y} = ?", round(x + y, 2)
    if d == 1: x, y = ri(2, 9) / 10, ri(2, 9); return f"{x} × {y} = ?", round(x * y, 2)
    x, y = ri(12, 49) / 10, ri(12, 29) / 10; return f"{x} × {y} = ?", round(x * y, 2)
def q_pct(d):
    if d == 0: n = 10 * ri(2, 30); return f"What is 10% of {n}?", n / 10
    if d == 1: n = 4 * ri(5, 40); return f"What is 25% of {n}?", n / 4
    p, r = 20 * ri(2, 15), random.choice([5, 10, 15, 20, 25, 30]); return f"A price of {p} rises by {r}%. What is the new price?", round(p * (1 + r / 100), 2)
def q_ratio(d):
    if d == 0: k = ri(2, 12); return f"Boys to girls is 1:2. There are {k} boys. How many girls?", 2 * k
    if d == 1:
        a, b = random.choice([(2, 3), (1, 3), (3, 5), (2, 5), (1, 4)]); t = (a + b) * ri(3, 9)
        return f"Share {t} in the ratio {a}:{b}. How big is the larger share?", max(a, b) * t / (a + b)
    a, b, c = random.choice([(2, 3, 5), (1, 2, 3), (3, 4, 5), (2, 5, 3)]); k = ri(2, 8)
    return f"Share {(a + b + c) * k} in the ratio {a}:{b}:{c}. What is the second share?", b * k
GEN = [q_frac, q_dec, q_pct, q_ratio]


# ---------- Session state ----------
def pick_next():
    """Weakest skill -> best difficulty by expected utility."""
    b = st.session_state.belief
    if min(b) >= MASTERY:
        st.session_state.q = None
        return
    s = b.index(min(b))
    eu = expected_utility(b[s])
    d = eu.index(max(eu))
    text, ans = GEN[s](d)
    st.session_state.q = dict(skill=s, diff=d, text=text, ans=ans, eu=eu)

def new_session():
    st.session_state.belief = [P_INIT] * 4
    st.session_state.n = 0
    st.session_state.log = []
    st.session_state.hist = [[P_INIT] * 4]
    st.session_state.feedback = ""
    pick_next()

if "belief" not in st.session_state:
    new_session()

S = st.session_state

# ---------- Page ----------
st.title("🎓 Adaptive Tutor")
st.caption("The app only sees right/wrong answers. An HMM estimates what you know; a decision network picks your next question.")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Your question")
    if S.feedback:
        (st.success if S.feedback.startswith("✅") else st.error)(S.feedback)
    q = S.q
    if q is None:
        st.balloons()
        st.success(f"All four skills reached {int(MASTERY*100)}%. Mastered in {S.n} questions!")
    else:
        st.markdown(f"`{SKILLS[q['skill']]}` · `{DIFFS[q['diff']]}` · Question {S.n + 1}")
        st.markdown(f"### {q['text']}")
        with st.form("answer_form", clear_on_submit=True):
            raw = st.text_input("Your answer (round to 2 decimals if needed)")
            sent = st.form_submit_button("Submit")
        val = None
        if sent:
            try:
                val = float(raw.replace(",", "."))
            except ValueError:
                st.warning("Please type a number.")
        if val is not None:
            ok = abs(val - q["ans"]) < 0.006
            s, d = q["skill"], q["diff"]
            old = S.belief[s]
            S.belief[s] = update(old, ok, d)
            S.n += 1
            S.log.insert(0, dict(Q=S.n, Skill=SKILLS[s], Difficulty=DIFFS[d],
                                 Result="right" if ok else "wrong",
                                 Before=f"{old:.0%}", After=f"{S.belief[s]:.0%}"))
            S.hist.append(list(S.belief))
            S.feedback = "✅ Correct!" if ok else f"❌ Not quite. The answer was {q['ans']:g}."
            pick_next()
            st.rerun()
    if st.button("Restart session"):
        new_session()
        st.rerun()

with right:
    st.subheader("Estimated knowledge  P(known)")
    for i, name in enumerate(SKILLS):
        p = S.belief[i]
        st.progress(min(p, 1.0), text=f"{name}{' ✓' if p >= MASTERY else ''}: {p:.0%}")

tab1, tab2, tab3 = st.tabs(["Why this question?", "Belief over time", "How it works"])
with tab1:
    if S.q:
        st.write(f"Weakest skill: **{SKILLS[S.q['skill']]}**. The difficulty with the highest expected utility is chosen.")
        st.bar_chart(pd.DataFrame({"Expected utility": S.q["eu"]}, index=DIFFS))
    else:
        st.write("No more questions needed.")
    if S.log:
        st.dataframe(pd.DataFrame(S.log), hide_index=True, use_container_width=True)
with tab2:
    st.line_chart(pd.DataFrame(S.hist, columns=SKILLS))
with tab3:
    st.markdown("""
**HMM (Bayesian Knowledge Tracing).** Hidden state per skill: *Known* or *Not known*.
After each answer, Bayes' rule updates the belief:

- Correct: `P(L) = P(L)(1-slip) / [P(L)(1-slip) + (1-P(L))·guess]`
- Wrong: `P(L) = P(L)·slip / [P(L)·slip + (1-P(L))(1-guess)]`
- Then add the chance of learning: `P(L) = P(L) + (1-P(L))·0.15`

**Decision network.** Pick the weakest skill, then the difficulty with the highest
`EU(d) = P(L)·U(known,d) + (1-P(L))·U(not known,d)`.

Utilities (Easy / Medium / Hard): not known = 6 / 3 / -3, known = 1 / 5 / 9. Mastery = 95%.
""")
