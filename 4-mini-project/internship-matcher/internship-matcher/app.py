"""Internship Opportunity Matcher - Streamlit UI (AI-47)."""
import os
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import matcher as m

load_dotenv()

SAMPLE_CSV = Path(__file__).parent / "data" / "internships.csv"
EXAMPLE_TEXT = ("I know Python, SQL and Excel. I'm interested in data analysis. "
                "I'd like to work in Chennai, hybrid or remote.")

st.set_page_config(page_title="Internship Opportunity Matcher", page_icon="🎯", layout="wide")


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def today_ist() -> date:
    """Streamlit Cloud runs in UTC, so pin 'today' to Indian time."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def get_secret(name: str, default: str | None = None) -> str | None:
    try:
        val = st.secrets[name]          # Streamlit Cloud / .streamlit/secrets.toml
    except Exception:
        val = None
    return val or os.getenv(name) or default  # .env fallback


def make_chat(api_key: str):
    """Return chat(system, user, json_mode) bound to the Groq API."""
    import groq

    client = groq.Groq(api_key=api_key)
    model = get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")

    def chat(system: str, user: str, json_mode: bool = False) -> str:
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2 if json_mode else 0.4,
            max_tokens=1500,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except groq.AuthenticationError:
            raise m.LLMCallError("The Groq API key was rejected. Check GROQ_API_KEY in your secrets.")
        except groq.RateLimitError:
            raise m.LLMCallError("Groq rate limit reached. Please wait a minute and try again.")
        except groq.APIConnectionError:
            raise m.LLMCallError("Could not reach the Groq API. Check your internet connection.")
        except groq.APIStatusError as e:
            raise m.LLMCallError(f"Groq API error ({e.status_code}). The model name may be wrong or retired: {model}.")
        return resp.choices[0].message.content or ""

    return chat


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def countdown_markdown(days: int, label: str) -> str:
    colour = "red" if days <= 3 else "orange" if days <= 7 else "green"
    return f":{colour}[**⏳ {label}**]"


def render_profile(profile: dict, vocab: dict[str, str]):
    with st.expander("What the AI understood about you", expanded=False):
        st.write("**Skills:** " + (", ".join(m.display_skills(profile["skills"], vocab)) or "none found"))
        st.write("**Interests:** " + (", ".join(profile["interests"]) or "none found"))
        st.write("**Preferred cities:** " + (", ".join(profile["preferred_cities"]) or "not stated"))
        st.write("**Preferred mode:** " + (profile["preferred_mode"] or "not stated"))


def render_cards(results: list[dict], vocab: dict[str, str]):
    for i, r in enumerate(results, 1):
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f"### {i}. {r['role']}")
            left.caption(f"{r['company']}  ·  {r['mode']}  ·  {r['city']}  ·  ID {r['internship_id']}")
            right.metric("Match score", f"{r['score']}%")
            st.write(r["reason"])
            stipend = f"₹{r['stipend']:,}/month" if r["stipend"] > 0 else "Unpaid"
            st.markdown(
                f"💰 {stipend}  ·  📅 Deadline {r['deadline']:%d %b %Y}  ·  "
                + countdown_markdown(r["days_left"], r["countdown"])
            )
            st.caption("Required skills: " + ", ".join(m.display_skills(m.split_skills(r["skills_required"]), vocab)))
            if r["matched_skills"]:
                st.caption("✅ You match: " + ", ".join(m.display_skills(r["matched_skills"], vocab)))


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(student_text: str, filtered: pd.DataFrame, vocab: dict[str, str], today: date):
    """Returns a result dict for session_state, or None after showing an error."""
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it to .env (local) or to the app's Secrets (Streamlit Cloud).")
        return None
    chat = make_chat(api_key)
    res = {"today": today, "notes": []}

    # AI step 1: profile
    with st.spinner("Reading your profile..."):
        try:
            profile = m.extract_profile(chat, student_text, vocab)
        except m.InputError as e:
            st.warning(str(e))
            return None
        except m.LLMCallError as e:
            st.error(str(e))
            return None
        except m.LLMOutputError:
            st.error("The AI could not turn your text into a profile. Please rephrase it and try again.")
            return None
    res["profile"] = profile
    if not profile["skills"] and not profile["interests"]:
        st.warning("I couldn't find any skills or interests in your text. Try e.g. 'I know Python and SQL, interested in data analysis'.")
        return None

    # pandas shortlist (no AI)
    candidates = m.shortlist(filtered, profile)
    if candidates.empty:
        st.warning("None of the open internships match your skills or interests. "
                   "Try adding more skills or loosening the mode/city filters.")
        res["results"] = []
        return res

    # AI step 2: ranking, with validation and a pandas fallback
    with st.spinner("Ranking internships..."):
        try:
            ranked, dropped = m.rank_internships(chat, profile, candidates, vocab)
            if dropped:
                res["notes"].append(f"Ignored {len(dropped)} AI suggestion(s) that were not valid, open internships: {', '.join(dropped)}.")
        except m.LLMCallError as e:
            st.error(str(e))
            return None
        except m.LLMOutputError as e:
            ranked = m.fallback_ranking(candidates, vocab)
            res["notes"].append(f"{e} Showing a simple skill-overlap ranking (no AI) instead.")

    results = m.build_results(filtered, ranked, profile, today)
    res["results"] = results
    if not results:
        return res

    # AI step 3: cover note for the top match
    version = get_secret("COVER_NOTE_PROMPT_VERSION", "v1")
    with st.spinner("Drafting your cover note..."):
        try:
            note = m.generate_cover_note(chat, results[0], profile, vocab, version)
            res["note"] = note
            res["note_flags"] = m.unlisted_skills_in_note(note, profile["skills"], vocab)
        except (m.LLMCallError, m.LLMOutputError) as e:
            res["notes"].append(f"The cover note could not be generated: {e}")
    return res


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    today = today_ist()
    st.title("🎯 Internship Opportunity Matcher")
    st.caption(f"Describe yourself in plain English and get ranked internships. Today's date used for deadlines: **{today:%d %b %Y}** (IST).")

    # ---- Sidebar: data ----
    with st.sidebar:
        st.header("1. Data")
        uploaded = st.file_uploader("Upload internships CSV", type=["csv"])
        use_sample = st.checkbox("Use the bundled sample CSV", value=False, disabled=uploaded is not None)

    if uploaded is None and not use_sample:
        st.info("👈 Upload `internships.csv` in the sidebar (or tick the bundled sample) to begin.")
        st.stop()

    try:
        raw = m.read_csv(uploaded if uploaded is not None else SAMPLE_CSV)
        m.validate_dataframe(raw)
    except m.DataError as e:
        st.error(f"❌ {e}")
        st.stop()

    st.subheader("Dataset preview")
    st.dataframe(raw.head(25), width="stretch")
    st.caption(f"{len(raw)} rows loaded.")

    clean, info = m.prepare(raw)
    if info["invalid_deadline"]:
        st.warning(f"{info['invalid_deadline']} row(s) were skipped because their deadline could not be read (use YYYY-MM-DD).")
    if info["duplicate_ids"]:
        st.warning(f"{info['duplicate_ids']} duplicate internship_id row(s) were removed.")

    # ---- Deadline filter FIRST (pandas, before any AI call) ----
    active, n_expired = m.filter_expired(clean, today)
    if active.empty:
        st.error("Every internship in this file has already closed, so there is nothing to recommend.")
        st.stop()

    # ---- Sidebar: filters ----
    with st.sidebar:
        st.header("2. Filters")
        modes = st.multiselect("Work mode", sorted(active["mode"].unique()), default=sorted(active["mode"].unique()))
        cities = st.multiselect("City (leave empty for any)", sorted(active["city"].unique()),
                                help="Remote internships are always included because location doesn't matter for them.")
    filtered = m.apply_filters(active, modes, cities)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows in file", len(clean))
    c2.metric("Expired (removed)", n_expired)
    c3.metric("Open internships", len(active))
    c4.metric("After mode/city filters", len(filtered))
    if filtered.empty:
        st.warning("No open internships match your mode/city filters. Loosen the filters in the sidebar.")
        st.stop()

    vocab = m.skill_vocab(filtered)

    # ---- Student input ----
    st.subheader("Tell us about yourself")
    if "student_text" not in st.session_state:
        st.session_state["student_text"] = ""
    if st.button("Use an example"):
        st.session_state["student_text"] = EXAMPLE_TEXT
    text = st.text_area(
        "Skills, interests and location preferences",
        key="student_text", height=120,
        placeholder="e.g. " + EXAMPLE_TEXT,
    )
    st.caption("Tip: don't enter personal or confidential details. Gender, college and hometown are never used for ranking.")

    if st.button("Find my matches", type="primary"):
        st.session_state.pop("result", None)
        out = run_pipeline(text, filtered, vocab, today)
        if out is not None:
            st.session_state["result"] = out

    # ---- Results ----
    res = st.session_state.get("result")
    if res:
        render_profile(res["profile"], vocab)
        for note in res["notes"]:
            st.warning(note)
        if res.get("results"):
            st.subheader("Your top matches")
            render_cards(res["results"], vocab)
            if res.get("note"):
                top = res["results"][0]
                st.subheader(f"Cover note for your top match: {top['role']} at {top['company']}")
                if res.get("note_flags"):
                    st.warning("This note mentions skill(s) you did not list: "
                               + ", ".join(res["note_flags"]) + ". Remove them before sending.")
                st.code(res["note"], language=None, wrap_lines=True)  # built-in copy button (top-right)
                st.caption("Use the copy icon at the top-right of the box. Edit [Your Name] before sending.")
        else:
            st.warning("No valid open internships to show for this profile.")


main()
