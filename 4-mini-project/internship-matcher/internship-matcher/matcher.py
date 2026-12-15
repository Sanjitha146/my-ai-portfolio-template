"""Core logic for the Internship Opportunity Matcher.

No Streamlit imports here, so everything can be unit-tested offline.

Design rules (from the assignment):
  * Deadline filtering, counts and filters are done in pandas, BEFORE any AI step.
  * The LLM only ever sees the shortlisted rows and the columns a prompt needs.
  * Every internship_id the LLM returns is checked against the already-filtered
    dataframe, so an invented or expired id can never reach the UI.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

REQUIRED_COLUMNS = [
    "internship_id", "company", "role", "skills_required",
    "mode", "city", "stipend", "deadline",
]
VALID_MODES = ["Remote", "Onsite", "Hybrid"]
PROMPT_DIR = Path(__file__).parent / "prompts"
USER_SPLIT = "---USER---"
MAX_CANDIDATES = 15   # rows sent to the ranking prompt
TOP_K = 5
MAX_PROFILE_CHARS = 2000

# Simple aliases so "ML" or "JS" in the student's text still matches the dataset.
ALIASES = {
    "js": "javascript", "ml": "machine learning", "py": "python", "powerbi": "power bi",
    "power-bi": "power bi", "sklearn": "scikit-learn", "reactjs": "react", "react.js": "react",
    "node": "node.js", "nodejs": "node.js", "ms excel": "excel", "microsoft excel": "excel",
    "postgres": "postgresql", "llm": "llms", "rest api": "rest apis", "restful apis": "rest apis",
    "ui design": "figma", "c plus plus": "c++", "cpp": "c++",
}
STOPWORDS = {"and", "the", "for", "with", "intern", "internship", "internships", "interested",
             "field", "work", "role", "roles", "want", "like", "in", "of", "a"}

# An LLM function: chat(system, user, json_mode=False) -> str
ChatFn = Callable[..., str]


class DataError(ValueError):
    """The uploaded CSV is empty, unreadable or has the wrong columns."""


class InputError(ValueError):
    """The student's text is empty or unusable."""


class LLMOutputError(ValueError):
    """The model answered, but not in a form we can safely use."""


class LLMCallError(RuntimeError):
    """The API call itself failed (key, network, rate limit...)."""


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def load_prompt(filename: str) -> tuple[str, str]:
    """Return (system, user) from a prompt file split by the ---USER--- line."""
    text = (PROMPT_DIR / filename).read_text(encoding="utf-8")
    system, _, user = text.partition(USER_SPLIT)
    return system.strip(), user.strip()


def fill(template: str, **values: str) -> str:
    for key, val in values.items():
        template = template.replace(f"<<{key}>>", str(val))
    return template


# --------------------------------------------------------------------------- #
# CSV handling
# --------------------------------------------------------------------------- #
def read_csv(source) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)  # Streamlit reruns re-read the same upload object
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty. Please upload a CSV that has a header row and data.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise DataError("This file could not be read as a CSV. Please upload a valid .csv file.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    if df is None or len(df) == 0:
        raise DataError("The file has no data rows. Please upload a CSV with internships.")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            "Wrong file format. Missing required column(s): " + ", ".join(missing)
            + ". Expected: " + ", ".join(REQUIRED_COLUMNS) + "."
        )


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean types. Rows whose deadline cannot be parsed are dropped, because we
    cannot prove they are not expired."""
    d = df[REQUIRED_COLUMNS].copy()
    for col in ["internship_id", "company", "role", "skills_required", "mode", "city"]:
        d[col] = d[col].fillna("").astype(str).str.strip()
    d["mode"] = d["mode"].str.title()
    d["stipend"] = pd.to_numeric(d["stipend"], errors="coerce").fillna(0).astype(int)
    d["deadline"] = pd.to_datetime(d["deadline"], errors="coerce", format="mixed").dt.normalize()

    info = {"invalid_deadline": int(d["deadline"].isna().sum())}
    d = d.dropna(subset=["deadline"])
    d = d[d["internship_id"] != ""]
    info["duplicate_ids"] = int(d.duplicated("internship_id").sum())
    d = d.drop_duplicates("internship_id").reset_index(drop=True)
    return d, info


def filter_expired(df: pd.DataFrame, today: date) -> tuple[pd.DataFrame, int]:
    """Keep deadline >= today (a deadline of today is still open)."""
    active = df[df["deadline"] >= pd.Timestamp(today)].copy()
    return active.reset_index(drop=True), len(df) - len(active)


def apply_filters(df: pd.DataFrame, modes: list[str], cities: list[str]) -> pd.DataFrame:
    """Mode filter, then city filter. Remote roles ignore the city filter because
    where the student lives does not matter for a remote internship."""
    out = df
    if modes:
        out = out[out["mode"].isin(modes)]
    if cities:
        out = out[(out["mode"] == "Remote") | (out["city"].isin(cities))]
    return out.copy().reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Skills
# --------------------------------------------------------------------------- #
def norm_skill(s: str) -> str:
    s = s.strip().lower()
    return ALIASES.get(s, s)


def split_skills(cell: str) -> list[str]:
    return [norm_skill(x) for x in str(cell).split(";") if x.strip()]


def skill_vocab(df: pd.DataFrame) -> dict[str, str]:
    """normalised skill -> display spelling, built from the dataset with pandas."""
    vocab: dict[str, str] = {}
    for cell in df["skills_required"]:
        for raw in str(cell).split(";"):
            if raw.strip():
                vocab.setdefault(norm_skill(raw), raw.strip())
    return vocab


def display_skills(skills: list[str], vocab: dict[str, str]) -> list[str]:
    return [vocab.get(s, s) for s in skills]


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def extract_json(text: str):
    """Parse JSON even if the model wrapped it in ``` fences or added chatter."""
    if not isinstance(text, str) or not text.strip():
        raise LLMOutputError("The AI returned an empty response.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise LLMOutputError("The AI response was not valid JSON.")


def _clean_list(value, normalise: bool = False) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            t = norm_skill(item) if normalise else item.strip().lower()
            if t not in out:
                out.append(t)
    return out


def validate_profile(obj) -> dict:
    """Keep ONLY the four allowed keys. Anything else the model adds (gender,
    college, name...) is dropped here and never reaches ranking."""
    if not isinstance(obj, dict):
        raise LLMOutputError("The profile was not a JSON object.")
    mode = obj.get("preferred_mode")
    mode = mode.strip().title() if isinstance(mode, str) else None
    return {
        "skills": _clean_list(obj.get("skills"), normalise=True),
        "interests": _clean_list(obj.get("interests")),
        "preferred_cities": [c.title() for c in _clean_list(obj.get("preferred_cities"))],
        "preferred_mode": mode if mode in VALID_MODES else None,
    }


# --------------------------------------------------------------------------- #
# AI step 1: profile extraction
# --------------------------------------------------------------------------- #
def extract_profile(chat: ChatFn, student_text: str, vocab: dict[str, str]) -> dict:
    if not student_text or not student_text.strip():
        raise InputError("Please describe your skills, interests and location preferences first.")
    system, user = load_prompt("profile_extraction.txt")
    user = fill(
        user,
        KNOWN_SKILLS=", ".join(sorted(vocab.values(), key=str.lower)),
        STUDENT_TEXT=student_text.strip()[:MAX_PROFILE_CHARS],
    )
    return validate_profile(extract_json(chat(system, user, json_mode=True)))


# --------------------------------------------------------------------------- #
# pandas shortlist (so we never send the whole CSV to the model)
# --------------------------------------------------------------------------- #
def _interest_tokens(interests: list[str]) -> list[str]:
    tokens = []
    for phrase in interests:
        for w in re.findall(r"[a-z0-9+#.]+", phrase.lower()):
            if len(w) >= 3 and w not in STOPWORDS:
                tokens.append(w[:5])  # crude stem: analysis/analyst -> "analy"
    return list(dict.fromkeys(tokens))


def shortlist(df: pd.DataFrame, profile: dict, n: int = MAX_CANDIDATES) -> pd.DataFrame:
    """Rows sharing at least one skill with the student, or whose role fits a stated
    interest. Overlap is computed here in pandas, not by the LLM."""
    if df.empty:
        return df.copy()
    student = set(profile["skills"])
    tokens = _interest_tokens(profile["interests"])
    d = df.copy()
    d["matched_skills"] = d["skills_required"].apply(lambda c: sorted(set(split_skills(c)) & student))
    d["n_required"] = d["skills_required"].apply(lambda c: max(len(split_skills(c)), 1))
    d["skill_matches"] = d["matched_skills"].str.len()
    d["skill_coverage"] = d["skill_matches"] / d["n_required"]
    hay = (d["role"] + " " + d["skills_required"]).str.lower()
    d["interest_hit"] = hay.apply(lambda t: any(tok in t for tok in tokens)) if tokens else False
    d = d[(d["skill_matches"] > 0) | (d["interest_hit"])]
    d = d.sort_values(
        ["skill_matches", "interest_hit", "deadline", "internship_id"],
        ascending=[False, False, True, True],
    )
    return d.head(n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# AI step 2: ranking + validation
# --------------------------------------------------------------------------- #
def validate_ranking(obj, allowed: pd.DataFrame, k: int = TOP_K) -> tuple[list[dict], list[str]]:
    """Keep only ids that exist in `allowed` (the filtered, non-expired shortlist)."""
    items = obj.get("rankings") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise LLMOutputError("The ranking response had no list of rankings.")
    allowed_ids = set(allowed["internship_id"].astype(str))
    seen: set[str] = set()
    ranked: list[dict] = []
    dropped: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        iid = str(it.get("internship_id", "")).strip()
        if iid not in allowed_ids:
            dropped.append(iid or "(blank)")
            continue
        if iid in seen:
            continue
        try:
            score = int(round(float(it.get("score"))))
        except (TypeError, ValueError):
            continue
        reason = str(it.get("reason", "")).strip()[:400] or "No reason was provided by the model."
        seen.add(iid)
        ranked.append({"internship_id": iid, "score": max(0, min(100, score)), "reason": reason})
    ranked.sort(key=lambda r: -r["score"])
    if not ranked:
        raise LLMOutputError("None of the AI's recommendations were valid internships.")
    return ranked[:k], dropped


def rank_internships(chat: ChatFn, profile: dict, candidates: pd.DataFrame,
                     vocab: dict[str, str]) -> tuple[list[dict], list[str]]:
    system, user = load_prompt("ranking.txt")
    cand = candidates[["internship_id", "role", "skills_required", "mode", "city"]].copy()
    cand["matched_skills"] = candidates["matched_skills"].apply(lambda s: "; ".join(display_skills(s, vocab)))
    user = fill(
        user,
        PROFILE_JSON=json.dumps(profile, ensure_ascii=False),
        CANDIDATES_JSON=json.dumps(cand.to_dict(orient="records"), ensure_ascii=False),
    )
    obj = extract_json(chat(system, user, json_mode=True))
    return validate_ranking(obj, candidates)


def fallback_ranking(candidates: pd.DataFrame, vocab: dict[str, str], k: int = TOP_K) -> list[dict]:
    """Pure-pandas ranking used when the AI output is unusable."""
    out = []
    for _, r in candidates.head(k).iterrows():
        if r["skill_matches"] > 0:
            score = int(round(100 * r["skill_coverage"]))
            reason = "Matches your skills: " + ", ".join(display_skills(r["matched_skills"], vocab)) + "."
        else:
            score = 30
            reason = "The role title fits your stated interests (no listed skill overlap)."
        out.append({"internship_id": r["internship_id"], "score": score, "reason": reason})
    return sorted(out, key=lambda x: -x["score"])


def countdown_label(deadline: pd.Timestamp, today: date) -> tuple[int, str]:
    days = (deadline.date() - today).days
    if days <= 0:
        return 0, "Closes today"
    return days, "1 day left" if days == 1 else f"{days} days left"


def build_results(active: pd.DataFrame, ranked: list[dict], profile: dict, today: date) -> list[dict]:
    """Join ranked ids back to the CSV rows. All displayed facts come from the CSV,
    never from the LLM. Final guard: expired rows are dropped even here."""
    by_id = active.set_index("internship_id")
    results = []
    for r in ranked:
        if r["internship_id"] not in by_id.index:
            continue
        row = by_id.loc[r["internship_id"]]
        if row["deadline"] < pd.Timestamp(today):
            continue
        days, label = countdown_label(row["deadline"], today)
        results.append({
            **row.to_dict(), **r,
            "internship_id": r["internship_id"],
            "matched_skills": sorted(set(split_skills(row["skills_required"])) & set(profile["skills"])),
            "days_left": days, "countdown": label,
        })
    return results


# --------------------------------------------------------------------------- #
# AI step 3: cover note + honesty check
# --------------------------------------------------------------------------- #
def generate_cover_note(chat: ChatFn, result: dict, profile: dict, vocab: dict[str, str],
                        version: str = "v1") -> str:
    system, user = load_prompt(f"cover_note_{version}.txt")
    user = fill(
        user,
        ROLE=result["role"], COMPANY=result["company"],
        REQUIRED_SKILLS=", ".join(display_skills(split_skills(result["skills_required"]), vocab)),
        MATCHED_SKILLS=", ".join(display_skills(result["matched_skills"], vocab)) or "none",
        STUDENT_SKILLS=", ".join(display_skills(profile["skills"], vocab)) or "none",
        STUDENT_INTERESTS=", ".join(profile["interests"]) or "none",
    )
    note = chat(system, user, json_mode=False).strip()
    if not note:
        raise LLMOutputError("The AI returned an empty cover note.")
    return note


def unlisted_skills_in_note(note: str, student_skills: list[str], vocab: dict[str, str]) -> list[str]:
    """Dataset skills that appear in the note although the student did not list them."""
    flagged = []
    mine = set(student_skills)
    for norm, shown in vocab.items():
        if norm in mine:
            continue
        pattern = r"(?<![\w+#.])" + re.escape(shown) + r"(?![\w+#])"
        if re.search(pattern, note, flags=re.IGNORECASE):
            flagged.append(shown)
    return flagged
