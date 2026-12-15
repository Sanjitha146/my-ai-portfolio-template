"""Offline tests (no network, no API key). Run:  pytest -v
Test IDs match test-log.md."""
import io
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

import matcher as m

TODAY = date(2026, 12, 15)
SAMPLE = Path(__file__).parent.parent / "data" / "internships.csv"


def make_df(rows):
    cols = m.REQUIRED_COLUMNS
    return pd.DataFrame(rows, columns=cols)


def row(i, skills="Python;SQL", deadline=TODAY + timedelta(days=10), mode="Onsite", city="Chennai", role="Data Analyst Intern"):
    return [i, "Acme", role, skills, mode, city, 10000, deadline.isoformat()]


def fake_chat(*replies):
    """Returns a chat() that yields the given replies in order and records prompts."""
    calls = []
    it = iter(replies)

    def chat(system, user, json_mode=False):
        calls.append((system, user))
        return next(it)
    chat.calls = calls
    return chat


# T01 - sample dataset meets the assignment spec
def test_t01_sample_csv_valid():
    df = m.read_csv(SAMPLE)
    m.validate_dataframe(df)
    assert len(df) >= 80
    assert df["internship_id"].is_unique


# T02 - empty file -> clear error
def test_t02_empty_file():
    with pytest.raises(m.DataError, match="empty"):
        m.read_csv(io.StringIO(""))
    with pytest.raises(m.DataError, match="no data rows"):
        m.validate_dataframe(pd.DataFrame(columns=m.REQUIRED_COLUMNS))


# T03 - wrong columns -> clear error naming the missing ones
def test_t03_wrong_columns():
    df = m.read_csv(io.StringIO("name,age\nA,20\n"))
    with pytest.raises(m.DataError, match="Missing required column"):
        m.validate_dataframe(df)


# T04 - expired internships are removed; deadline TODAY is kept
def test_t04_expired_removed_today_kept():
    df = make_df([
        row("A", deadline=TODAY - timedelta(days=1)),
        row("B", deadline=TODAY),
        row("C", deadline=TODAY + timedelta(days=1)),
    ])
    clean, _ = m.prepare(df)
    active, n_expired = m.filter_expired(clean, TODAY)
    assert set(active["internship_id"]) == {"B", "C"}
    assert n_expired == 1


# T05 - unreadable deadlines are dropped (cannot prove they are open)
def test_t05_bad_deadline_dropped():
    df = make_df([row("A"), row("B")])
    df.loc[1, "deadline"] = "not a date"
    clean, info = m.prepare(df)
    assert list(clean["internship_id"]) == ["A"]
    assert info["invalid_deadline"] == 1


# T06 - mode and city filters (remote ignores city)
def test_t06_filters():
    df, _ = m.prepare(make_df([
        row("A", mode="Onsite", city="Chennai"),
        row("B", mode="Onsite", city="Pune"),
        row("C", mode="Remote", city="Pune"),
        row("D", mode="Hybrid", city="Chennai"),
    ]))
    assert set(m.apply_filters(df, ["Onsite"], ["Chennai"])["internship_id"]) == {"A"}
    assert set(m.apply_filters(df, [], ["Chennai"])["internship_id"]) == {"A", "C", "D"}
    assert set(m.apply_filters(df, ["Remote", "Hybrid"], [])["internship_id"]) == {"C", "D"}


# T07 - profile with NO matching skills -> empty shortlist (app shows a clear message)
def test_t07_no_matching_skills():
    df, _ = m.prepare(m.read_csv(SAMPLE))
    active, _ = m.filter_expired(df, TODAY)
    profile = m.validate_profile({"skills": ["pottery", "painting"], "interests": ["ceramics"],
                                  "preferred_cities": [], "preferred_mode": None})
    assert m.shortlist(active, profile).empty


# T08 - invalid / non-JSON AI output is handled
def test_t08_invalid_json():
    df, _ = m.prepare(make_df([row("A")]))
    vocab = m.skill_vocab(df)
    with pytest.raises(m.LLMOutputError):
        m.extract_profile(fake_chat("sorry, I can't do that"), "I know Python", vocab)
    with pytest.raises(m.LLMOutputError):
        m.extract_json("")
    # fenced JSON still parses
    assert m.extract_json('```json\n{"a": 1}\n```') == {"a": 1}


# T09 - invented internship_id from the AI is discarded
def test_t09_invented_id_discarded():
    df, _ = m.prepare(make_df([row("A"), row("B")]))
    reply = json.dumps({"rankings": [
        {"internship_id": "FAKE-999", "score": 99, "reason": "x"},
        {"internship_id": "A", "score": 80, "reason": "good"},
    ]})
    ranked, dropped = m.validate_ranking(json.loads(reply), df)
    assert [r["internship_id"] for r in ranked] == ["A"]
    assert dropped == ["FAKE-999"]
    with pytest.raises(m.LLMOutputError):
        m.validate_ranking({"rankings": [{"internship_id": "FAKE", "score": 1, "reason": "x"}]}, df)


# T10 - an EXPIRED id returned by the AI can never be shown (end to end)
def test_t10_expired_id_never_shown():
    df, _ = m.prepare(make_df([
        row("OLD", deadline=TODAY - timedelta(days=1)),
        row("NEW"),
    ]))
    active, _ = m.filter_expired(df, TODAY)
    vocab = m.skill_vocab(df)
    profile = m.validate_profile({"skills": ["python"], "interests": []})
    cands = m.shortlist(active, profile)
    reply = json.dumps({"rankings": [
        {"internship_id": "OLD", "score": 100, "reason": "perfect"},
        {"internship_id": "NEW", "score": 70, "reason": "ok"},
    ]})
    ranked, dropped = m.rank_internships(fake_chat(reply), profile, cands, vocab)
    results = m.build_results(active, ranked, profile, TODAY)
    assert [r["internship_id"] for r in results] == ["NEW"]
    assert "OLD" in dropped
    # even if someone bypassed validation, build_results guards on date
    forced = m.build_results(df, [{"internship_id": "OLD", "score": 100, "reason": "x"}], profile, TODAY)
    assert forced == []


# T11 - internship closing TODAY is shown, with a "Closes today" countdown
def test_t11_deadline_today_shown():
    df, _ = m.prepare(make_df([row("T", deadline=TODAY)]))
    active, _ = m.filter_expired(df, TODAY)
    profile = m.validate_profile({"skills": ["python"], "interests": []})
    ranked = [{"internship_id": "T", "score": 90, "reason": "r"}]
    results = m.build_results(active, ranked, profile, TODAY)
    assert len(results) == 1
    assert results[0]["countdown"] == "Closes today" and results[0]["days_left"] == 0


# T12 - gender / college / name never reach the ranking prompt
def test_t12_sensitive_fields_not_used():
    df, _ = m.prepare(make_df([row("A")]))
    vocab = m.skill_vocab(df)
    profile_reply = json.dumps({"skills": ["Python"], "interests": ["data"], "gender": "female",
                                "college": "IIT Madras", "name": "Asha", "hometown": "Madurai"})
    chat = fake_chat(profile_reply,
                     json.dumps({"rankings": [{"internship_id": "A", "score": 80, "reason": "ok"}]}))
    profile = m.extract_profile(chat, "I'm a woman from IIT Madras, I know Python", vocab)
    assert set(profile) == {"skills", "interests", "preferred_cities", "preferred_mode"}
    cands = m.shortlist(df, profile)
    m.rank_internships(chat, profile, cands, vocab)
    ranking_user_prompt = chat.calls[1][1].lower()
    for word in ["female", "iit", "asha", "madurai"]:
        assert word not in ranking_user_prompt


# T13 - only shortlisted rows / needed columns are sent to the LLM
def test_t13_prompt_is_minimal():
    rows = [row(f"X{i}", skills="Java;Selenium") for i in range(40)] + [row("P", skills="Python")]
    df, _ = m.prepare(make_df(rows))
    vocab = m.skill_vocab(df)
    profile = m.validate_profile({"skills": ["python"], "interests": []})
    cands = m.shortlist(df, profile)
    chat = fake_chat(json.dumps({"rankings": [{"internship_id": "P", "score": 90, "reason": "r"}]}))
    m.rank_internships(chat, profile, cands, vocab)
    sent = chat.calls[0][1]
    assert "X1" not in sent                      # non-matching rows not sent
    assert "stipend" not in sent and "deadline" not in sent and "Acme" not in sent


# T14 - cover-note honesty check flags skills the student did not list
def test_t14_cover_note_flags_unlisted_skills():
    df, _ = m.prepare(make_df([row("A", skills="Python;SQL;Tableau")]))
    vocab = m.skill_vocab(df)
    note = "I am skilled in Python and Tableau and keen to join."
    assert m.unlisted_skills_in_note(note, ["python"], vocab) == ["Tableau"]
    assert m.unlisted_skills_in_note("I use Python and SQL.", ["python", "sql"], vocab) == []


# T15 - alias normalisation lets "ML"/"JS" match dataset names
def test_t15_aliases():
    assert m.validate_profile({"skills": ["ML", "JS", "Power BI"]})["skills"] == ["machine learning", "javascript", "power bi"]


# T16 - the shipped sample CSV contains the edge-case rows
def test_t16_sample_has_edge_rows():
    df, _ = m.prepare(m.read_csv(SAMPLE))
    ref = pd.Timestamp(2026, 12, 15)
    assert (df["deadline"] == ref).any(), "needs a deadline-today row (regenerate CSV if date changed)"
    assert (df["deadline"] < ref).any(), "needs expired rows"
