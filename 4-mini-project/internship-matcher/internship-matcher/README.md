# 🎯 Internship Opportunity Matcher (AI-47)

A Streamlit app that turns a student's free-text description into a ranked list of suitable internships, explains each match, and drafts an honest cover note for the top one.

**Live app:** `PASTE_YOUR_STREAMLIT_COMMUNITY_CLOUD_LINK_HERE`

## 1. Problem and dataset source

Students struggle to find internships that fit their skills, location and deadlines. This app takes an internship CSV and a plain-English profile and returns the top 5 matches, each with a match score, a reason and a deadline countdown.

**Dataset:** `data/internships.csv`: 90 rows of **synthetic** data (all companies are fictional) created by `generate_dataset.py`. Columns: `internship_id, company, role, skills_required (;-separated), mode, city, stipend (INR/month), deadline`. It includes 12 expired rows and 2 rows closing today for testing. Deadlines are relative to the generation date, so re-run `python generate_dataset.py` shortly before demoing. No real personal or confidential data is used.

## 2. AI workflow and prompts

```
CSV upload -> validate columns -> parse dates -> DROP EXPIRED (pandas, deadline >= today IST)
          -> mode/city filters (pandas)
          -> [LLM 1] free text -> profile JSON
          -> pandas shortlist (skill overlap, max 15 rows, 5 columns)
          -> [LLM 2] rank top 5 as JSON {internship_id, score, reason}
          -> validate: ids must exist in the filtered dataframe; clamp scores
          -> cards with countdown (computed in Python)
          -> [LLM 3] cover note for #1 -> honesty check (flag unlisted skills)
```

| Prompt file | Purpose |
|-------------|---------|
| `prompts/profile_extraction.txt` | Free text -> `{skills, interests, preferred_cities, preferred_mode}` JSON. Told never to output gender, name, college or hometown. |
| `prompts/ranking.txt` | Rank shortlisted internships; use only given ids; no invented skills. |
| `prompts/cover_note_v1.txt` | Baseline cover-note prompt. |
| `prompts/cover_note_v2.txt` | The ONE prompt change (stricter honesty rules). Switch with `COVER_NOTE_PROMPT_VERSION`. |

**Division of labour:** pandas does all filtering, counting, overlap and date maths. The LLM only extracts, ranks and writes. The whole CSV is never sent: only shortlisted rows and the columns a prompt needs.

## 3. Model used

`llama-3.3-70b-versatile` through the Groq API (default; override with `GROQ_MODEL`). Groq retires models from time to time, so confirm it is still listed at console.groq.com/docs/models and update this line if you change it.

## 4. Test results

See [`test-log.md`](test-log.md).

- **Automated (16 tests, `pytest -v`): 16 / 16 pass**: deadline filtering, deadline-today, invalid/invented IDs, invalid JSON, empty/wrong CSV, no-skill-match, sensitive fields.
- **Live Groq tests (L01-L14):** `RESULT: fill in X / 14 passed after running them`.

## 5. Improvement and re-test

One prompt change: `cover_note_v1` -> `cover_note_v2` (explicit `MATCHED_SKILLS` list, no skills outside it, no invented experience). Re-tested on 5 profiles; results and an honest conclusion are in `test-log.md` Part C. `RESULT: fill in after you run it`.

## 6. Responsible AI checks

- **Expired internships never shown:** filtered in pandas before the AI step; the AI's ids are re-checked against the filtered dataframe; a final date guard runs when building cards.
- **Valid ids only:** any `internship_id` not in the filtered data is discarded and reported.
- **Honest cover notes:** the prompt lists the only skills the student has; code then scans the note and warns if it names a dataset skill the student did not list.
- **No bias inputs:** gender, college, name and hometown are never extracted, stored or sent to the ranker (enforced by profile whitelist validation, test T12).
- **No fabricated numbers:** counts, scores' basis (skill overlap), stipends, deadlines and countdowns come from pandas/the CSV.
- **No secrets in code:** key read from `st.secrets` or `.env`.
- **Graceful failure:** API errors, empty results and bad JSON show clear messages; unusable ranking falls back to a plain skill-overlap ranking.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # then put your GROQ_API_KEY in .env
python generate_dataset.py                              # refresh deadlines
pytest -v                                               # offline tests
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (make sure `.env` is NOT committed; it is in `.gitignore`).
2. share.streamlit.io -> **New app** -> pick the repo, branch, main file `app.py`.
3. **Advanced settings -> Secrets**, paste: `GROQ_API_KEY = "gsk_..."`
4. Deploy, tick "Use the bundled sample CSV", and run an example end to end.
5. Paste the live URL at the top of this README.

## Repo layout

```
app.py                 Streamlit UI
matcher.py             pandas + validation + LLM orchestration (testable, no Streamlit)
generate_dataset.py    builds data/internships.csv
data/internships.csv   90-row synthetic sample
prompts/               all prompts
tests/test_logic.py    offline tests
test-log.md            pass/fail log, improvement and re-test
requirements.txt  .env.example  .gitignore
```
