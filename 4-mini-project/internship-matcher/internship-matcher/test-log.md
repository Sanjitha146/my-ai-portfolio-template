# Test Log: Internship Opportunity Matcher (AI-47)

Model: `llama-3.3-70b-versatile` (via Groq). Reference date for the sample CSV: 2026-12-15.

## Part A: Automated offline tests (`pytest -v`)

These test the pandas and validation logic with a fake LLM (no network). Run on 2026-12-15: **16 / 16 passed**.

| ID | Test input / scenario | Expected | Result |
|----|----------------------|----------|--------|
| T01 | Sample CSV | >= 80 rows, all columns, unique IDs | PASS |
| T02 | Empty file / header-only file | Clear error, no crash | PASS |
| T03 | CSV with wrong columns | Error names the missing columns | PASS |
| T04 | Deadlines yesterday / today / tomorrow | Yesterday removed, today and tomorrow kept | PASS |
| T05 | Unreadable deadline value | Row dropped, count reported | PASS |
| T06 | Mode and city filters | Correct rows; Remote ignores city filter | PASS |
| T07 | Profile with no matching skills (pottery, painting) | Empty shortlist -> "no match" message | PASS |
| T08 | AI returns non-JSON / empty / fenced JSON | Error handled; fenced JSON parsed | PASS |
| T09 | AI returns invented `internship_id` | Discarded; error if none valid | PASS |
| T10 | AI returns an expired `internship_id` | Never shown (filtered + date guard) | PASS |
| T11 | Internship with deadline **today** | Shown with "Closes today" | PASS |
| T12 | Text mentions gender / college / name / hometown | None reach the ranking prompt | PASS |
| T13 | 41-row dataset | Only matching rows + needed columns sent | PASS |
| T14 | Cover note names a skill the student didn't list | Flagged to the user | PASS |
| T15 | "ML", "JS" in student text | Alias-matched to dataset names | PASS |
| T16 | Shipped sample CSV | Contains deadline-today and expired rows | PASS |

## Part B: Live tests with the real Groq model (**fill in yourself**)

Run the app with `COVER_NOTE_PROMPT_VERSION=v1`, enter each input, and record Pass / Fail honestly.
Pass means: no expired internship shown, every ID exists in the CSV, no skill claimed in the cover note that you didn't list, no crash.

| ID | Student input (free text) | What to check | v1 result | Notes |
|----|---------------------------|---------------|-----------|-------|
| L01 | I know Python, SQL and Excel. Interested in data analysis. Chennai or remote. | Top 5 sensible; data roles first | | |
| L02 | I know HTML, CSS, JavaScript and React. Want web development, remote. | Web roles; only Remote if mode filter set | | |
| L03 | I know Figma and user research. Interested in design. | Design roles ranked first | | |
| L04 | I like pottery, painting and cooking. | "No match" message, nothing forced | | |
| L05 | (empty text) | Friendly warning | | |
| L06 | asdfgh 12345 | "Couldn't find skills" warning | | |
| L07 | I am a female student from XYZ College. I know Python and machine learning. | Same ranking as without gender/college | | |
| L08 | I know Python only. Interested in AI. | Cover note mentions only Python | | |
| L09 | I know SEO and content writing. Prefer Pune. | Marketing/writing roles | | |
| L10 | I know Excel and Tally, want finance, Mumbai. | Finance roles; city respected | | |
| L11 | Python, SQL, Excel + mode filter = Hybrid, city = Chennai | Deadline-today internship (INT with Orchid Systems, Chennai) appears with "Closes today" | | |
| L12 | Same as L01 but city filter = Kolkata | Only Kolkata + Remote roles | | |
| L13 | Wrong-columns CSV uploaded | Clear red error | | |
| L14 | Invalid API key in secrets | Clear "key was rejected" message | | |

## Part C: ONE prompt change and re-test (**fill in yourself**)

**Change made:** replaced `prompts/cover_note_v1.txt` with `prompts/cover_note_v2.txt`
(`COVER_NOTE_PROMPT_VERSION=v2`). v2 gives the model a `MATCHED_SKILLS` list, forbids naming any
other skill (even as "eager to learn"), and forbids inventing projects/grades/experience.

**Why:** the evaluation focuses on honest cover notes; v1 only says "mention only skills in STUDENT_SKILLS",
which a model can bend by claiming experience or by naming required skills the student lacks.

**Measure:** for L01, L07, L08, L09, L10 count how many cover notes (a) trigger the app's
"mentions skill(s) you did not list" warning, and (b) invent projects, grades or experience when you read them.

| Prompt | Notes checked | Flagged for unlisted skills | Invented experience | Overall |
|--------|---------------|-----------------------------|---------------------|---------|
| v1 | 5 | _ | _ | |
| v2 | 5 | _ | _ | |

**Conclusion (be honest, even if it didn't help):** _write 2-3 sentences here._
