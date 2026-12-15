"""Generate the synthetic data/internships.csv (90 rows, all companies fictional).

Deadlines are relative to the generation date, so re-run this shortly before
you demo or submit:   python generate_dataset.py
Optional:             python generate_dataset.py --today 2026-12-15
"""
import argparse
import random
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

ROLE_SKILLS = {
    "Data Analyst Intern": ["Python", "SQL", "Excel", "Power BI", "Tableau", "Statistics", "Pandas"],
    "Machine Learning Intern": ["Python", "Machine Learning", "Scikit-learn", "Pandas", "NumPy", "Statistics", "TensorFlow"],
    "Generative AI Intern": ["Python", "Prompt Engineering", "LangChain", "LLMs", "Streamlit", "REST APIs"],
    "Data Engineering Intern": ["Python", "SQL", "PostgreSQL", "ETL", "Airflow", "Docker", "Git"],
    "Business Analyst Intern": ["Excel", "SQL", "Power BI", "Statistics", "Communication", "Presentation"],
    "Web Development Intern": ["HTML", "CSS", "JavaScript", "React", "Node.js", "Git"],
    "Backend Developer Intern": ["Python", "Django", "Flask", "SQL", "REST APIs", "Git", "PostgreSQL"],
    "Mobile App Development Intern": ["Flutter", "Dart", "Kotlin", "Firebase", "Git"],
    "UI/UX Design Intern": ["Figma", "User Research", "Prototyping", "Adobe XD", "Communication"],
    "Digital Marketing Intern": ["SEO", "Content Writing", "Google Analytics", "Social Media", "Canva"],
    "Content Writing Intern": ["Content Writing", "SEO", "Social Media", "Research", "Canva"],
    "Cloud & DevOps Intern": ["AWS", "Docker", "Linux", "Git", "CI/CD", "Kubernetes"],
    "Cybersecurity Intern": ["Networking", "Linux", "Python", "Security Basics", "Wireshark"],
    "Embedded Systems Intern": ["Embedded C", "Microcontrollers", "Arduino", "IoT", "C++"],
    "Finance Analyst Intern": ["Excel", "Financial Modeling", "Accounting", "Tally", "Statistics"],
    "HR & Recruitment Intern": ["Communication", "Recruitment", "Excel", "Presentation", "Research"],
    "Software Testing Intern": ["Selenium", "Manual Testing", "Java", "SQL", "Test Cases", "Git"],
}
COMPANIES = [
    "Nimbus Analytics", "BlueOrbit Labs", "Kaveri Tech", "Pixelforge Studio", "Lumen Data Works",
    "GreenLeaf Retail", "Orchid Systems", "Zenith Cloudworks", "Marina Finserv", "Quanta Mobility",
    "Banyan Software", "Aster Health Tech", "Coral Creative", "Vertex Robotics", "Saffron Foods Digital",
    "Helio Security", "Tamarind Learning", "Northwind Logistics", "Indigo Insights", "Peak Hire Partners",
    "Monsoon Media", "Cedar Capital", "Ripple Commerce", "Atlas Embedded", "Neem Naturals Online",
    "Orbit QA Services", "Silverline Networks", "Jasmine Apps", "Delta Brainworks", "Lotus Ledger",
]
CITIES = ["Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Pune", "Delhi", "Coimbatore", "Kochi", "Ahmedabad", "Kolkata"]
STIPENDS = [0, 5000, 8000, 10000, 12000, 15000, 20000, 25000, 30000]


def main(today: date, seed: int = 47) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    # Two fixed rows for the edge-case tests: a perfect-fit internship that closes TODAY
    # (must show) and an identical one that closed YESTERDAY (must never show).
    rows.append(("Orchid Systems", "Data Analyst Intern", "Python;SQL;Excel;Power BI", "Hybrid", "Chennai", 15000, today))
    rows.append(("Nimbus Analytics", "Data Analyst Intern", "Python;SQL;Excel", "Hybrid", "Chennai", 18000, today - timedelta(days=1)))

    n_random = 88
    for i in range(n_random):
        role, pool = rng.choice(list(ROLE_SKILLS.items()))
        skills = rng.sample(pool, k=min(len(pool), rng.randint(3, 5)))
        mode = rng.choices(["Onsite", "Hybrid", "Remote"], weights=[40, 30, 30])[0]
        if i < 11:
            deadline = today - timedelta(days=rng.randint(1, 30))   # expired
        elif i == 11:
            deadline = today                                        # closes today
        else:
            deadline = today + timedelta(days=rng.randint(2, 90))   # open
        rows.append((rng.choice(COMPANIES), role, ";".join(skills), mode, rng.choice(CITIES), rng.choice(STIPENDS), deadline))

    rng.shuffle(rows)
    df = pd.DataFrame(rows, columns=["company", "role", "skills_required", "mode", "city", "stipend", "deadline"])
    df.insert(0, "internship_id", [f"INT-{i:03d}" for i in range(1, len(df) + 1)])
    df["deadline"] = pd.to_datetime(df["deadline"]).dt.strftime("%Y-%m-%d")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--today", help="YYYY-MM-DD (default: today in IST)")
    a = p.parse_args()
    t = date.fromisoformat(a.today) if a.today else datetime.now(ZoneInfo("Asia/Kolkata")).date()
    out = main(t)
    out.to_csv("data/internships.csv", index=False)
    print(f"Wrote data/internships.csv with {len(out)} rows (reference date {t})")
