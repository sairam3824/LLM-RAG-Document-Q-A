"""Generate a small seeded knowledge base of plain-text documents.

The corpus is a fictional company handbook ("Northwind Robotics") so the RAG
system has unambiguous ground-truth answers we can evaluate against.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"

ARTICLES = {
    "pto_policy.txt": """Northwind Robotics — Paid Time Off (PTO) Policy

Full-time employees accrue 18 days of paid time off per calendar year.
PTO accrues monthly at 1.5 days per month. Unused PTO of up to 5 days may be
carried over into the next year; anything above 5 days is forfeited on Jan 1.
PTO requests must be submitted at least 7 days in advance through the HR portal.
New hires begin accruing PTO from their first day but cannot take PTO during
the first 90 days of employment.
""",
    "remote_work.txt": """Northwind Robotics — Remote Work Policy

Employees may work remotely up to 3 days per week. Tuesdays and Thursdays are
designated in-office collaboration days for all engineering teams. Fully remote
arrangements require VP approval and are reviewed every 6 months. The company
provides a one-time 500 USD home-office stipend to employees who work remotely
at least 2 days per week.
""",
    "security.txt": """Northwind Robotics — Information Security Policy

All employees must enable two-factor authentication (2FA) on company accounts.
Passwords must be at least 14 characters and rotated every 180 days. Customer
data must never be copied to personal devices. Security incidents must be
reported to security@northwind.example within 1 hour of discovery. Laptops are
encrypted with full-disk encryption by default.
""",
    "expenses.txt": """Northwind Robotics — Expense Reimbursement Policy

Business expenses under 75 USD do not require a receipt. Expenses of 75 USD or
more require an itemized receipt uploaded to the finance portal. Meal expenses
are capped at 60 USD per day while travelling. Reimbursements are processed on
the 15th and last day of each month. Personal entertainment is not reimbursable.
""",
    "onboarding.txt": """Northwind Robotics — Engineering Onboarding

New engineers are assigned an onboarding buddy for their first 30 days. The
standard laptop is a 16-inch MacBook Pro. Access to production systems requires
completing the security training and manager sign-off. The first deploy to
staging is expected within the first two weeks. Standups are daily at 9:30 AM.
""",
}


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    for name, text in ARTICLES.items():
        (DOCS / name).write_text(text)
    print(f"Wrote {len(ARTICLES)} documents to {DOCS}")


if __name__ == "__main__":
    main()
