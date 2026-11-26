"""Synthesize both demo document sets for ForgeAI.

Reproducible by design:
- prompts live in prompts/synthesis/ (committed)
- the catalogue CSV uses a fixed random seed
- every fact a document must contain is listed here, and each generated doc
  is checked for those facts' numbers; it is regenerated if any are missing.
"""
from __future__ import annotations

import csv
import os
import random
import re
from pathlib import Path
from string import Template

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from forgeai.llm import complete_text

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts" / "synthesis"
SYNTH_MODEL = os.getenv("FORGE_SYNTH_MODEL", "openai/gpt-oss-120b")
COMPANY = "Bluewater Ship Management"

# ---------------- HR demo ----------------

HR_POLICIES = [
    {"file": "leave_policy", "title": "Leave Policy", "facts": [
        "Permanent shore employees get 24 days of paid annual leave per calendar year.",
        "Annual leave accrues at 2 days per completed month of service.",
        "Employees on probation (first 6 months) may take at most 6 days of annual leave.",
        "A maximum of 10 unused annual leave days can be carried forward; excess days lapse on 31 March.",
        "Employees get 12 days of paid sick leave per year; unused sick leave is not carried forward.",
        "Sick leave of more than 2 consecutive days requires a medical certificate from a registered doctor.",
        "Female employees get 26 weeks of paid maternity leave.",
        "Male employees get 5 working days of paternity leave, to be taken within 3 months of the child's birth.",
        "Leave (except sick leave) must be applied for on the HR portal at least 7 days in advance.",
        "The reporting manager approves or rejects a leave request within 3 working days.",
    ]},
    {"file": "travel_expense_policy", "title": "Travel and Expense Policy", "facts": [
        "Employees below General Manager grade travel economy class on all flights.",
        "General Managers and above may book business class for flights longer than 4 hours.",
        "Daily allowance is INR 2,500 in metro cities and INR 1,800 in other cities.",
        "Hotel stay is capped at INR 6,000 per night in metro cities and INR 4,000 per night elsewhere.",
        "Local conveyance is reimbursed at actuals up to INR 1,000 per day.",
        "Expense claims must be submitted on the expense portal within 15 days of returning, with original receipts.",
        "Claims above INR 25,000 need approval from the department head.",
        "Alcohol is never reimbursed.",
        "For vessel visits, the port pass is arranged by the Marine Operations team and safety shoes and PPE are issued by the stores department.",
    ]},
    {"file": "conduct_hybrid_work_policy", "title": "Code of Conduct and Hybrid Work Policy", "facts": [
        "Employees may work from home up to 2 days per week with their manager's approval.",
        "Core working hours are 10:00 to 16:00 IST, during which employees must be reachable.",
        "Gifts from vendors worth more than INR 2,000 must be declared to the Compliance team within 7 days.",
        "Every employee submits a conflict-of-interest declaration annually by 31 January.",
        "Harassment complaints go to the Internal Committee at ic@bluewater.example.",
        "The disciplinary sequence is verbal warning, written warning, final warning, then termination.",
        "Vessel performance and client data must never be used for personal purposes or shared outside the company.",
        "Annual compliance training must be completed by 30 June each year.",
    ]},
]

HR_BRIEF = (
    "I need an assistant that answers HR policy questions for our shore staff at "
    "Bluewater Ship Management. It should cover leave, travel and expense claims and our "
    "code of conduct and hybrid work rules. Keep answers short, polite and always say which "
    "policy the answer comes from. It should also help employees with payroll questions such "
    "as salary slip breakdowns and tax deductions. It must not give legal advice."
)

# ---------------- Spares demo ----------------

SUPPLIERS = [
    {"file": "neptune_marine_terms", "supplier": "Neptune Marine Supplies Pte Ltd",
     "location": "Singapore", "categories": "Main Engine, Auxiliary Engine, Electrical, Safety",
     "facts": [
        "Minimum order value is USD 500.",
        "Bulk discount: 5% on orders above USD 5,000 and 10% on orders above USD 15,000 (order value before surcharges).",
        "Delivery to Singapore port takes 2 days after dispatch; delivery to Kochi or Mumbai adds 5 days on top of the catalogue lead time.",
        "Urgent orders are dispatched within 24 hours and carry a surcharge of 18% of the order value.",
        "Payment terms are net 30 days from invoice date.",
        "Warranty is 12 months from delivery.",
        "Returns are accepted within 30 days of delivery with a 15% restocking fee.",
        "Electrical items cannot be returned once delivered.",
        "Orders are placed by email to orders@neptune-marine.example.",
    ]},
    {"file": "malabar_marine_terms", "supplier": "Malabar Marine Spares Pvt Ltd",
     "location": "Kochi, India", "categories": "Pumps, Deck Machinery, Auxiliary Engine, Safety",
     "facts": [
        "There is no minimum order value.",
        "Bulk discount: 7% on orders above USD 10,000 (order value before surcharges).",
        "Delivery to Kochi port is next day after dispatch, to Mumbai 3 days, and to Singapore 7 days.",
        "Urgent orders are dispatched the same day and carry a surcharge of 25% of the order value.",
        "Payment terms are 50% advance with the order and 50% on delivery.",
        "Warranty is 6 months from delivery.",
        "Unused items can be returned within 14 days of delivery with a 10% restocking fee.",
        "A genuine-parts certificate is provided free of charge on request.",
        "Orders are placed by email to sales@malabar-marine.example.",
    ]},
]

CATALOGUE = {
    # category: (prefix, compatible_with, price range USD, items)
    "Main Engine": ("ME", "Main engine 6S60", (400, 9000), [
        "Fuel injector nozzle", "Cylinder liner", "Piston ring set", "Exhaust valve spindle",
        "Turbocharger bearing", "Fuel pump plunger", "Cylinder cover gasket", "Starting air valve"]),
    "Auxiliary Engine": ("AE", "Aux genset DG-500", (80, 2500), [
        "Connecting rod bearing", "Cooling water pump seal", "Lube oil filter element",
        "Governor actuator", "Fuel injection pipe", "Thermostat valve"]),
    "Pumps": ("PU", "Ballast and bilge system", (60, 1800), [
        "Centrifugal pump impeller", "Mechanical seal kit", "Bilge pump diaphragm",
        "Gear pump shaft", "Pump casing O-ring set"]),
    "Electrical": ("EL", "Main switchboard", (90, 3500), [
        "Circuit breaker 400A", "Alternator AVR", "Navigation light LED unit",
        "Motor starter contactor", "Battery charger module"]),
    "Deck Machinery": ("DK", "Deck machinery", (150, 6000), [
        "Mooring winch brake lining", "Windlass hydraulic motor", "Hatch cover seal",
        "Crane wire rope 22mm"]),
    "Safety": ("SF", "Life-saving appliances", (40, 900), [
        "Lifejacket SOLAS", "Immersion suit", "Fire extinguisher CO2 6kg",
        "EEBD breathing set", "Lifebuoy light"]),
}

SPARES_BRIEF = (
    "I need an assistant for our procurement team that helps find ship spare parts in our "
    "catalogue, checks price, stock and lead time, compares supplier terms and works out "
    "order totals including bulk discounts and urgent-delivery surcharges. It should be "
    "precise with numbers and refuse anything not related to procurement."
)

# ---------------- helpers ----------------

_REPLACE = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
            "\u201d": '"', "\u2022": "-", "\u20b9": "INR ", "\u2026": "...", "\u00a0": " ",
            "\u2265": ">=", "\u2264": "<=", "\u00d7": "x"}


def _latin1(text: str) -> str:
    for k, v in _REPLACE.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def write_pdf(markdown: str, path: Path, title: str) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, _latin1(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)
    for line in markdown.splitlines():
        line = line.strip().replace("**", "")
        if not line:
            pdf.ln(3)
        elif line.startswith("#"):
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 8, _latin1(line.lstrip("#").strip()),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, _latin1(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.output(str(path))


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def missing_numbers(doc: str, facts: list[str]) -> list[str]:
    """Facts whose numbers do not all appear in the generated doc."""
    doc_nums = _numbers(doc)
    return [f for f in facts if not _numbers(f) <= doc_nums]


def generate_doc(template: str, fields: dict, facts: list[str], label: str) -> str:
    prompt = Template((PROMPTS / template).read_text(encoding="utf-8")).substitute(
        company=COMPANY, facts="\n".join(f"- {f}" for f in facts), **fields)
    for attempt in range(3):
        doc = complete_text(prompt, model=SYNTH_MODEL, temperature=0.4)
        missing = missing_numbers(doc, facts)
        if not missing:
            print(f"  ok   {label} (attempt {attempt + 1})")
            return doc
        print(f"  retry {label}: {len(missing)} fact(s) missing numbers, e.g. {missing[0]}")
    print(f"  WARN {label}: kept last draft with {len(missing)} missing fact(s)")
    return doc


def save(doc: str, title: str, docs_dir: Path, source_dir: Path, stem: str) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / f"{stem}.md").write_text(doc, encoding="utf-8")  # readable source copy
    write_pdf(doc, docs_dir / f"{stem}.pdf", title)


def build_catalogue(path: Path, seed: int = 42) -> int:
    rng = random.Random(seed)
    suppliers_by_cat = {
        "Main Engine": ["Neptune Marine Supplies Pte Ltd"],
        "Electrical": ["Neptune Marine Supplies Pte Ltd"],
        "Pumps": ["Malabar Marine Spares Pvt Ltd"],
        "Deck Machinery": ["Malabar Marine Spares Pvt Ltd"],
        "Auxiliary Engine": ["Neptune Marine Supplies Pte Ltd", "Malabar Marine Spares Pvt Ltd"],
        "Safety": ["Neptune Marine Supplies Pte Ltd", "Malabar Marine Spares Pvt Ltd"],
    }
    used, rows = set(), []
    for category, (prefix, compat, (lo, hi), items) in CATALOGUE.items():
        for name in items:
            part_no = f"{prefix}-{rng.randint(1000, 9999)}"
            while part_no in used:
                part_no = f"{prefix}-{rng.randint(1000, 9999)}"
            used.add(part_no)
            rows.append({
                "part_no": part_no, "description": name, "category": category,
                "compatible_with": compat,
                "unit_price_usd": round(rng.uniform(lo, hi), 2),
                "stock_qty": rng.choice([0, 0, 2, 4, 6, 10, 15, 25, 40]),
                "lead_time_days": rng.choice([3, 5, 7, 10, 14, 21, 30]),
                "supplier": rng.choice(suppliers_by_cat[category]),
                "min_order_qty": rng.choice([1, 1, 1, 2, 4, 10]),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    print(f"Synthesizing demos with {SYNTH_MODEL}")

    hr = ROOT / "demos" / "hr"
    print("HR demo:")
    for p in HR_POLICIES:
        doc = generate_doc("hr_policy.md", {"title": p["title"]}, p["facts"], p["file"])
        save(doc, p["title"], hr / "docs", hr / "source", p["file"])
    (hr / "brief.md").write_text(HR_BRIEF, encoding="utf-8")

    spares = ROOT / "demos" / "spares"
    print("Spares demo:")
    n = build_catalogue(spares / "docs" / "spares_catalogue.csv")
    print(f"  ok   spares_catalogue.csv ({n} parts)")
    for s in SUPPLIERS:
        doc = generate_doc("supplier_terms.md",
                           {k: s[k] for k in ("supplier", "location", "categories")},
                           s["facts"], s["file"])
        save(doc, f"{s['supplier']} - Terms and Conditions", spares / "docs",
             spares / "source", s["file"])
    (spares / "brief.md").write_text(SPARES_BRIEF, encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()