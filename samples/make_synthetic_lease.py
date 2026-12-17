from pathlib import Path
from textwrap import wrap

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

PAGES = [
    ("Rent and tenancy", [
        "Monthly rent is $900.",
        "Rent is due on the first day of each month.",
        "The lease begins on January 1, 2027, and ends on December 31, 2027.",
    ]),
    ("Security deposit", [
        "The security deposit is $900.",
        "The deposit may be applied to unpaid rent or damage beyond ordinary wear.",
    ]),
    ("Utilities", [
        "The tenant pays for electricity and internet.",
        "The landlord pays for water and trash collection.",
    ]),
    ("Move-out notice", [
        "The tenant must give 30 calendar days of written notice before moving out.",
        "Deliver written notice to the leasing office by hand or by mail.",
    ]),
    ("Maintenance and smoking", [
        "The tenant must report urgent maintenance problems to the leasing office.",
        "Smoking is prohibited inside the unit.",
    ]),
    ("Addenda: under-specified guest rule", [
        "Guest Addendum A: Overnight guests may stay up to seven nights per month.",
        "Guest Addendum B: Overnight guests may stay up to three nights per month.",
        "Both guest addenda have the same effective date and neither names a controlling rule.",
    ]),
]


def main():
    target = Path(__file__).with_name("synthetic_lease.pdf")
    pdf = Canvas(str(target), pagesize=letter, invariant=1)
    pdf.setTitle("Synthetic Rental Agreement")
    for number, (heading, clauses) in enumerate(PAGES, 1):
        pdf.setFillColor(HexColor("#283D4F"))
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(54, 731, "LEASEQA  /  SYNTHETIC RENTAL AGREEMENT")
        pdf.setFont("Helvetica-Bold", 23)
        pdf.drawString(54, 673, heading)
        pdf.setStrokeColor(HexColor("#ABBDC6"))
        pdf.line(54, 650, 558, 650)
        y = 609
        pdf.setFillColor(HexColor("#172633"))
        pdf.setFont("Helvetica", 12)
        for clause in clauses:
            for line in wrap(clause, width=80):
                pdf.drawString(54, y, line)
                y -= 19
            y -= 16
        pdf.setFont("Helvetica", 10)
        pdf.drawString(54, 54, "Fictional document for software testing")
        pdf.drawRightString(558, 54, f"{number} / {len(PAGES)}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    main()

