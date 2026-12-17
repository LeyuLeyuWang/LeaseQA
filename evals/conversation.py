"""Live synthetic conversation. Inspect responses manually for factual correctness."""

from io import BytesIO
import httpx
from reportlab.pdfgen.canvas import Canvas

if __name__ == "__main__":
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180) as client:
        data=BytesIO()
        pdf=Canvas(data)
        facts=["Rent is $910 per month, due between the first and fifth day of each month.",
               "A refundable security deposit of $800 is required.", "Pets are prohibited.",
               "The tenant pays for electricity.", "Water is included.", "No indoor smoking.",
               "Late payment costs $25 after the fifth day."]
        for i, fact in enumerate(facts,1):
            pdf.drawString(50,700,f"{i}. {fact}")
            pdf.showPage()
        pdf.save()
        response=client.post("/documents",files={"file":("lease.pdf",data.getvalue())})
        print(response.status_code,flush=True)
        response.raise_for_status()
        path="/documents/"+response.json()["document_id"]
        history=[]
        failures=0
        try:
            for mode,q in [
                ("ask","Is rent due from the 1st to 5th of each month?"),
                ("ask","Do clauses 1 through 6 prohibit pets?"),
                ("ask","What is the fee for 3 to 5 days under clause 7?"),
                ("ask","第四条规则是什么"),
                ("ask","Can you explain it again in simple English?"),
                ("ask","tell me what them is in a simple sentence from 1th to 6th"),
                ("agent","How much is one month's rent plus my security deposit?"),
            ]:
                response=client.post(path+"/"+mode,json={"question":q,"history":history[-4:]})
                answer=response.json()
                print(q, response.status_code,answer.get("status"),answer.get("answer",answer.get("detail")),flush=True)
                if not response.is_success:
                    failures += 1
                else:
                    history.append(dict(question=q,answer=answer["answer"]))
        finally:
            client.delete(path)
        if failures:
            raise SystemExit(1)
