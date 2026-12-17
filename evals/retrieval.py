"""Multilingual retrieval benchmark with separate leases and shuffled evidence pages."""
import json
import random
from app.retrieval import LeaseRetriever
from app.schemas import Chunk

# Each topic has three independently worded queries. Rotate terms and page order across leases.
TOPICS = [
    ("Base rent is ${n} per month.", "What is the rent?|Monthly housing charge?|每月房租多少"),
    ("A refundable security deposit of ${n} is due at signing.", "What deposit is due?|How much security must I put down?|押金多少"),
    ("Residents must arrange electricity service.", "Who pays electricity?|Who sets up power service?|谁负责电费"),
    ("Water service is included in rent.", "Who covers water?|Do I pay separately for water?|水费包含在内吗"),
    ("The assigned parking space is number {n}.", "Which parking spot?|Where may I park my car?|车位在哪里"),
    ("Cats are permitted with written consent.", "Are cats allowed?|Can I bring a pet cat?|能养猫吗"),
    ("Overnight guests are limited to {days} nights.", "Guest limit?|Can friends stay overnight?|访客能住多久"),
    ("The move-out notice period is {days} calendar days.", "How much notice before moving out?|When should I give notice to leave?|搬走前多久通知"),
    ("Subletting requires prior written permission.", "Can I sublet?|Can I rent my room to another person?|转租需要批准吗"),
    ("Report plumbing leaks to the maintenance office.", "Where do I report leaks?|Who handles a dripping pipe?|漏水找谁"),
    ("Smoking is forbidden anywhere indoors.", "Is smoking allowed?|Can I smoke inside?|室内可以吸烟吗"),
    ("Quiet hours begin at 10 pm.", "When are quiet hours?|What time must music stop?|几点开始保持安静"),
    ("A lost key replacement costs ${fee}.", "Key replacement cost?|What if I lose my keys?|丢钥匙要赔多少"),
    ("Internet access is provided by the owner.", "Who provides internet?|Does the landlord supply Wi-Fi?|谁提供网络"),
    ("Rental payments are accepted by bank transfer.", "How do I pay rent?|Which payment method is accepted?|房租怎么付"),
    ("Bicycles must be stored in the rear shed.", "Where can I store a bicycle?|Where do bikes go?|自行车放哪"),
    ("Renewal requests must be made in writing.", "How do I renew?|Can I extend the lease verbally?|续租要书面申请吗"),
    ("The late fee is ${fee} after the grace period.", "What is the late fee?|Penalty for overdue payment?|迟交租金的罚款"),
]


def main():
    retriever = LeaseRetriever(1)
    rows = []
    for seed in range(3):
        doc = str(seed)
        topics = TOPICS.copy()
        random.Random(seed).shuffle(topics)
        chunks = [
            Chunk(doc, f"p{i}-c1", i, text.format(n=900+seed*200, days=7+seed*7, fee=20+seed*10))
            for i, (text, _) in enumerate(topics, 1)
        ]
        retriever.index(doc, chunks)
        for index, (_, questions) in enumerate(topics):
            for query in questions.split("|"):
                matches = retriever.search(doc, query)
                rows.append({"document": doc, "query": query, "expected": index+1,
                             "pages": [chunk.page for chunk in matches]})
        retriever.delete(doc)
    print(json.dumps({"total": len(rows), "hits": sum(r["expected"] in r["pages"] for r in rows),
                      "rows": rows}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
