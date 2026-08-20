"""Look at what retrieval returns for a question. Used to verify the eval set."""

import sys

from src.store import search


def inspect(question: str, k: int = 3) -> None:
    print(f"\nQ: {question}")
    print("=" * 72)
    for i, c in enumerate(search(question, k=k), start=1):
        print(f"\n[{i}] {c['similarity']:.3f}  {c['citation']}")
        print(c["text"][:400])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        inspect(" ".join(sys.argv[1:]))
    else:
        # The answerable eval questions. Read each one and confirm the fact
        # is really in the source before trusting the eval set.
        for q in [
            "Are students allowed to bring outside food into the mess?",
            "How often are mess charges levied?",
            "Can students take plates and glasses outside the mess hall?",
            "Are motorized vehicles permitted for hostellers?",
            "Can relatives stay in a student's hostel room?",
            "When can a student change their mess category?",
            "What are the rules about joining the mess and getting fee reductions?",
            "What permissions does a sick student need to stay in the hostel?",
            "What are the rules for registering a squad in the tournament?",
            "How many players must a team register?",
            "How many days notice must I give before changing mess category?",
            "Can students keep a refrigerator in their hostel room?",
            "Can students use a laptop charger in their room?",
            "Is my brother allowed to sleep in my hostel room?",
        ]:
            inspect(q)
            print("\n" + "-" * 72)