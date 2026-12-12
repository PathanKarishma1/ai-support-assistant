"""Regression test for conversation memory (uses the Gemini API, about 20 seconds).

Usage:  python test_followups.py

Each case has a short chat history, a new message, and keywords the answer must contain.
"""
import time

import rag

CASES = [
    # (previous question, previous answer, new message, expected keywords)
    ("What is the warranty on headphones?", "Headphones carry a 6-month warranty.",
     "and for electronics?", ["12"]),
    ("How long does standard delivery take?", "Standard delivery takes 4 to 7 working days.",
     "what about express?", ["1 to 3", "1-3"]),
    ("How much does ShopEase Plus cost?", "ShopEase Plus costs Rs. 299 per year.",
     "and what do I get with it?", ["express", "early", "30"]),
    ("What is the Cash on Delivery limit?", "Cash on Delivery is available for orders up to Rs. 15,000.",
     "is there any fee for that?", ["40"]),
    ("How long are ShopEase Coins valid?", "Coins expire 12 months after they are earned.",
     "and how much of an order can I pay with them?", ["20"]),
    # Regression: a complete question with typos must NOT be changed by earlier chat
    ("I'm a Plus member, how many days do I have to return an item?", "30 days",
     "wat is the refnd timline", ["5 to 7", "5-7"]),
    # Topic switch: a complete question after an unrelated one
    ("What is the warranty on headphones?", "Headphones carry a 6-month warranty.",
     "How do I delete my account?", ["30", "settings", "privacy"]),
    # Small talk after a conversation
    ("What is the warranty on headphones?", "Headphones carry a 6-month warranty.",
     "thanks", ["welcome"]),
]


def main():
    passed = 0
    for i, (prev_q, prev_a, msg, keywords) in enumerate(CASES, start=1):
        history = [{"role": "user", "content": prev_q}, {"role": "assistant", "content": prev_a}]
        reply, _, understood = rag.answer(msg, history)
        ok = any(k.lower() in reply.lower() for k in keywords)
        passed += ok
        print(f"{i}. {'PASS' if ok else 'FAIL'}  {msg!r}")
        print(f"     understood as: {understood!r}")
        print(f"     answer: {reply[:110]!r}")
        time.sleep(4)
    print(f"\n{passed}/{len(CASES)} follow-up cases passed")


if __name__ == "__main__":
    main()
