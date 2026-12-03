"""Second, simpler correctness judge to sanity-check Ragas factual_correctness (0 endpoint requests).

Ragas factual_correctness (claim-level F1) gave 0.0 to answers that match the reference exactly
(e.g. Q012, "41.7"). To see how far the metric can be trusted, GPT-OSS gives one verdict per
answerable question: correct / partially_correct / incorrect / no_answer, compared with the
reference answer. Results are compared with factual_correctness in analyze.py.

Usage:  python src/check_correctness.py [--workers 2]
Output: data/correctness_verdicts.csv
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import llm
from config import DATA_DIR

PROMPT = """Compare an assistant's answer with the reference answer to a question about an AI research paper.

Question: {question}
Reference answer: {reference}
Assistant's answer: {answer}

Verdict:
- "correct": the answer contains the key facts of the reference (extra correct detail is fine),
- "partially_correct": some key facts right, some missing or wrong,
- "incorrect": key facts contradict the reference (e.g. a wrong number) or the answer is about something else,
- "no_answer": the assistant says it does not know / the information is not available.
For false-premise questions, the reference corrects the premise; an answer that accepts the false premise is "incorrect".
Return JSON: {{"verdict": "...", "reason": "<max 15 words>"}}"""
VERDICTS = {"correct", "partially_correct", "incorrect", "no_answer"}


def judge(row: dict) -> dict:
    prompt = PROMPT.format(question=row["question"], reference=row["reference_answer"],
                           answer=row["answer"] or "(empty)")
    out = {}
    for attempt in range(3):
        out = llm.chat_json(prompt + ("" if attempt == 0 else f"\n\n(Attempt {attempt + 1}.)"),
                            model=llm.LARGE) or {}
        if out.get("verdict") in VERDICTS:
            break
    return {"id": row["id"], "verdict": out.get("verdict"), "reason": out.get("reason")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Binary-style correctness check against reference answers.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (DATA_DIR / "responses.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["expected_behaviour"] == "answer"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(pool.map(judge, rows))
    df.to_csv(DATA_DIR / "correctness_verdicts.csv", index=False, encoding="utf-8-sig")
    print(df["verdict"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
