"""
eval/ragas_eval.py
──────────────────
Phase 2 Day 9 – RAGAS automated RAG evaluation.
Runs on 200 golden Q&A pairs; saves results to eval/last_ragas_scores.json.
CI/CD blocks deployment if faithfulness < 0.88.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

GOLDEN_QA_PATH = Path("eval/golden_qa.json")
SCORES_PATH = Path("eval/last_ragas_scores.json")
FAITHFULNESS_THRESHOLD = 0.88


# ── Golden Q&A set (sample – extend to 200) ───────────────────────────────────

SAMPLE_GOLDEN_QA = [
    {
        "question": "Who won the 2016 IPL season?",
        "ground_truth": "Sunrisers Hyderabad won the 2016 IPL season, defeating Royal Challengers Bengaluru in the final.",
    },
    {
        "question": "Which bowler has the best economy in death overs across all IPL seasons?",
        "ground_truth": "Jasprit Bumrah is widely regarded as having the best death-over economy in IPL history.",
    },
    {
        "question": "Tell me about MS Dhoni's captaincy record in the IPL",
        "ground_truth": "MS Dhoni has led Chennai Super Kings to multiple IPL titles and is known for his calm decision-making and finishing ability.",
    },
    {
        "question": "What is the average first innings score at Wankhede Stadium?",
        "ground_truth": "The average first innings score at Wankhede Stadium is approximately 165-175 runs.",
    },
    {
        "question": "How does Jasprit Bumrah bowl to Virat Kohli in death overs?",
        "ground_truth": "Bumrah typically bowls yorkers and slower balls outside off-stump to Kohli in the death overs, maintaining a tight line.",
    },
]


def load_golden_qa() -> list[dict]:
    if GOLDEN_QA_PATH.exists():
        return json.loads(GOLDEN_QA_PATH.read_text())
    logger.warning("Golden QA file not found – using sample set of %d", len(SAMPLE_GOLDEN_QA))
    return SAMPLE_GOLDEN_QA


def run_pipeline(question: str, retriever) -> tuple[str, list[str]]:
    """Run the RAG pipeline on a single question. Returns (answer, contexts)."""
    docs = retriever.retrieve(question)
    contexts = [d["text"] for d in docs]

    context_str = "\n\n".join(contexts[:5])
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    prompt = (
        f"Answer the following question using only the context provided.\n\n"
        f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"
    )
    answer = llm.invoke(prompt).content.strip()
    return answer, contexts


def evaluate(retriever=None, qdrant_url: str | None = None) -> dict:
    """
    Run RAGAS evaluation on the golden QA set.
    Returns dict with all 4 metric scores.
    """
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    if retriever is None:
        from rag.retriever import IPLRetriever
        retriever = IPLRetriever(
            qdrant_url=qdrant_url or os.environ.get("QDRANT_URL", "http://localhost:6333"),
            bm25_path=Path("rag/bm25_index.pkl"),
        )

    qa_pairs = load_golden_qa()
    logger.info("Evaluating on %d Q&A pairs …", len(qa_pairs))

    questions, answers, contexts, ground_truths = [], [], [], []

    for item in qa_pairs:
        q = item["question"]
        gt = item["ground_truth"]
        answer, ctx = run_pipeline(q, retriever)
        questions.append(q)
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(gt)
        logger.debug("Evaluated: %s → %s", q[:50], answer[:50])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0.0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        m.llm = llm
        if hasattr(m, "embeddings"):
            m.embeddings = embeddings

    result = ragas_evaluate(dataset, metrics=metrics)
    scores = {
        "faithfulness": round(float(result["faithfulness"]), 4),
        "answer_relevancy": round(float(result["answer_relevancy"]), 4),
        "context_precision": round(float(result["context_precision"]), 4),
        "context_recall": round(float(result["context_recall"]), 4),
        "last_evaluated": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(qa_pairs),
    }

    logger.info("RAGAS scores: %s", json.dumps(scores, indent=2))
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.write_text(json.dumps(scores, indent=2))

    return scores


def ci_check(scores: dict) -> None:
    """Fail CI if faithfulness is below threshold."""
    faith = scores.get("faithfulness", 0.0)
    if faith < FAITHFULNESS_THRESHOLD:
        logger.error(
            "RAGAS faithfulness %.4f is below threshold %.2f – blocking deployment.",
            faith,
            FAITHFULNESS_THRESHOLD,
        )
        sys.exit(1)
    logger.info(
        "RAGAS faithfulness %.4f ≥ %.2f – deployment approved.", faith, FAITHFULNESS_THRESHOLD
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scores = evaluate()
    ci_check(scores)
