"""
evaluation.py
=============
Evaluation for Attention-Based RAG System
COMP/EECE 7/8740 — Neural Networks | University of Memphis

Metrics:
  - BLEU-1 / BLEU-4   : n-gram precision (fluency)
  - ROUGE-L            : longest common subsequence (recall)
  - Token F1           : token overlap between answer and reference
  - Exact Match (EM)   : strict full-string match

Comparison:
  RAG (retrieval + generation)  vs.  Baseline (generation only, no context)

Outputs:
  - Console table
  - evaluation_results.csv   (per-question scores)
  - evaluation_summary.json  (aggregate scores)

Install:
  pip install rouge-score nltk
"""

import json
import csv
import re
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter, defaultdict

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Download NLTK tokenizer data silently
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

from generation import RAGPipeline, build_prompt, generate_answer
from retrieval_pipeline import format_context, retrieve

# ── Output paths ──────────────────────────────────────────────────────────────
RESULTS_CSV  = "evaluation_results.csv"
SUMMARY_JSON = "evaluation_summary.json"

# ══════════════════════════════════════════════════════════════════════════════
# GOLDEN QA DATASET  (ISLR v2 — matches the indexed textbook)
# ══════════════════════════════════════════════════════════════════════════════

GOLDEN_QA: List[Dict] = [
    {
        "id": 1,
        "question": "What is the bias-variance tradeoff?",
        "reference": (
            "The bias-variance tradeoff refers to the tension between a model's "
            "ability to minimize bias, which is error from incorrect assumptions, "
            "and variance, which is sensitivity to fluctuations in training data. "
            "Increasing model flexibility tends to reduce bias but increase variance. "
            "The expected test MSE equals bias squared plus variance plus irreducible error."
        ),
        "category": "statistical learning",
    },
    {
        "id": 2,
        "question": "How does k-nearest neighbors classification work?",
        "reference": (
            "KNN classification identifies the K training points closest to a test "
            "observation, estimates the conditional probability for each class based "
            "on the fraction of neighbors belonging to that class, and assigns the "
            "test point to the class with the highest estimated probability."
        ),
        "category": "classification",
    },
    {
        "id": 3,
        "question": "What is regularization and why is it used?",
        "reference": (
            "Regularization adds a penalty term to the loss function to shrink "
            "coefficient estimates toward zero, reducing model complexity and "
            "preventing overfitting. Ridge regression uses an L2 penalty while "
            "Lasso uses an L1 penalty which can set coefficients exactly to zero."
        ),
        "category": "regression",
    },
    {
        "id": 4,
        "question": "What is cross-validation and how is it used to select models?",
        "reference": (
            "Cross-validation estimates test error by repeatedly splitting data into "
            "training and validation sets. K-fold cross-validation divides data into k "
            "folds, trains on k-1 folds and validates on the remaining fold, then averages "
            "the error across all k iterations. It is used to select tuning parameters "
            "and compare models without using test data."
        ),
        "category": "model selection",
    },
    {
        "id": 5,
        "question": "Explain the difference between bagging and boosting.",
        "reference": (
            "Bagging builds multiple trees on bootstrap samples and averages their "
            "predictions to reduce variance. Boosting builds trees sequentially where "
            "each tree focuses on the residual errors of the previous trees, reducing "
            "bias. Bagging trains trees independently while boosting trains them in sequence."
        ),
        "category": "ensemble methods",
    },
    {
        "id": 6,
        "question": "What is principal component analysis?",
        "reference": (
            "Principal component analysis finds a low-dimensional representation of "
            "data by identifying directions of maximum variance. The first principal "
            "component is the direction along which observations vary the most. "
            "Subsequent components are orthogonal to previous ones and capture the "
            "next greatest variance, allowing dimensionality reduction."
        ),
        "category": "unsupervised learning",
    },
    {
        "id": 7,
        "question": "What is the purpose of the ROC curve?",
        "reference": (
            "The ROC curve plots the true positive rate against the false positive rate "
            "at all possible classification thresholds. It summarizes the performance of "
            "a binary classifier across all thresholds. The area under the ROC curve (AUC) "
            "measures overall classifier performance, with a value of 1 being perfect "
            "and 0.5 being no better than random chance."
        ),
        "category": "classification",
    },
    {
        "id": 8,
        "question": "How does a decision tree make predictions?",
        "reference": (
            "A decision tree partitions the feature space into regions by making "
            "recursive binary splits based on feature thresholds. For regression, "
            "the predicted value in each region is the mean of training observations "
            "in that region. For classification, the predicted class is the most "
            "common class among training observations in that region."
        ),
        "category": "tree methods",
    },
    {
        "id": 9,
        "question": "What is logistic regression used for?",
        "reference": (
            "Logistic regression is used for binary classification. It models the "
            "probability that an observation belongs to a particular class using the "
            "logistic function to ensure predictions fall between 0 and 1. The log-odds "
            "of the outcome is modeled as a linear combination of the predictors."
        ),
        "category": "classification",
    },
    {
        "id": 10,
        "question": "What are the advantages of random forests over single decision trees?",
        "reference": (
            "Random forests reduce overfitting by averaging many decorrelated trees. "
            "Each tree is built on a bootstrap sample and at each split only a random "
            "subset of features is considered, which decorrelates the trees. This "
            "reduces variance compared to a single tree while maintaining low bias, "
            "leading to better test set performance."
        ),
        "category": "ensemble methods",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> List[str]:
    """Lowercase and tokenize text into words."""
    return nltk.word_tokenize(text.lower())


def compute_bleu(reference: str, hypothesis: str) -> Dict[str, float]:
    """Compute BLEU-1 and BLEU-4 scores."""
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    smoothie   = SmoothingFunction().method1

    bleu1 = sentence_bleu(
        [ref_tokens], hyp_tokens,
        weights=(1, 0, 0, 0),
        smoothing_function=smoothie,
    )
    bleu4 = sentence_bleu(
        [ref_tokens], hyp_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothie,
    )
    return {"bleu1": round(bleu1, 4), "bleu4": round(bleu4, 4)}


def compute_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, hypothesis)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }


def compute_token_f1(reference: str, hypothesis: str) -> float:
    """Token-level F1: harmonic mean of precision and recall over token bags."""
    ref_tokens = Counter(tokenize(reference))
    hyp_tokens = Counter(tokenize(hypothesis))
    common     = sum((ref_tokens & hyp_tokens).values())

    if common == 0:
        return 0.0

    precision = common / sum(hyp_tokens.values())
    recall    = common / sum(ref_tokens.values())
    f1        = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


def compute_exact_match(reference: str, hypothesis: str) -> int:
    """1 if answers match exactly (after normalisation), else 0."""
    def normalise(s):
        s = s.lower().strip()
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", " ", s)
        return s
    return int(normalise(reference) == normalise(hypothesis))


def score_answer(reference: str, hypothesis: str) -> Dict[str, float]:
    """Run all metrics and return a combined dict."""
    metrics = {}
    metrics.update(compute_bleu(reference, hypothesis))
    metrics.update(compute_rouge(reference, hypothesis))
    metrics["token_f1"]    = compute_token_f1(reference, hypothesis)
    metrics["exact_match"] = compute_exact_match(reference, hypothesis)
    return metrics


def clean_answer(text: str) -> str:
    """Strip stray special tokens left by Mistral."""
    return text.replace("</s>", "").replace("<s>", "").strip()


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE (no retrieval)
# ══════════════════════════════════════════════════════════════════════════════

BASELINE_SYSTEM = (
    "You are an academic assistant. Answer the following question "
    "as accurately and concisely as possible."
)


def baseline_answer(question: str, tokenizer, model) -> str:
    """Generate an answer using the LLM alone — no retrieved context."""
    prompt = (
        f"<s>[INST] <<SYS>>\n{BASELINE_SYSTEM}\n<</SYS>>\n\n"
        f"Question: {question} [/INST]"
    )
    return clean_answer(generate_answer(prompt, tokenizer, model, stream=False))


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation(rag: RAGPipeline) -> List[Dict]:
    """
    Run all golden QA pairs through both RAG and baseline,
    score each answer, and return detailed per-question results.
    """
    results = []
    total   = len(GOLDEN_QA)

    print("\n" + "=" * 70)
    print(f"  Evaluating {total} questions  —  RAG vs Baseline")
    print("=" * 70)

    for i, qa in enumerate(GOLDEN_QA, 1):
        qid       = qa["id"]
        question  = qa["question"]
        reference = qa["reference"]
        category  = qa["category"]

        print(f"\n[{i}/{total}] {question[:65]}…")

        # ── RAG answer ────────────────────────────────────────────────────────
        t0 = time.time()
        rag_results = retrieve(
            question,
            rag.index, rag.chunks, rag.sources,
            rag.embed_model, rag.top_k,
        )
        context    = format_context(rag_results, max_chars=2500)
        rag_prompt = build_prompt(question, context)
        rag_ans    = clean_answer(
            generate_answer(rag_prompt, rag.tokenizer, rag.model, stream=False)
        )
        rag_time   = round(time.time() - t0, 2)

        # ── Baseline answer ───────────────────────────────────────────────────
        t0        = time.time()
        base_ans  = baseline_answer(question, rag.tokenizer, rag.model)
        base_time = round(time.time() - t0, 2)

        # ── Score both ────────────────────────────────────────────────────────
        rag_scores  = score_answer(reference, rag_ans)
        base_scores = score_answer(reference, base_ans)

        print(
            f"  RAG   → ROUGE-L={rag_scores['rougeL']:.3f}  "
            f"F1={rag_scores['token_f1']:.3f}  ({rag_time}s)"
        )
        print(
            f"  Base  → ROUGE-L={base_scores['rougeL']:.3f}  "
            f"F1={base_scores['token_f1']:.3f}  ({base_time}s)"
        )

        results.append({
            "id":        qid,
            "category":  category,
            "question":  question,
            "reference": reference,
            # RAG
            "rag_answer": rag_ans,
            "rag_time":   rag_time,
            **{f"rag_{k}": v for k, v in rag_scores.items()},
            # Baseline
            "base_answer": base_ans,
            "base_time":   base_time,
            **{f"base_{k}": v for k, v in base_scores.items()},
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════════

METRIC_KEYS = ["bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "token_f1", "exact_match"]


def compute_summary(results: List[Dict]) -> Dict:
    """Average all metrics over all questions."""
    summary = {"rag": {}, "base": {}}
    n = len(results)
    for key in METRIC_KEYS:
        summary["rag"][key]  = round(sum(r[f"rag_{key}"]  for r in results) / n, 4)
        summary["base"][key] = round(sum(r[f"base_{key}"] for r in results) / n, 4)
    return summary


def print_summary_table(summary: Dict):
    """Print a formatted comparison table to the console."""
    print("\n" + "=" * 70)
    print("  EVALUATION SUMMARY — RAG vs Baseline")
    print("=" * 70)
    print(f"  {'Metric':<14}{'RAG':>10}{'Baseline':>12}{'Delta':>10}")
    print("  " + "-" * 44)
    for key in METRIC_KEYS:
        rag_val  = summary["rag"][key]
        base_val = summary["base"][key]
        delta    = rag_val - base_val
        sign     = "+" if delta >= 0 else ""
        label    = key.upper().replace("_", "-")
        bar      = "▲" if delta > 0 else ("▼" if delta < 0 else "─")
        print(
            f"  {label:<14}{rag_val:>10.4f}{base_val:>12.4f}"
            f"  {sign}{delta:.4f} {bar}"
        )
    print("=" * 70)


def print_per_category(results: List[Dict]):
    """Print average ROUGE-L and Token F1 grouped by category (RAG vs Baseline)."""
    cat_scores = defaultdict(list)
    for r in results:
        cat_scores[r["category"]].append(
            (r["rag_rougeL"], r["rag_token_f1"],
             r["base_rougeL"], r["base_token_f1"])
        )

    print("\n  ROUGE-L & Token F1 by Category (RAG vs Baseline):")
    print(f"  {'Category':<24} {'RAG-RL':>8} {'Base-RL':>8}  {'RAG-F1':>8} {'Base-F1':>8}")
    print("  " + "-" * 62)
    for cat, scores in sorted(cat_scores.items()):
        n      = len(scores)
        avg_rr = sum(s[0] for s in scores) / n
        avg_rf = sum(s[1] for s in scores) / n
        avg_br = sum(s[2] for s in scores) / n
        avg_bf = sum(s[3] for s in scores) / n
        print(
            f"  {cat:<24} {avg_rr:>8.3f} {avg_br:>8.3f}  {avg_rf:>8.3f} {avg_bf:>8.3f}"
        )


def save_results(results: List[Dict], summary: Dict):
    """Save per-question CSV and aggregate summary JSON."""
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Saved per-question results → {RESULTS_CSV}")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved aggregate summary    → {SUMMARY_JSON}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  RAG Evaluation — COMP/EECE 7/8740 Neural Networks")
    print("=" * 70)

    rag     = RAGPipeline()
    results = run_evaluation(rag)
    summary = compute_summary(results)

    print_summary_table(summary)
    print_per_category(results)
    save_results(results, summary)

    print("\n  Done.\n")
