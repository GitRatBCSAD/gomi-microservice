import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import joblib
import shap
from transformers import (
    pipeline,
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from ..schemas.analyze import CommitSentiment
from .constants import (
    DEFAULT_RISK_THRESHOLD, LOW_CONFIDENCE_COMMIT_THRESHOLD, BERT_MAX_LENGTH, MIN_COMMIT_WORDS,
    RISK_FEATURES,
)

import logging

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    sentiment_score: float
    low_info_ratio: float
    commit_sentiments: list[CommitSentiment]


class MLEngine:
    sentiment_pipeline: Any
    risk_model: Any
    scaler: Any
    shap_explainer: Any
    threshold: float
    min_commits: int
    features: list[str]
    model_version: str

    def __init__(self):
        self.sentiment_pipeline = None
        self.risk_model = None
        self.scaler = None
        self.shap_explainer = None
        self.threshold = DEFAULT_RISK_THRESHOLD
        self.min_commits = LOW_CONFIDENCE_COMMIT_THRESHOLD
        self.features = list(RISK_FEATURES)
        self.model_version = ""

    def load_models(
        self, hf_sentiment_repo: str, hf_risk_repo: str, hf_token: str | None = None
    ):
        """
        Loads the Hugging Face DistilBERT model, and downloads the scikit-learn models from Hugging Face.
        Run this ONCE when the FastAPI server starts.
        """
        logger.info("Loading DistilBERT Sentiment Model...")
        # Using Hugging Face's pipeline makes tokenization and softmax prediction a 1-liner
        tokenizer = DistilBertTokenizerFast.from_pretrained(
            hf_sentiment_repo, token=hf_token
        )
        model = DistilBertForSequenceClassification.from_pretrained(
            hf_sentiment_repo, token=hf_token
        )
        self.sentiment_pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            top_k=None,
            truncation=True,
            max_length=BERT_MAX_LENGTH,
        )

        logger.info("Downloading Risk Fusion Model from Hugging Face...")
        from huggingface_hub import hf_hub_download

        # Download the files directly from the HF Hub
        risk_model_path = hf_hub_download(
            repo_id=hf_risk_repo, filename="risk_model.joblib", token=hf_token
        )
        scaler_path = hf_hub_download(
            repo_id=hf_risk_repo, filename="gomi_scaler.joblib", token=hf_token
        )
        shap_path = hf_hub_download(
            repo_id=hf_risk_repo,
            filename="risk_model_shap_background.npy",
            token=hf_token,
        )
        threshold_path = hf_hub_download(
            repo_id=hf_risk_repo, filename="risk_threshold.json", token=hf_token
        )

        # Cached files live in snapshots/<revision>/, which names the exact version in use.
        sentiment_config_path = hf_hub_download(
            repo_id=hf_sentiment_repo, filename="config.json", token=hf_token
        )
        self.model_version = "+".join(
            Path(p).parent.name[:12] for p in (risk_model_path, sentiment_config_path)
        )

        # Load the downloaded sklearn objects
        self.risk_model = joblib.load(risk_model_path)
        self.scaler = joblib.load(scaler_path)

        # Load SHAP with the training background distribution
        X_train_bg = np.load(shap_path)
        self.shap_explainer = shap.LinearExplainer(self.risk_model, X_train_bg)

        with open(threshold_path) as f:
            meta = json.load(f)
        self.threshold = float(meta["threshold"])
        # The gate is chosen in the notebook and shipped with the model, so the two can't drift.
        self.min_commits = int(meta.get("min_commits", LOW_CONFIDENCE_COMMIT_THRESHOLD))
        # Features are selected by name, so the row always matches the training order.
        self.features = list(meta.get("features", RISK_FEATURES))
        unknown = set(self.features) - set(RISK_FEATURES)
        if unknown or len(self.features) != self.scaler.n_features_in_:
            raise ValueError(
                f"risk_threshold.json features {self.features} do not match the runtime "
                f"features {RISK_FEATURES} or the scaler width {self.scaler.n_features_in_}"
            )

        logger.info(
            f"All models loaded. Threshold: {self.threshold:.4f}, min_commits: {self.min_commits}, "
            f"features: {self.features}"
        )

    def compute_sentiment(self, commits: list[dict[str, Any]]) -> SentimentResult:
        """
        Evaluates a list of commits: [{hash, message, committed_at}, ...].
        Low-info messages are excluded from classification entirely (matches
        training -- DistilBERT is never run on them, see gomi_train.ipynb),
        not assigned a placeholder label.
        Returns: SentimentResult(sentiment_score, low_info_ratio, commit_sentiments)
        """
        if not commits:
            return SentimentResult(0.0, 0.0, [])

        low_info_commits = [
            c for c in commits if len(c["message"].split()) < MIN_COMMIT_WORDS
        ]
        valid_commits = [
            c for c in commits if len(c["message"].split()) >= MIN_COMMIT_WORDS
        ]
        low_info_ratio = len(low_info_commits) / len(commits)

        commit_sentiments: list[CommitSentiment] = []
        for c in low_info_commits:
            commit_sentiments.append(
                CommitSentiment(
                    hash=c["hash"],
                    message=c["message"],
                    committed_at=c["committed_at"],
                    code=None,
                    low_info=True,
                    risk_probability=None,
                    lines_added=c.get("lines_added"),
                    lines_deleted=c.get("lines_deleted"),
                    co_changed_files=c.get("co_changed_files"),
                )
            )

        if not valid_commits:
            return SentimentResult(0.0, low_info_ratio, commit_sentiments)

        valid_msgs = [c["message"] for c in valid_commits]
        results = self.sentiment_pipeline(valid_msgs)

        risk_probabilities = []
        for c, r in zip(valid_commits, results):
            best = max(r, key=lambda x: x["score"])
            code = best["label"].lower()
            risk_probability = min(
                sum(x["score"] for x in r if x["label"].lower() == "caution"), 1.0
            )
            risk_probabilities.append(risk_probability)
            commit_sentiments.append(
                CommitSentiment(
                    hash=c["hash"],
                    message=c["message"],
                    committed_at=c["committed_at"],
                    code=code,
                    low_info=False,
                    risk_probability=risk_probability,
                    lines_added=c.get("lines_added"),
                    lines_deleted=c.get("lines_deleted"),
                    co_changed_files=c.get("co_changed_files"),
                )
            )

        sentiment_score = sum(risk_probabilities) / len(risk_probabilities)

        return SentimentResult(sentiment_score, low_info_ratio, commit_sentiments)
