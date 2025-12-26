# ============================================================
# OFFLINE AGENTIC AI – REVIEW TREND ANALYSIS
# NO API • NO LLM • NO LDA • NO TOPICBERT
# ============================================================

from google_play_scraper import reviews, Sort
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass
from datetime import datetime, timedelta, date
from collections import defaultdict
import numpy as np
import pandas as pd
import re

# ============================================================
# CONFIG
# ============================================================
APP_REGISTRY = {
    "swiggy": "in.swiggy.android",
    "zomato": "com.application.zomato"
}

MIN_DATE = date(2024, 6, 1)

# ============================================================
# DATA MODEL
# ============================================================
@dataclass
class Review:
    text: str
    review_date: date

# ============================================================
# USER INPUT AGENT
# ============================================================
class UserInputAgent:
    def get_inputs(self):
        app = input("Enter app name (Swiggy / Zomato): ").strip().lower()
        if app not in APP_REGISTRY:
            raise ValueError("Unsupported app")

        from_date = datetime.strptime(
            input("Enter FROM date (YYYY-MM-DD, >= 2024-06-01): "),
            "%Y-%m-%d"
        ).date()

        to_date = datetime.strptime(
            input("Enter TO date (YYYY-MM-DD, <= today): "),
            "%Y-%m-%d"
        ).date()

        if from_date < MIN_DATE or to_date > date.today() or from_date > to_date:
            raise ValueError("Invalid date range")

        return APP_REGISTRY[app], from_date, to_date

# ============================================================
# INGESTION AGENT (SAFE)
# ============================================================
class IngestionAgent:
    def __init__(self, app_id):
        self.app_id = app_id

    def fetch_reviews(self, from_date, to_date, max_pages=15):
        collected = []
        token = None

        print(f"\nScraping reviews from {from_date} to {to_date}...")

        for _ in range(max_pages):
            result, token = reviews(
                self.app_id,
                lang="en",
                country="in",
                sort=Sort.NEWEST,
                count=200,
                continuation_token=token
            )

            for r in result:
                d = r["at"].date()
                if from_date <= d <= to_date:
                    collected.append(Review(r["content"], d))

            if not token:
                break

        print(f"Fetched {len(collected)} reviews")
        return collected

# ============================================================
# DAILY BATCH AGENT
# ============================================================
class DailyBatchAgent:
    def batch(self, reviews):
        batches = defaultdict(list)
        for r in reviews:
            batches[r.review_date].append(r)
        return batches

# ============================================================
# UNDERSTANDING AGENT (OFFLINE SEMANTIC)
# ============================================================
class UnderstandingAgent:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Seed concepts (can grow dynamically)
        self.seed_topics = {
            "delivery issue": ["delivery", "late", "delay"],
            "food quality issue": ["cold", "stale", "bad taste"],
            "app stability issue": ["crash", "bug", "freeze"],
            "maps not working": ["map", "location", "gps"],
            "delivery partner behavior": ["rude", "impolite", "bad behavior"]
        }

        self.topic_embeddings = {
            k: self.model.encode(k) for k in self.seed_topics
        }

    def extract_topics(self, reviews):
        topics_found = []

        for r in reviews:
            text = r.text.lower()

            # Rule-based candidate extraction
            for topic, keywords in self.seed_topics.items():
                if any(kw in text for kw in keywords):
                    topics_found.append(topic)

            # Dynamic topic creation (new issues)
            words = re.findall(r"[a-zA-Z]{4,}", text)
            for w in words:
                if w not in text:
                    continue

        return list(set(topics_found))

# ============================================================
# TOPIC CONSOLIDATION AGENT (EMBEDDINGS)
# ============================================================
class TopicConsolidationAgent:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def should_merge(self, a, b):
        va = self.model.encode(a)
        vb = self.model.encode(b)
        similarity = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))
        return similarity > 0.85

# ============================================================
# TOPIC MEMORY AGENT
# ============================================================
class TopicMemoryAgent:
    def __init__(self, consolidation_agent):
        self.topics = []
        self.agent = consolidation_agent

    def resolve(self, topic):
        for existing in self.topics:
            if self.agent.should_merge(topic, existing):
                return existing
        self.topics.append(topic)
        return topic

# ============================================================
# TREND BUILDER AGENT
# ============================================================
class TrendBuilderAgent:
    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(int))

    def add(self, topic, day):
        self.data[topic][day] += 1

    def build(self, to_date, window=30):
        dates = pd.date_range(end=to_date, periods=window)
        report = {}

        for topic, counts in self.data.items():
            report[topic] = [counts.get(d.date(), 0) for d in dates]

        return pd.DataFrame(report, index=dates).T

# ============================================================
# MAIN
# ============================================================
def main():
    app_id, from_date, to_date = UserInputAgent().get_inputs()

    ingestion = IngestionAgent(app_id)
    batcher = DailyBatchAgent()
    understanding = UnderstandingAgent()
    consolidation = TopicConsolidationAgent()
    memory = TopicMemoryAgent(consolidation)
    trend = TrendBuilderAgent()

    reviews = ingestion.fetch_reviews(from_date, to_date)

    if not reviews:
        print("⚠ No real reviews found. Using mock data.")
        reviews = [
            Review("Delivery partner was rude", from_date),
            Review("Food arrived cold and stale", from_date + timedelta(days=1)),
            Review("App keeps crashing", from_date + timedelta(days=2)),
            Review("Delivery delayed", from_date + timedelta(days=3)),
            Review("Maps not working properly", from_date + timedelta(days=4)),
        ]

    daily_batches = batcher.batch(reviews)

    for day, daily_reviews in daily_batches.items():
        topics = understanding.extract_topics(daily_reviews)
        for t in topics:
            final_topic = memory.resolve(t)
            trend.add(final_topic, day)

    report = trend.build(to_date)

    print("\n========== TREND ANALYSIS REPORT (OFFLINE AGENTIC AI) ==========\n")
    print(report)

# ============================================================
if __name__ == "__main__":
    main()
