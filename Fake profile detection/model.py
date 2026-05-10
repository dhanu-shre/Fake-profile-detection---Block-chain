from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


MODEL_DIR = Path("data")


@dataclass
class DetectionResult:
    label: str
    confidence: float
    risk_score: float
    key_flags: List[str]


class FakeProfileDetector:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(n_estimators=80, random_state=42, max_depth=8)
        self.feature_names = [
            "followers",
            "following",
            "posts",
            "account_age_days",
            "profile_pic",
            "verified",
            "bio_length",
            "url_in_bio",
            "username_digit_ratio",
            "avg_post_interval_days",
            "engagement_rate",
            "reported_count",
        ]
        self._train_with_synthetic_data()

    def _train_with_synthetic_data(self) -> None:
        rng = np.random.default_rng(42)
        n = 1200

        followers = rng.integers(0, 250000, n)
        following = rng.integers(0, 12000, n)
        posts = rng.integers(0, 12000, n)
        account_age_days = rng.integers(1, 6500, n)
        profile_pic = rng.integers(0, 2, n)
        verified = rng.integers(0, 2, n)
        bio_length = rng.integers(0, 220, n)
        url_in_bio = rng.integers(0, 2, n)
        username_digit_ratio = rng.uniform(0, 1, n)
        avg_post_interval_days = rng.uniform(0.1, 60, n)
        engagement_rate = rng.uniform(0, 25, n)
        reported_count = rng.integers(0, 55, n)

        # Heuristic labeling to create a realistic training signal.
        suspicion_score = (
            (following > followers * 3).astype(int) * 1.3
            + (posts < 3).astype(int) * 0.9
            + (account_age_days < 35).astype(int) * 1.4
            + (profile_pic == 0).astype(int) * 0.8
            + (bio_length < 8).astype(int) * 0.7
            + (url_in_bio == 1).astype(int) * 0.7
            + (username_digit_ratio > 0.35).astype(int) * 1.2
            + (engagement_rate < 0.8).astype(int) * 1.1
            + (reported_count > 6).astype(int) * 1.9
            + (avg_post_interval_days > 20).astype(int) * 0.6
            - (verified == 1).astype(int) * 1.5
        )
        y = (suspicion_score > 3.0).astype(int)

        X = np.column_stack(
            [
                followers,
                following,
                posts,
                account_age_days,
                profile_pic,
                verified,
                bio_length,
                url_in_bio,
                username_digit_ratio,
                avg_post_interval_days,
                engagement_rate,
                reported_count,
            ]
        )

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        self.scaler.fit(X_train)
        self.model.fit(self.scaler.transform(X_train), y_train)

    def _risk_flags(self, profile: Dict) -> List[str]:
        flags = []
        if profile["following"] > (profile["followers"] + 1) * 3:
            flags.append("Unusual follow ratio")
        if profile["account_age_days"] < 45:
            flags.append("Very new account")
        if not profile["profile_pic"]:
            flags.append("No profile picture")
        if profile["username_digit_ratio"] > 0.4:
            flags.append("Automated-style username pattern")
        if profile["reported_count"] > 5:
            flags.append("High report history")
        if profile["engagement_rate"] < 1.0:
            flags.append("Weak engagement quality")
        return flags or ["No major red flags"]

    def predict(self, profile: Dict) -> DetectionResult:
        row = np.array(
            [
                [
                    profile["followers"],
                    profile["following"],
                    profile["posts"],
                    profile["account_age_days"],
                    int(profile["profile_pic"]),
                    int(profile["verified"]),
                    profile["bio_length"],
                    int(profile["url_in_bio"]),
                    profile["username_digit_ratio"],
                    profile["avg_post_interval_days"],
                    profile["engagement_rate"],
                    profile["reported_count"],
                ]
            ]
        )
        proba_fake = float(self.model.predict_proba(self.scaler.transform(row))[0][1])
        risk_score = round(proba_fake * 100, 2)
        label = "Likely Fake" if risk_score >= 50 else "Likely Genuine"
        confidence = round(max(proba_fake, 1 - proba_fake) * 100, 2)

        return DetectionResult(
            label=label,
            confidence=confidence,
            risk_score=risk_score,
            key_flags=self._risk_flags(profile),
        )
