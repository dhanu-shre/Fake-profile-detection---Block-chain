from datetime import datetime
from uuid import uuid4

from flask import Flask, render_template, request

from blockchain import PredictionBlockchain
from model import FakeProfileDetector


app = Flask(__name__)
detector = FakeProfileDetector()
chain = PredictionBlockchain()
history = []


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: str, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@app.route("/")
def home():
    total_checks = max(len(chain.chain) - 1, 0)
    fake_hits = sum(1 for item in history if item["label"] == "Likely Fake")
    genuine_hits = sum(1 for item in history if item["label"] == "Likely Genuine")
    chain_health = chain.is_valid()
    return render_template(
        "home.html",
        total_checks=total_checks,
        fake_hits=fake_hits,
        genuine_hits=genuine_hits,
        chain_health=chain_health,
    )


@app.route("/detector", methods=["GET", "POST"])
def detector_page():
    result = None
    profile_id = None
    if request.method == "POST":
        profile = {
            "followers": safe_int(request.form.get("followers"), 0),
            "following": safe_int(request.form.get("following"), 0),
            "posts": safe_int(request.form.get("posts"), 0),
            "account_age_days": safe_int(request.form.get("account_age_days"), 1),
            "profile_pic": request.form.get("profile_pic", "0") == "1",
            "verified": request.form.get("verified", "0") == "1",
            "bio_length": safe_int(request.form.get("bio_length"), 0),
            "url_in_bio": request.form.get("url_in_bio", "0") == "1",
            "username_digit_ratio": safe_float(request.form.get("username_digit_ratio"), 0.0),
            "avg_post_interval_days": safe_float(request.form.get("avg_post_interval_days"), 0.1),
            "engagement_rate": safe_float(request.form.get("engagement_rate"), 0.0),
            "reported_count": safe_int(request.form.get("reported_count"), 0),
        }
        result_obj = detector.predict(profile)
        profile_id = f"PF-{uuid4().hex[:10].upper()}"
        result = {
            "label": result_obj.label,
            "confidence": result_obj.confidence,
            "risk_score": result_obj.risk_score,
            "key_flags": result_obj.key_flags,
            "platform": request.form.get("platform", "Unknown"),
            "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        chain.add_prediction(profile_id, result)
        history.append({"profile_id": profile_id, **result})

    return render_template("detector.html", result=result, profile_id=profile_id)


@app.route("/analytics")
def analytics():
    total = len(history)
    fake_count = sum(1 for item in history if item["label"] == "Likely Fake")
    genuine_count = total - fake_count
    avg_risk = round(sum(item["risk_score"] for item in history) / total, 2) if total else 0
    highest_risk = max((item["risk_score"] for item in history), default=0)
    latest = list(reversed(history[-10:]))
    return render_template(
        "analytics.html",
        total=total,
        fake_count=fake_count,
        genuine_count=genuine_count,
        avg_risk=avg_risk,
        highest_risk=highest_risk,
        latest=latest,
    )


@app.route("/chain")
def chain_view():
    blocks = chain.latest(limit=30)
    return render_template("chain.html", blocks=blocks, chain_ok=chain.is_valid())


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
