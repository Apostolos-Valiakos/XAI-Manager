# models.py
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime, timezone

db = SQLAlchemy()


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False)


class Report(db.Model):
    __tablename__ = "reports"

    id = db.Column(db.String(50), primary_key=True)
    ip_address = db.Column(db.String(45), nullable=False)
    role = db.Column(db.String(100), nullable=False)
    role_confidence = db.Column(db.Float, nullable=False)
    impact = db.Column(db.Float, nullable=False)
    likelihood = db.Column(db.Float, nullable=False)
    total_risk = db.Column(db.Float, nullable=False)
    risk_class = db.Column(db.String(20), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    generated_at = db.Column(
        db.DateTime, default=lambda: datetime.now(timezone.utc)
    )
    json_path = db.Column(db.String(255))
    pdf_path = db.Column(db.String(255))

    user = db.relationship("User")
