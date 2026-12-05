from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Text,
    func,
    Index
)

from backend.database import Base


# ==================================
# 1. ACCOUNTS TABLE
# ==================================

class Account(Base):

    __tablename__ = "accounts"

    account_id = Column(String(100), primary_key=True)

    name = Column(String(150))
    account_type = Column(String(100))

    risk_score = Column(Float, default=0.0)
    risk_category = Column(String(50))

    investigation_status = Column(
        String(50),
        default="Pending Review"
    )

    ml_probability = Column(Float, default=0.0)

    total_volume = Column(Float, default=0.0)
    transaction_count = Column(Integer, default=0)

    incoming_amount = Column(Float, default=0.0)
    outgoing_amount = Column(Float, default=0.0)

    connected_accounts = Column(Integer, default=0)

    suspicious_pattern_count = Column(
        Integer,
        default=0
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )


# ==================================
# 2. TRANSACTIONS TABLE
# ==================================

class Transaction(Base):

    __tablename__ = "transactions"

    transaction_id = Column(
        String(100),
        primary_key=True
    )

    sender = Column(String(100), nullable=False)
    receiver = Column(String(100), nullable=False)

    amount = Column(Float, nullable=False)

    timestamp = Column(Integer)

    transaction_date = Column(String(100))

    transaction_type = Column(
        String(50),
        default="Transfer"
    )


# ==================================
# 3. RISK ASSESSMENTS TABLE
# ==================================

class RiskAssessment(Base):

    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, autoincrement=True)

    account_id = Column(
        String(100),
        ForeignKey("accounts.account_id"),
        nullable=False,
        index=True
    )

    risk_score = Column(Float)
    ml_probability = Column(Float)

    risk_category = Column(String(50))

    assessed_at = Column(
        DateTime,
        server_default=func.now()
    )


# ==================================
# 4. INVESTIGATION LOGS TABLE
# ==================================

class InvestigationLog(Base):

    __tablename__ = "investigation_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)

    account_id = Column(
        String(100),
        ForeignKey("accounts.account_id"),
        nullable=False,
        index=True
    )

    status = Column(String(50), nullable=False)

    note = Column(Text)

    updated_at = Column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now()
    )

