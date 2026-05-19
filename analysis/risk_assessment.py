# analysis/risk_assessment.py

from jsonschema import validate
from jsonschema import ValidationError # Keep ValidationError for explicit use

# --- Constants/Configuration ---
input_schema = {
    "type": "object",
    "properties": {
        "ipAddress": {"type": "string", "format": "ipv4"},
        "networkRole": {"type": "string", "minLength": 1},
        "roleConfidence": {"type": "number", "minimum": 0, "maximum": 1},
        "impactValue": {"type": "number", "minimum": 0, "maximum": 10},
        "likelihoodValue": {"type": "number", "minimum": 0, "maximum": 10}
    },
    "required": ["ipAddress", "networkRole", "roleConfidence", "impactValue", "likelihoodValue"],
    "additionalProperties": False
}

CRITICALITY_MATRIX = {
    "AMF": {"level": "TIER_0_CORE", "desc": "Access and Mobility Management Function"},
    "SMF": {"level": "TIER_0_CORE", "desc": "Session Management Function"},
    "UPF": {"level": "TIER_0_CORE", "desc": "User Plane Function"},
    "AUSF": {"level": "TIER_0_CORE", "desc": "Authentication Server Function"},
    "UDM": {"level": "TIER_0_CORE", "desc": "Unified Data Management"},
    "PCF": {"level": "TIER_1_HIGH", "desc": "Policy Control Function"},
    "gNB": {"level": "TIER_2_STANDARD", "desc": "5G Base Station"},
    "CU": {"level": "TIER_2_STANDARD", "desc": "Central Unit"},
    "DU": {"level": "TIER_2_STANDARD", "desc": "Distributed Unit"},
    "RAN": {"level": "TIER_2_STANDARD", "desc": "Radio Access Network Component"}
}

# --- Risk Aggregation and Classification (Analysis 1) ---

def validate_input_data(data):
    """
    Validates the incoming JSON data against the predefined schema.
    Raises ValidationError if validation fails.
    """
    validate(instance=data, schema=input_schema)

def calculate_risk_and_class(impact: float, likelihood: float) -> tuple[float, str]:
    """
    Calculates the total risk score and its classification based on impact and likelihood.
    Uses standard risk-matrix multiplication (0–100 scale) per NIST/ISO 27005.
    """
    total_risk = round(impact * likelihood, 1)

    risk_class = (
        "CRITICAL" if total_risk >= 50 else
        "HIGH"     if total_risk >= 25 else
        "MEDIUM"   if total_risk >= 10 else
        "LOW"
    )
    return total_risk, risk_class


# --- Contextual Significance Mapping (Analysis 3) ---

def map_contextual_significance(role: str, confidence: float) -> dict:
    """
    Maps the network role to a criticality level and provides a narrative.
    """
    role_key = next((k for k in CRITICALITY_MATRIX if k in role.upper()), None)
    crit = CRITICALITY_MATRIX.get(role_key, {"level": "UNKNOWN", "desc": "Unknown role"})
    
    why_matters = f"This is a **{crit['level']}** component. {crit['desc']}."
    if confidence < 0.7:
        why_matters += f" **Warning**: Role confidence low ({confidence:.2f})."
        
    return {
        "criticalityLevel": crit["level"],
        "whyItMatters": why_matters
    }

# Export schema and class for use in app.py or documentation
RISK_INPUT_SCHEMA = input_schema