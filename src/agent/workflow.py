
import re
import sys

from pathlib import Path
from typing import TypedDict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, END

from src.agent.groq_explainer import generate_explanation


class AgentState(TypedDict):
    input_text: str
    input_type: str
    analysis_plan: Optional[list]
    tool_trace: Optional[list]
    url_result: Optional[dict]
    message_result: Optional[dict]
    email_result: Optional[dict]
    final_result: Optional[dict]
    ai_explanation: Optional[str]
    review_status: Optional[str]


# STAGE 1: UNDERSTAND THE INPUT

def understand_input(state: AgentState):

    text = state["input_text"].strip()

    if not text:
        raise ValueError("Please enter a URL or message.")

    email_markers = (
        "mime-version:" in text.lower()
        or "content-type:" in text.lower()
        or "authentication-results:" in text.lower()
    )
    header_block = re.search(
        r"(?is)\A(?:from|sender|subject):[^\r\n]*[\r\n]+"
        r"(?:[^\r\n]+:[^\r\n]*[\r\n]+)*"
        r"(?:subject|from|to|date):",
        text
    )

    bare_domain_pattern = (
        r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
        r"(?::\d+)?(?:/.*)?$"
    )

    if email_markers or header_block:
        input_type = "email"
    elif (
        text.lower().startswith(("http://", "https://", "www."))
        or bool(re.fullmatch(bare_domain_pattern, text))
    ):
        input_type = "url"
    else:
        input_type = "message"

    return {
        "input_type": input_type,
        "tool_trace": [
            "Input understanding completed",
            f"Input classified as {input_type}"
        ]
    }


# STAGE 2: PLAN WHICH DETECTION TOOL TO USE

def plan_analysis(state: AgentState):

    if state["input_type"] == "email":

        plan = ["email_detector"]

        trace = [
            "Analysis planner selected email detection",
            "Email parser, evidence rules and calibrated text model selected"
        ]

    elif state["input_type"] == "url":

        plan = ["url_detector"]

        trace = [
            "Analysis planner selected URL detection",
            "Random Forest URL detection tool selected"
        ]

    else:

        plan = ["message_detector"]

        trace = [
            "Analysis planner selected message detection",
            "Machine learning message classification selected",
            "Embedded URL analysis delegated to message detector"
        ]

    return {
        "analysis_plan": plan,
        "tool_trace": state["tool_trace"] + trace
    }


def route_analysis(state: AgentState):

    if "email_detector" in state["analysis_plan"]:
        return "email_analysis"

    if "url_detector" in state["analysis_plan"]:
        return "url_analysis"

    return "message_analysis"


# STAGE 3: EXECUTE THE SELECTED TOOL

def analyze_url(state: AgentState):

    from src.detection.url_detector import detect_url

    result = detect_url(state["input_text"])

    if not isinstance(result, dict):
        raise ValueError("URL detector returned an invalid result.")

    return {
        "url_result": result,
        "tool_trace": state["tool_trace"] + [
            "URL detector executed successfully"
            if result.get("prediction") != "UNAVAILABLE"
            else "URL model unavailable"
        ]
    }


def analyze_message(state: AgentState):

    from src.detection.message_detector import detect_message

    result = detect_message(state["input_text"])

    if not isinstance(result, dict):
        raise ValueError("Message detector returned an invalid result.")

    successful_urls = sum(
        1 for item in result.get("url_analysis", [])
        if item.get("analysis_status") == "SUCCESS"
    )

    failed_urls = sum(
        1 for item in result.get("url_analysis", [])
        if item.get("analysis_status") == "FAILED"
    )

    trace = [
        "Message detector executed successfully"
    ]

    if result.get("ml_model_status") in ("missing", "incompatible", "unavailable"):
        trace.append("Message ML model unavailable")

    if result.get("urls"):
        trace.append(
            f"Extracted {len(result['urls'])} URL(s) from the message"
        )

    if successful_urls:
        trace.append(
            f"URL analysis completed for {successful_urls} link(s)"
        )

    if failed_urls:
        trace.append(
            f"URL analysis failed for {failed_urls} link(s)"
        )

    if result.get("requires_human_review"):
        trace.append(
            "Message classification requires human review"
        )

    return {
        "message_result": result,
        "tool_trace": state["tool_trace"] + trace
    }


def analyze_email(state: AgentState):

    from src.email_security.email_parser import parse_email_bytes
    from src.email_security.email_detector import detect_email

    raw = state["input_text"].encode("utf-8", errors="replace")
    parsed = parse_email_bytes(raw)
    result = detect_email(parsed)
    result = result.copy()

    result["prediction"] = result["label"]
    result["category"] = "EMAIL"

    return {
        "email_result": result,
        "tool_trace": state["tool_trace"] + (
            [
                "Email parser executed successfully",
                "Email evidence analysis completed",
                "Email text model unavailable",
                "Available URL checks completed",
                "NEEDS REVIEW reply recommendation generated",
            ]
            if result.get("text_model_status") == "unavailable"
            else [
                "Email parser executed successfully",
                "Email evidence analysis completed",
                "Calibrated email text model and URL checks completed",
                "YES / NO / REVIEW reply recommendation generated",
            ]
        )
    }


# STAGE 4: COLLECT DETECTION EVIDENCE

def collect_evidence(state: AgentState):

    if state["input_type"] == "email":
        result = state["email_result"]
    elif state["input_type"] == "url":
        result = state["url_result"]
    else:
        result = state["message_result"]

    if not isinstance(result, dict):
        raise ValueError(
            "Detection tool did not return a valid result."
        )

    result = result.copy()

    result["agent_analysis"] = {
        "input_type": state["input_type"],
        "tools_used": state["analysis_plan"],
        "evidence_collected": True
    }

    return {
        "final_result": result,
        "tool_trace": state["tool_trace"] + [
            "Detection evidence collected"
        ]
    }


# STAGE 5: VALIDATE AND REVIEW THE RESULT

def review_evidence(state: AgentState):

    result = state["final_result"].copy()

    checks = []

    if state["input_type"] == "email":
        required_fields = [
            "label",
            "needs_human_review",
            "indicators"
        ]
    else:
        required_fields = [
            "prediction",
            "risk_score",
            "indicators"
        ]

    missing_fields = [
        field for field in required_fields
        if field not in result
    ]

    if missing_fields:
        checks.append(
            "Missing required fields: " + ", ".join(missing_fields)
        )
    else:
        checks.append(
            "Required detection fields verified"
        )

    # Validate prediction.

    prediction = result.get("label") if state["input_type"] == "email" else result.get("prediction")

    valid_prediction = (
        isinstance(prediction, str)
        and bool(prediction.strip())
    )

    if valid_prediction:
        checks.append("Prediction field verified")
    else:
        checks.append("Prediction field is invalid")

    # Validate risk score.

    if state["input_type"] == "email":
        valid_risk = True
        checks.append("Email detector label verified; risk score is not used")
    else:
        risk_score = result.get("risk_score")
        valid_risk = (
            isinstance(risk_score, (int, float))
            and not isinstance(risk_score, bool)
            and 0 <= risk_score <= 100
        )

        if valid_risk:
            checks.append("Risk score range verified")
        else:
            checks.append("Risk score is invalid")

    # Validate indicators.

    indicators = result.get("indicators")

    valid_indicators = isinstance(indicators, list)

    if valid_indicators:
        checks.append("Detection indicators verified")
    else:
        checks.append("Detection indicators are invalid")

    # Determine whether the detection result passed validation.

    validation_passed = (
        not missing_fields
        and valid_prediction
        and valid_risk
        and valid_indicators
    )

    # Check whether the detector itself requested human review.

    detection_requires_review = (
        result.get("requires_human_review", False)
        or result.get("review_status") == "REQUIRES_REVIEW"
        or result.get("category") == "NEEDS REVIEW"
        or result.get("prediction") == "NEEDS REVIEW"
        or result.get("label") == "NEEDS REVIEW"
        or (
            state["input_type"] == "email"
            and result.get("reply_recommendation", {}).get("decision") == "REVIEW"
        )
    )

    if detection_requires_review:
        checks.append(
            "Detection uncertainty requires human review"
        )

    # Final review status.

    if not validation_passed:
        review_status = "REQUIRES_REVIEW"
        checks.append(
            "Agent validation failed; manual inspection required"
        )

    elif detection_requires_review:
        review_status = "REQUIRES_REVIEW"
        checks.append(
            "Output is valid, but the classification is uncertain"
        )

    else:
        review_status = "PASSED"
        checks.append(
            "Detection result passed agent validation"
        )

    # Count embedded URL analyses.

    url_analysis = result.get("url_analysis", [])

    url_count = (
        len(url_analysis)
        if isinstance(url_analysis, list)
        else 0
    )

    # Store review information without changing the detector prediction.

    result["agent_review"] = {
        "status": review_status,
        "validation_status": (
            "PASSED" if validation_passed else "FAILED"
        ),
        "human_review_required": (
            not validation_passed or detection_requires_review
        ),
        "checks": checks,
        "embedded_urls_analyzed": url_count
    }

    return {
        "final_result": result,
        "review_status": review_status,
        "tool_trace": state["tool_trace"] + [
            f"Evidence validation completed: "
            f"{'PASSED' if validation_passed else 'FAILED'}",
            f"Agent review completed: {review_status}"
        ]
    }


# STAGE 6: GENERATE AI SECURITY EXPLANATION

def explain_result(state: AgentState):

    explanation = generate_explanation(
        state["final_result"]
    )

    return {
        "ai_explanation": explanation,
        "tool_trace": state["tool_trace"] + [
            "Groq AI security explanation generated"
        ]
    }


# BUILD THE LANGGRAPH AGENT

def build_agent():

    workflow = StateGraph(AgentState)

    workflow.add_node(
        "understand_input",
        understand_input
    )

    workflow.add_node(
        "plan_analysis",
        plan_analysis
    )

    workflow.add_node(
        "url_analysis",
        analyze_url
    )

    workflow.add_node(
        "message_analysis",
        analyze_message
    )

    workflow.add_node(
        "email_analysis",
        analyze_email
    )

    workflow.add_node(
        "collect_evidence",
        collect_evidence
    )

    workflow.add_node(
        "review_evidence",
        review_evidence
    )

    workflow.add_node(
        "ai_explanation",
        explain_result
    )

    workflow.set_entry_point("understand_input")

    workflow.add_edge(
        "understand_input",
        "plan_analysis"
    )

    workflow.add_conditional_edges(
        "plan_analysis",
        route_analysis,
        {
            "url_analysis": "url_analysis",
            "message_analysis": "message_analysis",
            "email_analysis": "email_analysis"
        }
    )

    workflow.add_edge(
        "url_analysis",
        "collect_evidence"
    )

    workflow.add_edge(
        "message_analysis",
        "collect_evidence"
    )

    workflow.add_edge(
        "email_analysis",
        "collect_evidence"
    )

    workflow.add_edge(
        "collect_evidence",
        "review_evidence"
    )

    workflow.add_edge(
        "review_evidence",
        "ai_explanation"
    )

    workflow.add_edge(
        "ai_explanation",
        END
    )

    return workflow.compile()


agent = build_agent()


# MAIN AGENT FUNCTION

def run_agent(user_input):

    if not isinstance(user_input, str):
        raise TypeError("Input must be text.")

    if not user_input.strip():
        raise ValueError("Please enter a URL or message.")

    initial_state = {
        "input_text": user_input,
        "input_type": "",
        "analysis_plan": None,
        "tool_trace": [],
        "url_result": None,
        "message_result": None,
        "email_result": None,
        "final_result": None,
        "ai_explanation": None,
        "review_status": None
    }

    result = agent.invoke(initial_state)

    # Preserve compatibility with the existing GUI.

    return {
        "detection": result["final_result"],
        "explanation": result["ai_explanation"]
    }


# TEST THE AGENT

if __name__ == "__main__":

    test_inputs = [
        "https://www.google.com",

        (
            "Your account is blocked. Verify your password "
            "at http://paypal-security-login.example.com/verify"
        ),

        (
            "Pay me 50000 rupees or I will expose "
            "your private information."
        ),

        "give me your acc password, i am company owner",

        "Hello, how are you? I hope you are doing well."
    ]

    for test_input in test_inputs:

        try:

            result = run_agent(test_input)

            detection = result["detection"]

            print("\n" + "=" * 60)
            print("SMART AI PHISHING DETECTION AGENT")
            print("=" * 60)

            print("Input:", test_input)

            print(
                "Prediction:",
                detection.get("prediction", "UNKNOWN")
            )

            print(
                "Risk Score:",
                detection.get("risk_score", "N/A")
            )

            print(
                "Category:",
                detection.get("category", "URL")
            )

            print(
                "Agent Review:",
                detection.get("agent_review", {}).get(
                    "status", "UNKNOWN"
                )
            )

            print(
                "Validation:",
                detection.get("agent_review", {}).get(
                    "validation_status", "UNKNOWN"
                )
            )

            print(
                "Human Review Required:",
                detection.get("agent_review", {}).get(
                    "human_review_required", False
                )
            )

            print("\nIndicators:")

            for indicator in detection.get("indicators", []):
                print("-", indicator)

            print("\nAI SECURITY EXPLANATION")
            print("-" * 35)
            print(result["explanation"])

        except Exception as error:

            print("\nAgent execution failed:")
            print(type(error).__name__ + ":", error)
