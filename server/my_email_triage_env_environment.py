from uuid import uuid4
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State
import random

try:
    from ..models import MyEmailTriageAction, MyEmailTriageObservation
except ImportError:
    from models import MyEmailTriageAction, MyEmailTriageObservation

def clamp(score: float) -> float:
    """Scores must be strictly between 0 and 1, not 0.0 or 1.0"""
    return round(max(0.05, min(0.95, score)), 2)


EMAILS = [
    {
        "subject": "Invoice #4521 overdue",
        "body": "Hi, your invoice #4521 for $340 was due on March 1st. Please pay immediately or your account will be suspended.",
        "sender": "billing@company.com",
        "category": "billing",
        "urgency": "high",
        "action_items": ["pay invoice", "contact billing"],
        "good_reply": "Thank you for the reminder. I will process the payment for invoice #4521 immediately and confirm once done.",
    },
    {
        "subject": "Server down in production",
        "body": "URGENT: Our main server has been down for 2 hours. Customers cannot access the platform. Need immediate help.",
        "sender": "ops@client.com",
        "category": "technical",
        "urgency": "critical",
        "action_items": ["investigate server", "restore service", "notify customers"],
        "good_reply": "We are treating this as a critical incident. Our team is investigating immediately and will provide an update within 30 minutes.",
    },
    {
        "subject": "Congratulations! You won a prize",
        "body": "Click here to claim your $1000 gift card. Limited time offer just for you!",
        "sender": "noreply@spam123.net",
        "category": "spam",
        "urgency": "none",
        "action_items": [],
        "good_reply": "",
    },
    {
        "subject": "Meeting rescheduled to Friday",
        "body": "Hi team, the Monday standup is moved to Friday 3pm. Please update your calendars and confirm attendance.",
        "sender": "manager@corp.com",
        "category": "general",
        "urgency": "low",
        "action_items": ["update calendar", "confirm attendance"],
        "good_reply": "Understood, I have updated my calendar for Friday at 3pm and will attend the rescheduled standup.",
    },
    {
        "subject": "Your password will expire in 3 days",
        "body": "Please reset your password before April 10 to avoid losing access to your account.",
        "sender": "security@internal.com",
        "category": "technical",
        "urgency": "medium",
        "action_items": ["reset password"],
        "good_reply": "Thank you for the reminder. I will reset my password before April 10 to ensure continued access.",
    },
]

TASKS = ["classify", "extract", "draft_reply"]

INSTRUCTIONS = {
    "classify": "Classify this email into exactly one category: billing, technical, spam, or general. Reply with just the category and a one-line reason.",
    "extract": "Extract: (1) urgency level — none/low/medium/high/critical, and (2) list all action items required. Be specific.",
    "draft_reply": "Draft a professional reply to this email. If it is spam, say 'No reply needed' and explain why.",
}


def grade_classify(response: str, email: dict):
    response = response.lower().strip()
    correct = email["category"]
    if correct in response:
        return 0.95, f"Correct! Category is '{correct}'."
    partial = {
        "billing": ["payment", "invoice", "money"],
        "technical": ["server", "bug", "error", "password", "reset"],
        "spam": ["spam", "scam", "fake", "prize"],
        "general": ["meeting", "schedule", "calendar"],
    }
    for keyword in partial.get(correct, []):
        if keyword in response:
            return 0.5, f"Partially correct. Expected '{correct}'."
    return 0.05, f"Incorrect. Expected category: '{correct}'."


def grade_extract(response: str, email: dict):
    response = response.lower()
    urgency = email["urgency"]
    action_items = email["action_items"]

    urgency_found = urgency in response or (urgency == "critical" and "urgent" in response)
    urgency_score = 0.4 if urgency_found else 0.0

    if not action_items:
        items_score = 0.6 if any(w in response for w in ["none", "no action", "nothing"]) else 0.2
    else:
        matched = sum(1 for item in action_items if any(w in response for w in item.split()))
        items_score = 0.6 * (matched / len(action_items))

    score = round(urgency_score + items_score, 2)
    feedback = f"Urgency {'found' if urgency_found else 'missed'} (expected: {urgency}). Items matched: {matched if action_items else 'N/A'}/{len(action_items)}."
    return score, feedback


def grade_draft_reply(response: str, email: dict):
    response = response.lower().strip()

    if email["category"] == "spam":
        if len(response) < 10 or any(w in response for w in ["no reply", "spam", "ignore", "n/a", "none", "not needed"]):
            return 1.0, "Correct — spam emails should not be replied to."
        return 0.3, "Spam emails should not receive a real reply."

    score = 0.0
    feedback_parts = []

    if len(response) > 30:
        score += 0.2
    else:
        feedback_parts.append("Reply too short.")

    polite_words = ["thank", "please", "will", "understand", "apolog", "assist", "happy to"]
    if any(w in response for w in polite_words):
        score += 0.3
    else:
        feedback_parts.append("Missing professional tone.")

    good_keywords = [w for w in email["good_reply"].lower().split() if len(w) > 5][:10]
    if good_keywords:
        matched = sum(1 for w in good_keywords if w in response)
        relevance = matched / len(good_keywords)
        score += 0.5 * relevance
        if relevance < 0.3:
            feedback_parts.append("Reply doesn't address the issue well.")

    feedback = " ".join(feedback_parts) if feedback_parts else "Good reply!"
    return round(min(score, 1.0), 2), feedback


class MyEmailTriageEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._episode_id = str(uuid4())
        self._step_count = 0
        self._current_email = random.choice(EMAILS)
        self._current_task = TASKS[0]
        self._task_index = 0

    def reset(self) -> MyEmailTriageObservation:
        self._episode_id = str(uuid4())
        self._step_count = 0
        self._current_email = random.choice(EMAILS)
        self._current_task = TASKS[0]
        self._task_index = 0
        return self._make_obs(feedback="", done=False, reward=0.0)

    def step(self, action: MyEmailTriageAction) -> MyEmailTriageObservation:
        self._step_count += 1
        response = action.response

        # If action specifies a task, use that grader directly
        task_to_grade = getattr(action, 'task', None) or self._current_task

        if task_to_grade == "classify":
            score, feedback = grade_classify(response, self._current_email)
        elif task_to_grade == "extract":
            score, feedback = grade_extract(response, self._current_email)
        else:
            score, feedback = grade_draft_reply(response, self._current_email)

        # Clamp strictly between 0 and 1
        score = max(0.05, min(0.95, score))

        self._task_index += 1
        done = True  # one step per task

        return self._make_obs(feedback=feedback, done=done, reward=score)

    def _make_obs(self, feedback: str, done: bool, reward: float) -> MyEmailTriageObservation:
        email = self._current_email or {}
        return MyEmailTriageObservation(
            email_subject=email.get("subject", ""),
            email_body=email.get("body", ""),
            email_sender=email.get("sender", ""),
            task_name=self._current_task or "",
            task_instruction=INSTRUCTIONS.get(self._current_task, "") if self._current_task else "",
            current_step=self._step_count,
            last_response="",
            feedback=feedback,
            done=done,
            reward=reward,
        )

    @property
    def state(self) -> State:
        return State(episode_id=self._episode_id, step_count=self._step_count)