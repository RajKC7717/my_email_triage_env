from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from typing import Optional, List

class MyEmailTriageAction(Action):
    response: str = Field(..., description="Agent's response to the current task")

class MyEmailTriageObservation(Observation):
    email_subject: str = Field(default="", description="Email subject line")
    email_body: str = Field(default="", description="Email body content")
    email_sender: str = Field(default="", description="Sender email address")
    task_name: str = Field(default="", description="Current task: classify / extract / draft_reply")
    task_instruction: str = Field(default="", description="What the agent must do")
    current_step: int = Field(default=0, description="Current step number")
    last_response: str = Field(default="", description="Agent's last response")
    feedback: str = Field(default="", description="Feedback on last response")