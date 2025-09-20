from typing import TypedDict, Annotated, Sequence, Optional, Any, Dict
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    """The state of our agent system."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    current_step: str
    request_type: Optional[str]  # earthquake, weather, general, etc.
    selected_agent: Optional[str]  # Hangi sub-agent seçildi
    agent_response: Optional[Dict[str, Any]]  # Sub-agent'tan gelen yanıt
    metadata: Optional[dict]
    collected_data: Optional[str]