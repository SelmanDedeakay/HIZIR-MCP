import os
from typing import Dict, Any, List, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
from .state import AgentState
from .earthquake_agent import EarthquakeAgent
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class MainAgent:
    """Manager Agent - Diğer agentları koordine eder"""
    
    def __init__(self):
        """Initialize the main agent with Gemini model and sub-agents."""
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.7,
            max_output_tokens=2048,
        )
        
        # Sub-agents dictionary
        self.agents = {}
        
        # EarthquakeAgent'ı yükle
        try:
            self.agents["earthquake"] = EarthquakeAgent()
            logger.info("EarthquakeAgent (Phi4) başarıyla yüklendi")
        except Exception as e:
            logger.error(f"EarthquakeAgent yüklenemedi: {e}")
        
        self.graph = self._create_graph()
        
    def _create_graph(self):
        """Create the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_request", self.analyze_request)
        workflow.add_node("route_to_agent", self.route_to_agent)
        workflow.add_node("call_sub_agent", self.call_sub_agent)
        workflow.add_node("generate_response", self.generate_response)
        workflow.add_node("direct_response", self.direct_response)
        
        # Set entry point
        workflow.set_entry_point("analyze_request")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "analyze_request",
            self.decide_route,
            {
                "use_sub_agent": "route_to_agent",
                "direct_answer": "direct_response"
            }
        )
        
        workflow.add_edge("route_to_agent", "call_sub_agent")
        workflow.add_edge("call_sub_agent", "generate_response")
        workflow.add_edge("direct_response", END)
        workflow.add_edge("generate_response", END)
        
        return workflow.compile()
    
    def analyze_request(self, state: AgentState) -> Dict[str, Any]:
        """İsteği analiz et ve hangi agentın kullanılacağına karar ver"""
        last_message = state["messages"][-1].content if state["messages"] else ""
        
        # Sistem mesajı ekle
        if len(state["messages"]) == 1:
            system_msg = SystemMessage(
                content="""Sen bir Manager Agent'sın. Kullanıcı isteklerini analiz edip uygun agent'a yönlendiriyorsun.
                
                Mevcut Agent'lar:
                1. EarthquakeAgent (Phi4): Deprem bilgileri, son depremler, deprem analizi
                
                Deprem ile ilgili sorularda EarthquakeAgent'ı kullan.
                Diğer konularda kendin yanıt ver.
                
                Her zaman Türkçe yanıt ver."""
            )
            state["messages"] = [system_msg] + state["messages"]
        
        # Deprem ile ilgili mi kontrol et
        earthquake_keywords = [
            "deprem", "earthquake", "sarsıntı", "zelzele", "kandilli", 
            "koeri", "afad", "richter", "fay", "merkez üssü", "şiddet",
            "büyüklük", "artçı", "öncü"
        ]
        
        is_earthquake_related = any(keyword in last_message.lower() for keyword in earthquake_keywords)
        
        state["request_type"] = "earthquake" if is_earthquake_related else "general"
        state["current_step"] = "analyzed"
        
        logger.info(f"İstek analizi: Type={state['request_type']}, Message={last_message[:50]}...")
        
        return state
    
    def decide_route(self, state: AgentState) -> str:
        """Routing kararı"""
        if state["request_type"] == "earthquake" and "earthquake" in self.agents:
            logger.info("Route: use_sub_agent (EarthquakeAgent)")
            return "use_sub_agent"
        else:
            logger.info("Route: direct_answer")
            return "direct_answer"
    
    def route_to_agent(self, state: AgentState) -> Dict[str, Any]:
        """Uygun agent'ı seç"""
        state["selected_agent"] = state["request_type"]
        logger.info(f"Selected agent: {state['selected_agent']}")
        return state
    
    def call_sub_agent(self, state: AgentState) -> Dict[str, Any]:
        """Sub-agent'ı çağır"""
        agent_name = state.get("selected_agent")
        last_message = state["messages"][-1].content
        
        logger.info(f"Calling sub-agent: {agent_name}")
        
        if agent_name not in self.agents:
            state["agent_response"] = {
                "success": False,
                "error": f"Agent bulunamadı: {agent_name}"
            }
            return state
        
        try:
            # İlgili agent'ı çağır
            agent = self.agents[agent_name]
            result = agent.process_request(last_message)
            
            state["agent_response"] = result
            logger.info(f"Sub-agent response received: success={result['success']}")
            
        except Exception as e:
            logger.error(f"Sub-agent çağrı hatası: {e}")
            state["agent_response"] = {
                "success": False,
                "error": str(e)
            }
        
        return state
    
    def generate_response(self, state: AgentState) -> Dict[str, Any]:
        """Sub-agent yanıtını kullanarak final yanıt oluştur"""
        agent_response = state.get("agent_response", {})
        
        if agent_response.get("success"):
            # Başarılı yanıt
            response_content = agent_response["response"]
            
            # Manager tarafından zenginleştirme (opsiyonel)
            enhanced_prompt = f"""
            Aşağıdaki bilgiyi kullanıcıya sun. Bilgi zaten analiz edilmiş durumda.
            Sadece küçük düzeltmeler yap ve kullanıcı dostu hale getir:
            
            {response_content}
            """
            
            try:
                # Gemini ile son rötuşlar (opsiyonel)
                final_response = self.llm.invoke([SystemMessage(content=enhanced_prompt)])
            except:
                final_response = AIMessage(content=response_content)
        else:
            # Hata durumu
            error_msg = agent_response.get("error", "Bilinmeyen hata")
            final_response = AIMessage(
                content=f"Üzgünüm, bilgi alınırken bir hata oluştu: {error_msg}"
            )
        
        state["messages"].append(final_response)
        state["current_step"] = "completed"
        
        return state
    
    def direct_response(self, state: AgentState) -> Dict[str, Any]:
        """Gemini ile doğrudan yanıt ver"""
        try:
            response = self.llm.invoke(state["messages"])
            state["messages"].append(response)
            state["current_step"] = "completed"
            
        except Exception as e:
            error_msg = AIMessage(content=f"Üzgünüm, bir hata oluştu: {str(e)}")
            state["messages"].append(error_msg)
            state["current_step"] = "error"
        
        return state
    
    def run(self, user_input: str, message_history: list = None) -> str:
        """Synchronous run method for the agent."""
        logger.info(f"MainAgent run: {user_input}")
        
        if message_history is None:
            message_history = []
        
        # Add user message
        message_history.append(HumanMessage(content=user_input))
        
        # Create initial state
        initial_state = {
            "messages": message_history,
            "current_step": "start",
            "request_type": None,
            "selected_agent": None,
            "agent_response": None
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Extract the last AI message
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                return msg.content
        
        return "Yanıt oluşturulamadı."
    def run_with_details(self, user_input: str, message_history: list = None) -> Dict[str, Any]:
        """Run method that returns both response and additional details like maps."""
        logger.info(f"MainAgent run_with_details: {user_input}")
        
        if message_history is None:
            message_history = []
        
        # Add user message
        message_history.append(HumanMessage(content=user_input))
        
        # Create initial state
        initial_state = {
            "messages": message_history,
            "current_step": "start",
            "request_type": None,
            "selected_agent": None,
            "agent_response": None
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Extract response and map if exists
        response_text = ""
        map_object = None
        
        # Get the last AI message
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                response_text = msg.content
                break
        
        # Check if there's a map from earthquake agent
        if result.get("agent_response") and result["agent_response"].get("map"):
            map_object = result["agent_response"]["map"]
        
        return {
            "response": response_text or "Yanıt oluşturulamadı.",
            "map": map_object
        }
    def get_agent_status(self) -> Dict[str, Any]:
        """Tüm agentların durumunu döndür"""
        status = {
            "manager": "active",
            "sub_agents": {}
        }
        
        for name, agent in self.agents.items():
            status["sub_agents"][name] = {
                "name": agent.name if hasattr(agent, 'name') else name,
                "status": "active",
                "capabilities": agent.get_capabilities() if hasattr(agent, 'get_capabilities') else []
            }
        
        return status