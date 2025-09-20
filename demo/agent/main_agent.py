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
from .watcher_agent import WatcherAgent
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
        try:
            self.agents["watcher"] = WatcherAgent()
            logger.info("WatcherAgent (SmolVLM2) başarıyla yüklendi")
        except Exception as e:
            logger.error(f"WatcherAgent yüklenemedi: {e}")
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
        
        # Sistem mesajı ekle (ilk mesajsa)
        if len(state["messages"]) == 1:
            system_msg = SystemMessage(
                content="""Sen bir Manager Agent'sın. Kullanıcı isteklerini analiz edip uygun agent'a yönlendiriyorsun.
                
                Mevcut Agent'lar:
                1. EarthquakeAgent (Phi4): Deprem bilgileri, son depremler, deprem analizi, kandilli verileri
                2. WatcherAgent (SmolVLM2): Canlı kamera görüntüleri, video analizi, görüntü kontrolü
                
                Kamera, video, canlı izleme, görüntü kontrolü için WatcherAgent'ı kullan.
                Deprem verileri, son depremler için EarthquakeAgent'ı kullan.
                Diğer konularda kendin yanıt ver.
                
                Her zaman Türkçe yanıt ver."""
            )
            state["messages"] = [system_msg] + state["messages"]
        
        # Küçük harfe çevir
        message_lower = last_message.lower()
        
        # Watcher keywords - daha geniş liste
        watcher_keywords = [
            "kamera", "video", "canlı", "izle", "görüntü", "kontrol et",
            "taksim", "sultanahmet", "kapalı çarşı", "saraçhane", "metrohan",
            "watch", "stream", "analiz et", "bak", "göster", "kaydet",
            "görüntüle", "monitör", "gözle", "takip"
        ]
        
        # Earthquake keywords
        earthquake_keywords = [
            "deprem", "earthquake", "sarsıntı", "zelzele", "kandilli", 
            "koeri", "afad", "richter", "fay", "merkez üssü", "şiddet",
            "büyüklük", "artçı", "öncü", "son deprem", "depremler"
        ]
        
        # Kontrol et - Watcher öncelikli
        is_watcher_related = any(keyword in message_lower for keyword in watcher_keywords)
        is_earthquake_related = any(keyword in message_lower for keyword in earthquake_keywords)
        
        # Eğer hem kamera hem deprem geçiyorsa, context'e bak
        if is_watcher_related and is_earthquake_related:
            # "kamerada deprem var mı" gibi durumlar için watcher öncelikli
            if any(w in message_lower for w in ["kamera", "video", "görüntü", "canlı"]):
                state["request_type"] = "watcher"
            else:
                state["request_type"] = "earthquake"
        elif is_watcher_related:
            state["request_type"] = "watcher"
        elif is_earthquake_related:
            state["request_type"] = "earthquake"
        else:
            state["request_type"] = "general"
        
        state["current_step"] = "analyzed"
        
        logger.info(f"İstek analizi: Type={state['request_type']}, Message={last_message[:50]}...")
        
        return state
    
    def decide_route(self, state: AgentState) -> str:
        """Routing kararı"""
        request_type = state.get("request_type", "general")
        
        # Watcher agent kontrolü
        if request_type == "watcher" and "watcher" in self.agents:
            logger.info("Route: use_sub_agent (WatcherAgent)")
            return "use_sub_agent"
        
        # Earthquake agent kontrolü
        elif request_type == "earthquake" and "earthquake" in self.agents:
            logger.info("Route: use_sub_agent (EarthquakeAgent)")
            return "use_sub_agent"
        
        # Genel sorular için direct answer
        else:
            logger.info(f"Route: direct_answer (request_type: {request_type})")
            return "direct_answer"

    def route_to_agent(self, state: AgentState) -> Dict[str, Any]:
        """Uygun agent'ı seç"""
        request_type = state.get("request_type", "general")
        
        # Request type'a göre agent seç
        if request_type == "watcher":
            state["selected_agent"] = "watcher"
        elif request_type == "earthquake":
            state["selected_agent"] = "earthquake"
        else:
            state["selected_agent"] = None
        
        logger.info(f"Selected agent: {state['selected_agent']}")
        return state
    
    def call_sub_agent(self, state: AgentState) -> Dict[str, Any]:
        """Sub-agent'ı çağır"""
        agent_name = state.get("selected_agent")
        last_message = state["messages"][-1].content
        
        logger.info(f"Calling sub-agent: {agent_name}")
        
        if not agent_name:
            state["agent_response"] = {
                "success": False,
                "error": "No agent selected"
            }
            return state
        
        if agent_name not in self.agents:
            state["agent_response"] = {
                "success": False,
                "error": f"Agent bulunamadı: {agent_name}"
            }
            logger.error(f"Agent not found: {agent_name}")
            return state
        
        try:
            # İlgili agent'ı çağır
            agent = self.agents[agent_name]
            logger.info(f"Calling {agent_name}.process_request()")
            
            result = agent.process_request(last_message)
            
            state["agent_response"] = result
            logger.info(f"Sub-agent response received: success={result.get('success', False)}")
            
        except Exception as e:
            logger.error(f"Sub-agent çağrı hatası: {e}", exc_info=True)
            state["agent_response"] = {
                "success": False,
                "error": str(e)
            }
        
        return state
        
    def generate_response(self, state: AgentState) -> Dict[str, Any]:
        """Generate response using Gemini or sub-agent results."""
        try:
            agent_response = state.get("agent_response", {})
            
            if agent_response and agent_response.get("success"):
                # Sub-agent'tan başarılı yanıt
                response_content = agent_response["response"]
                
                # Video path varsa state'e ekle
                if agent_response.get("video_path"):
                    state["video_path"] = agent_response["video_path"]
                
                if agent_response.get("video_paths"):
                    state["video_paths"] = agent_response["video_paths"]
                
                final_response = AIMessage(content=response_content)
            else:
                # Normal Gemini yanıtı veya hata
                if agent_response and not agent_response.get("success"):
                    error_msg = agent_response.get("error", "Bilinmeyen hata")
                    final_response = AIMessage(
                        content=f"Üzgünüm, bilgi alınırken bir hata oluştu: {error_msg}"
                    )
                else:
                    # Direct Gemini response
                    response = self.llm.invoke(state["messages"])
                    final_response = response
            
            state["messages"].append(final_response)
            state["current_step"] = "completed"
            
            return state
            
        except Exception as e:
            error_msg = AIMessage(content=f"Üzgünüm, bir hata oluştu: {str(e)}")
            state["messages"].append(error_msg)
            state["current_step"] = "error"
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
        """Run method that returns response with video and map details."""
        logger.info(f"MainAgent run_with_details: {user_input}")
        
        if message_history is None:
            message_history = []
        
        message_history.append(HumanMessage(content=user_input))
        
        initial_state = {
            "messages": message_history,
            "current_step": "start",
            "request_type": None,
            "selected_agent": None,
            "agent_response": None,
            "video_path": None  # Video path için alan ekle
        }
        
        result = self.graph.invoke(initial_state)
        
        # Extract response, map and video
        response_text = ""
        map_object = None
        video_path = None
        
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                response_text = msg.content
                break
        
        # Check for map (earthquake agent)
        if result.get("agent_response") and result["agent_response"].get("map"):
            map_object = result["agent_response"]["map"]
        
        # Check for video (watcher agent)
        if result.get("agent_response") and result["agent_response"].get("video_path"):
            video_path = result["agent_response"]["video_path"]
        elif result.get("video_path"):
            video_path = result["video_path"]
        if result.get("agent_response") and result["agent_response"].get("video_paths"):
            video_paths = result["agent_response"]["video_paths"]
        else:
            video_paths = None
        
        return {
            "response": response_text or "Yanıt oluşturulamadı.",
            "map": map_object,
            "video": video_path,  # Tekli video
            "video_paths": video_paths  # Çoklu video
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