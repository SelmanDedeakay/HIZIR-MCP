import os
from typing import Dict, Any, List, Optional, Callable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
from .state import AgentState
from .earthquake_agent import EarthquakeAgent
import logging
import json
from .damage_estimator_agent import DamageEstimatorAgent
from .watcher_agent import WatcherAgent
from .config import ModelConfig, RoutingConfig
from .prompts import MainAgentPrompts
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class MainAgent:
    """Manager Agent - Diğer agentları koordine eder"""
    
    def __init__(self):
        """Initialize the main agent with Gemini model and sub-agents."""
        self.llm = ChatGoogleGenerativeAI(
            model=ModelConfig.GEMINI_MODEL,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=ModelConfig.GEMINI_TEMPERATURE,
            max_output_tokens=ModelConfig.GEMINI_MAX_OUTPUT_TOKENS,
        )
        
        # Sub-agents dictionary
        self.agents = {}
        # Progress callback (UI'ye durum bildirmek için)
        self.progress_callback = None
        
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
            
        try:
            self.agents["damage_estimator"] = DamageEstimatorAgent()
            logger.info("✅ DamageEstimatorAgent (YOLO11) başarıyla yüklendi")
        except Exception as e:
            logger.error(f"❌ DamageEstimatorAgent yüklenemedi: {e}")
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
    
    def set_progress_callback(self, cb: Optional[Callable[[str, Dict[str, Any]], None]]):
        """Durum güncellemeleri için callback ayarla."""
        self.progress_callback = cb
    
    def _notify(self, event: str, data: Optional[Dict[str, Any]] = None):
        """UI'ye durum bildiren yardımcı metot."""
        if data is None:
            data = {}
        try:
            if self.progress_callback:
                self.progress_callback(event, data)
        except Exception:
            # UI callback hataları ana akışı bozmasın
            pass
    
    def analyze_request(self, state: AgentState) -> Dict[str, Any]:
        """İsteği analiz et ve hangi agentın kullanılacağına karar ver"""
        last_message = state["messages"][-1].content if state["messages"] else ""
        self._notify("analyzing_request", {"message_preview": last_message[:80] if last_message else ""})
        
        # Sistem mesajı ekle (ilk mesajsa)
        if len(state["messages"]) == 1:
            system_msg = SystemMessage(content=MainAgentPrompts.SYSTEM_MESSAGE)
            state["messages"] = [system_msg] + state["messages"]
        
        # Küçük harfe çevir
        message_lower = last_message.lower()
        
        # Watcher keywords - daha geniş liste
        watcher_keywords = RoutingConfig.WATCHER_KEYWORDS
        
        # Earthquake keywords
        earthquake_keywords = RoutingConfig.EARTHQUAKE_KEYWORDS
        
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
        self._notify("request_analyzed", {"request_type": state["request_type"]})
        
        return state
    
    def decide_route(self, state: AgentState) -> str:
        """Routing kararı"""
        request_type = state.get("request_type", "general")
        
        # Watcher agent kontrolü
        if request_type == "watcher" and "watcher" in self.agents:
            logger.info("Route: use_sub_agent (WatcherAgent)")
            self._notify("route_decided", {"route": "use_sub_agent", "agent": "watcher"})
            return "use_sub_agent"
        
        # Earthquake agent kontrolü
        elif request_type == "earthquake" and "earthquake" in self.agents:
            logger.info("Route: use_sub_agent (EarthquakeAgent)")
            self._notify("route_decided", {"route": "use_sub_agent", "agent": "earthquake"})
            return "use_sub_agent"
        
        # Genel sorular için direct answer
        else:
            logger.info(f"Route: direct_answer (request_type: {request_type})")
            self._notify("route_decided", {"route": "direct_answer", "agent": None, "request_type": request_type})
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
        self._notify("agent_selected", {"selected_agent": state["selected_agent"]})
        return state
    
    def call_sub_agent(self, state: AgentState) -> Dict[str, Any]:
        """Sub-agent'ı çağır"""
        agent_name = state.get("selected_agent")
        last_message = state["messages"][-1].content
        
        logger.info(f"Calling sub-agent: {agent_name}")
        self._notify("calling_sub_agent", {"agent": agent_name})
        
        if not agent_name:
            state["agent_response"] = {
                "success": False,
                "error": "No agent selected"
            }
            self._notify("sub_agent_skipped", {"reason": "no_agent_selected"})
            return state
        
        if agent_name not in self.agents:
            state["agent_response"] = {
                "success": False,
                "error": f"Agent bulunamadı: {agent_name}"
            }
            logger.error(f"Agent not found: {agent_name}")
            self._notify("sub_agent_error", {"agent": agent_name, "error": "not_found"})
            return state
        
        try:
            # İlgili agent'ı çağır
            agent = self.agents[agent_name]
            logger.info(f"Calling {agent_name}.process_request()")
            
            # WatcherAgent için akıllı kamera seçimi
            if agent_name == "watcher":
                selected_cameras = self._select_cameras_with_gemini(last_message)
                if selected_cameras:
                    # Kamera seçimini agent'a bildir
                    result = agent.process_request_with_cameras(last_message, selected_cameras)
                else:
                    # Fallback: normal process_request
                    result = agent.process_request(last_message)
            else:
                result = agent.process_request(last_message)
            
            state["agent_response"] = result
            logger.info(f"Sub-agent response received: success={result.get('success', False)}")
            self._notify("sub_agent_response", {"agent": agent_name, "success": result.get("success", False)})
            
        except Exception as e:
            logger.error(f"Sub-agent çağrı hatası: {e}", exc_info=True)
            state["agent_response"] = {
                "success": False,
                "error": str(e)
            }
            self._notify("sub_agent_error", {"agent": agent_name, "error": str(e)})
        
        return state
    
    def _select_cameras_with_gemini(self, user_request: str) -> List[str]:
        """Gemini ile akıllı kamera seçimi"""
        try:
            from .config import CameraConfig
            
            # Mevcut kameraları formatla
            camera_list = []
            for cam_id, cam_info in CameraConfig.CAMERA_STREAMS.items():
                camera_list.append(f"- {cam_id}: {cam_info['name']} ({cam_info['location']})")
            
            available_cameras = "\n".join(camera_list)
            
            # Gemini'a kamera seçimi sorgusu
            selection_prompt = MainAgentPrompts.CAMERA_SELECTION_PROMPT.format(
                user_request=user_request,
                available_cameras=available_cameras
            )
            
            logger.info("Gemini ile kamera seçimi yapılıyor...")
            self._notify("camera_selection", {"message": "Akıllı kamera seçimi yapılıyor..."})
            
            response = self.llm.invoke([HumanMessage(content=selection_prompt)])
            
            # JSON yanıtını parse et
            import json
            import re
            try:
                response_content = response.content.strip()
                
                # Markdown kod bloğunu temizle
                if "```json" in response_content:
                    # ```json ile ``` arasındaki içeriği al
                    json_match = re.search(r'```json\s*(.*?)\s*```', response_content, re.DOTALL)
                    if json_match:
                        response_content = json_match.group(1).strip()
                elif "```" in response_content:
                    # Genel ``` bloğu
                    json_match = re.search(r'```\s*(.*?)\s*```', response_content, re.DOTALL)
                    if json_match:
                        response_content = json_match.group(1).strip()
                
                # JSON parse et
                selection_data = json.loads(response_content)
                selected_cameras = selection_data.get("cameras", [])
                
                # Geçerli kameraları filtrele
                from .config import CameraConfig
                valid_cameras = []
                for cam in selected_cameras:
                    if cam in CameraConfig.CAMERA_STREAMS:
                        valid_cameras.append(cam)
                    else:
                        logger.warning(f"Invalid camera ID: {cam}")
                
                logger.info(f"Gemini kamera seçimi: {valid_cameras}")
                self._notify("camera_selection_done", {"cameras": valid_cameras})
                
                return valid_cameras
                
            except json.JSONDecodeError as je:
                logger.error(f"JSON parse hatası: {je}, Raw Response: {response.content}")
                return []
                
        except Exception as e:
            logger.error(f"Kamera seçimi hatası: {e}")
            return []
        
    def generate_response(self, state: AgentState) -> Dict[str, Any]:
        """Generate response using Gemini or sub-agent results."""
        try:
            agent_response = state.get("agent_response", {})
            
            # Sub-agent'tan yanıt geldiyse
            if agent_response and agent_response.get("success"):
                self._notify("generating_response", {"mode": "sub_agent"})
                response_content = agent_response["response"]
                
                # 1. VIDEO VAR MI KONTROL ET
                video_path = agent_response.get("video_path")
                if video_path:
                    state["video_path"] = video_path
                
                # Çoklu video varsa
                video_paths = agent_response.get("video_paths")
                if video_paths:
                    state["video_paths"] = video_paths
                
                # 2. HARİTA VAR MI KONTROL ET (EarthquakeAgent'tan)
                if agent_response.get("map"):
                    state["map"] = agent_response["map"]
                
                # 3. DEPREM VEYA SARSINTI TESPİT EDİLDİ Mİ? (WatcherAgent'tan)
                shake_detected = agent_response.get("shaking_detected", False)
                massive_shaking = agent_response.get("massive_shaking", False)
                earthquake_detected = agent_response.get("earthquake_detected", False)
                
                if ((earthquake_detected or shake_detected or massive_shaking) and 
                    video_path and 
                    "damage_estimator" in self.agents):
                    
                    if massive_shaking:
                        logger.info("🚨🚨 MASSIVE SHAKING tespit edildi! Otomatik hasar analizi başlatılıyor...")
                    elif earthquake_detected:
                        logger.info("🚨 Deprem tespit edildi! Otomatik hasar analizi başlatılıyor...")
                    else:
                        logger.info("⚠️ Sarsıntı tespit edildi! Otomatik hasar analizi başlatılıyor...")
                    
                    self._notify("damage_analysis_start", {"video": video_path, "agent": "damage_estimator"})
                    # Aktif agent'ı damage_estimator olarak güncelle
                    self._notify("agent_selected", {"selected_agent": "damage_estimator"})
                    self._notify("calling_sub_agent", {"agent": "damage_estimator"})
                    
                    try:
                        # Damage Estimator'ı çalıştır
                        damage_result = self.agents["damage_estimator"].process_request(video_path)
                        
                        if damage_result.get("success"):
                            is_demo = agent_response.get("is_demo", False)
                            # Her iki modda da sadece Phi4 metnini ekle (ek başlık/ayraç yok)
                            response_content = f"{response_content}\n\n{damage_result['response']}"

                            # Damage video varsa state'e ekle
                            if damage_result.get("output_video"):
                                state["damage_video"] = damage_result["output_video"]
                            # İstatistik ve özet bilgileri state'e ekle (UI grafik için)
                            if damage_result.get("statistics"):
                                state["damage_stats"] = damage_result["statistics"]
                            if damage_result.get("analysis") and damage_result["analysis"].get("summary"):
                                state["damage_summary"] = damage_result["analysis"]["summary"]
                            self._notify("damage_analysis_done", {"success": True, "agent": "damage_estimator"})
                        else:
                            # Hasar analizi başarısız
                            response_content += "\n\n⚠️ Not: Hasar analizi yapılamadı."
                            self._notify("damage_analysis_done", {"success": False, "agent": "damage_estimator"})
                            
                    except Exception as damage_error:
                        logger.error(f"Hasar analizi hatası: {damage_error}")
                        response_content += f"\n\n⚠️ Hasar analizi hatası: {str(damage_error)}"
                        self._notify("damage_analysis_done", {"success": False, "error": str(damage_error), "agent": "damage_estimator"})
                
                # Final response
                final_response = AIMessage(content=response_content)
                
            # Sub-agent başarısız olduysa
            elif agent_response and not agent_response.get("success"):
                self._notify("generating_response", {"mode": "error"})
                error_msg = agent_response.get("error", "Bilinmeyen hata")
                final_response = AIMessage(
                    content=f"Üzgünüm, bilgi alınırken bir hata oluştu: {error_msg}"
                )
                
            # Direct response (sub-agent kullanılmadıysa)
            else:
                # Gemini ile doğrudan yanıt
                self._notify("generating_response", {"mode": "direct"})
                response = self.llm.invoke(state["messages"])
                final_response = response
            
            # Mesajı state'e ekle
            state["messages"].append(final_response)
            state["current_step"] = "completed"
            self._notify("response_ready", {})
            
            return state
            
        except Exception as e:
            logger.error(f"Yanıt oluşturma hatası: {e}")
            error_msg = AIMessage(content=f"Üzgünüm, bir hata oluştu: {str(e)}")
            state["messages"].append(error_msg)
            state["current_step"] = "error"
            self._notify("response_error", {"error": str(e)})
            return state

    
    
    def direct_response(self, state: AgentState) -> Dict[str, Any]:
        """Gemini ile doğrudan yanıt ver"""
        try:
            self._notify("generating_response", {"mode": "direct"})
            response = self.llm.invoke(state["messages"])
            state["messages"].append(response)
            state["current_step"] = "completed"
            self._notify("response_ready", {})
            
        except Exception as e:
            error_msg = AIMessage(content=f"Üzgünüm, bir hata oluştu: {str(e)}")
            state["messages"].append(error_msg)
            state["current_step"] = "error"
            self._notify("response_error", {"error": str(e)})
        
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
    def run_with_details(self, user_input: str, message_history: list = None, on_progress: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """Run method that returns response with all media (video, map, damage video)."""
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
            "agent_response": None,
            "video_path": None,
            "video_paths": None,
            "map": None,
            "damage_video": None
        }
        
        # Run the graph with progress callback
        prev_cb = self.progress_callback
        try:
            if on_progress:
                self.set_progress_callback(on_progress)
                self._notify("start", {"message_preview": user_input[:80]})
            result = self.graph.invoke(initial_state)
        finally:
            # Temizlik
            if on_progress:
                self._notify("done", {})
            self.set_progress_callback(prev_cb)
        
        # Extract all media from result
        response_text = ""
        map_object = None
        video_path = None
        video_paths = None
        damage_video = None
        damage_stats = None
        damage_summary = None
        
        # Get the last AI message
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                response_text = msg.content
                break
        
        # Check for earthquake map
        if result.get("agent_response") and result["agent_response"].get("map"):
            map_object = result["agent_response"]["map"]
        elif result.get("map"):
            map_object = result["map"]
        
        # Check for video(s)
        if result.get("agent_response"):
            # Tekli video
            if result["agent_response"].get("video_path"):
                video_path = result["agent_response"]["video_path"]
            # Çoklu video
            if result["agent_response"].get("video_paths"):
                video_paths = result["agent_response"]["video_paths"]
        
        # Direct state'ten de kontrol et
        if result.get("video_path"):
            video_path = result["video_path"]
        if result.get("video_paths"):
            video_paths = result["video_paths"]
        
        # Check for damage analysis video
        if result.get("damage_video"):
            damage_video = result["damage_video"]
        # Check for damage stats/summary (for charts)
        if result.get("damage_stats"):
            damage_stats = result["damage_stats"]
        if result.get("damage_summary"):
            damage_summary = result["damage_summary"]
        
        return {
            "response": response_text or "Yanıt oluşturulamadı.",
            "map": map_object,
            "video": video_path,
            "video_paths": video_paths,
            "damage_video": damage_video,
            "damage_stats": damage_stats,
            "damage_summary": damage_summary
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