import os
from typing import Dict, Any, List, Optional
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from .tools.damage_detector import DamageDetector
from .config import ModelConfig, DamageConfig, VideoConfig
from .prompts import DamageAgentPrompts
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DamageEstimatorAgent:
    """Hasar tespit ve değerlendirme agent'ı - YOLO11 + Phi4"""
    
    def __init__(self):
        """Initialize damage estimator agent"""
        self.name = "Damage Estimator Agent (YOLO11 + Phi4)"
        self.description = "Deprem sonrası bina hasar tespiti ve analizi"
        
        # YOLO11 detector
        self.detector = DamageDetector(model_path=ModelConfig.YOLO_MODEL_PATH)
        self.model_loaded = False
        
        # Load YOLO model
        try:
            self.model_loaded = self.detector.load_model()
            if self.model_loaded:
                logger.info("✅ YOLO11 damage detection model loaded")
            else:
                logger.warning("⚠️ YOLO11 model could not be loaded")
        except Exception as e:
            logger.error(f"❌ Failed to initialize damage detector: {e}")
            self.model_loaded = False
        
        # Phi4 for report generation
        try:
            self.llm = OllamaLLM(
                model=ModelConfig.PHI4_MODEL,
                base_url=ModelConfig.PHI4_BASE_URL,
                temperature=ModelConfig.PHI4_TEMPERATURE,
                num_predict=ModelConfig.PHI4_NUM_PREDICT
            )
            self.llm_available = True
            logger.info("✅ Phi4 available for report generation")
        except Exception as e:
            self.llm_available = False
            logger.warning(f"⚠️ Phi4 not available: {e}")
    
    def analyze_earthquake_damage(self, video_path: str) -> Dict[str, Any]:
        """Analyze earthquake damage from video"""
        logger.info(f"Starting damage analysis for: {video_path}")
        
        if not self.model_loaded:
            return {
                "success": False,
                "error": "YOLO11 model not loaded",
                "report": "Hasar tespit modeli yüklü değil. best.pt dosyasını kontrol edin."
            }
        
        if not os.path.exists(video_path):
            return {
                "success": False,
                "error": "Video file not found",
                "report": "Video dosyası bulunamadı."
            }
        
        try:
            # YOLO11 ile hasar tespiti
            logger.info("Running YOLO11 damage detection...")
            detection_result = self.detector.analyze_video(video_path, sample_rate=VideoConfig.SAMPLE_RATE)
            
            if not detection_result["success"]:
                return {
                    "success": False,
                    "error": detection_result.get("error", "Detection failed"),
                    "report": "Hasar tespiti başarısız oldu."
                }
            
            # Analiz sonuçları
            analysis = detection_result["analysis"]
            statistics = detection_result["statistics"]
            
            # Phi4 ile rapor oluştur
            if self.llm_available:
                report = self.generate_damage_report(analysis, statistics)
            else:
                report = self.generate_simple_report(analysis, statistics)
            
            return {
                "success": True,
                "statistics": statistics,
                "analysis": analysis,
                "report": report,
                "output_video": detection_result.get("output_video"),
                "risk_level": analysis["risk_level"],
                "total_buildings": analysis["summary"]["total_buildings"],
                "damaged_buildings": analysis["summary"]["collapsed"] + analysis["summary"]["partial_damage"]
            }
            
        except Exception as e:
            logger.error(f"Damage analysis error: {e}")
            return {
                "success": False,
                "error": str(e),
                "report": f"Analiz hatası: {str(e)}"
            }
    
    def generate_damage_report(self, analysis: Dict, statistics: Dict) -> str:
        """Generate detailed damage report using Phi4"""
        if not self.llm_available:
            return self.generate_simple_report(analysis, statistics)
        
        try:
            # Phi4 için prompt hazırla
            prompt = DamageAgentPrompts.DAMAGE_ANALYSIS_PROMPT.format(
                total_buildings=analysis['summary']['total_buildings'],
                collapsed=analysis['summary']['collapsed'],
                partial_damage=analysis['summary']['partial_damage'],
                no_damage=analysis['summary']['no_damage']
            )

            # Phi4'ten rapor al (yalnızca model cevabını döndür)
            response = self.llm.invoke(prompt)
            return str(response)
            
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return self.generate_simple_report(analysis, statistics)
    
    def generate_simple_report(self, analysis: Dict, statistics: Dict) -> str:
        """Generate simple report without LLM"""
        total = analysis['summary']['total_buildings']
        collapsed = analysis['summary']['collapsed']
        partial = analysis['summary']['partial_damage']
        safe = analysis['summary']['no_damage']
        # Minimal fallback: sadece temel sayılar
        return f"Toplam Bina: {total} | Yıkık: {collapsed} | Kısmi Hasar: {partial} | Hasarsız: {safe}"
    

    
    def process_request(self, video_path: str) -> Dict[str, Any]:
        """Process damage assessment request"""
        logger.info(f"DamageEstimator processing video: {video_path}")
        
        result = self.analyze_earthquake_damage(video_path)
        
        return {
            "success": result["success"],
            "agent_name": self.name,
            "response": result["report"],
            "analysis": result.get("analysis"),
            "statistics": result.get("statistics"),
            "risk_level": result.get("risk_level"),
            "output_video": result.get("output_video"),
            "damaged_buildings": result.get("damaged_buildings", 0),
            "total_buildings": result.get("total_buildings", 0)
        }
    
    def get_capabilities(self) -> List[str]:
        """Return agent capabilities"""
        return [
            "YOLO11 ile bina hasar tespiti",
            "Yıkık bina tespiti (Global Collapse)",
            "Kısmi hasar tespiti (Partial Collapse)",
            "Hasarsız bina tespiti (Non-Collapse)",
            "Object tracking ile tekrar sayımı önleme",
            "Risk seviyesi belirleme",
            "Phi4 ile detaylı rapor oluşturma",
            "Acil durum önerileri"
        ]