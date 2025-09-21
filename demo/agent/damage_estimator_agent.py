import os
from typing import Dict, Any, List, Optional
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from .tools.damage_detector import DamageDetector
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
        self.detector = DamageDetector(model_path="best.pt")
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
                model="phi4-mini:latest",
                base_url="http://localhost:11434",
                temperature=0.3,
                num_predict=1024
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
            detection_result = self.detector.analyze_video(video_path, sample_rate=5)
            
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
            prompt = f"""Sen bir deprem hasar uzmanısın. Aşağıdaki hasar tespit verilerini analiz et ve Türkçe rapor oluştur.

HASAR TESPİT VERİLERİ:
- Toplam Bina: {analysis['summary']['total_buildings']}
- Tamamen Yıkılmış: {analysis['summary']['collapsed']}
- Kısmi Hasar: {analysis['summary']['partial_damage']}
- Hasarsız: {analysis['summary']['no_damage']}
- Risk Seviyesi: {analysis['risk_level']}
- Risk Yüzdesi: {analysis['summary']['risk_percentage']:.1f}%

DETAYLI BİLGİ:
- Kritik binalar: {len(analysis['critical_buildings'])}
- Orta hasarlı binalar: {len(analysis['moderate_buildings'])}
- Güvenli binalar: {len(analysis['safe_buildings'])}

Lütfen:
1. Genel durumu özetle
2. Risk seviyesini değerlendir
3. Acil müdahale önerileri sun
4. Tahliye gerekliliğini belirt

RAPOR:"""

            # Phi4'ten rapor al
            response = self.llm.invoke(prompt)
            
            # Format report
            formatted_report = f"""
## 🏢 Bina Hasar Analiz Raporu

### 📊 Tespit Özeti:
{response}

### 📈 İstatistikler:
- **Toplam Bina Sayısı:** {analysis['summary']['total_buildings']}
- **Yıkık Binalar:** {analysis['summary']['collapsed']} ({analysis['summary']['collapsed']/max(analysis['summary']['total_buildings'],1)*100:.1f}%)
- **Kısmi Hasarlı:** {analysis['summary']['partial_damage']} ({analysis['summary']['partial_damage']/max(analysis['summary']['total_buildings'],1)*100:.1f}%)
- **Hasarsız:** {analysis['summary']['no_damage']} ({analysis['summary']['no_damage']/max(analysis['summary']['total_buildings'],1)*100:.1f}%)

### 🚨 Risk Değerlendirmesi:
**Risk Seviyesi: {self._get_risk_level_text(analysis['risk_level'])}**
**Risk Skoru: {analysis['summary']['risk_percentage']:.1f}/100**

{self._get_emergency_recommendations(analysis['risk_level'])}

---
_Analiz: YOLO11 + Phi4 | HIZIR AI Damage Estimator_
"""
            return formatted_report
            
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return self.generate_simple_report(analysis, statistics)
    
    def generate_simple_report(self, analysis: Dict, statistics: Dict) -> str:
        """Generate simple report without LLM"""
        risk_text = self._get_risk_level_text(analysis['risk_level'])
        
        report = f"""
## 🏢 Bina Hasar Analiz Raporu

### 🚨 {risk_text}

### 📊 Tespit Edilen Binalar:
- **Toplam:** {analysis['summary']['total_buildings']} bina tespit edildi
- **🔴 Tamamen Yıkık:** {analysis['summary']['collapsed']} bina
- **🟠 Kısmi Hasar:** {analysis['summary']['partial_damage']} bina
- **🟢 Hasarsız:** {analysis['summary']['no_damage']} bina

### 📈 Hasar Oranları:
- **Kritik Hasar:** %{analysis['summary']['collapsed']/max(analysis['summary']['total_buildings'],1)*100:.1f}
- **Kısmi Hasar:** %{analysis['summary']['partial_damage']/max(analysis['summary']['total_buildings'],1)*100:.1f}
- **Hasarsız:** %{analysis['summary']['no_damage']/max(analysis['summary']['total_buildings'],1)*100:.1f}
- **Toplam Risk:** %{analysis['summary']['risk_percentage']:.1f}

{self._get_emergency_recommendations(analysis['risk_level'])}

### 🔍 Detaylı Bulgular:
"""
        
        # Kritik binalar
        if analysis['critical_buildings']:
            report += "\n**Yıkık Binalar:**\n"
            for i, building in enumerate(analysis['critical_buildings'][:5], 1):
                report += f"- Bina #{building['id']}: Güven skoru %{building['max_confidence']*100:.1f}\n"
        
        # Hasarlı binalar
        if analysis['moderate_buildings']:
            report += "\n**Kısmi Hasarlı Binalar:**\n"
            for i, building in enumerate(analysis['moderate_buildings'][:5], 1):
                report += f"- Bina #{building['id']}: Güven skoru %{building['max_confidence']*100:.1f}\n"
        
        report += """
---
_Analiz: YOLO11 Hasar Tespit Modeli | HIZIR AI_
"""
        return report
    
    def _get_risk_level_text(self, risk_level: str) -> str:
        """Get risk level text in Turkish"""
        levels = {
            "CRITICAL": "🔴 KRİTİK RİSK - ACİL TAHLİYE GEREKLİ",
            "HIGH": "🟠 YÜKSEK RİSK - ACİL MÜDAHALE GEREKLİ",
            "MODERATE": "🟡 ORTA RİSK - DİKKATLİ DEĞERLENDİRME",
            "LOW": "🟢 DÜŞÜK RİSK - HASAR MİNİMAL"
        }
        return levels.get(risk_level, "BELİRSİZ RİSK")
    
    def _get_emergency_recommendations(self, risk_level: str) -> str:
        """Get emergency recommendations based on risk level"""
        if risk_level == "CRITICAL":
            return """
### ⚠️ ACİL EYLEM GEREKLİ:
1. **🚨 DERHAL TAHLİYE BAŞLATIN**
2. **🚑 Acil sağlık ekiplerini çağırın**
3. **🚧 Bölgeyi güvenlik şeridi ile kapatın**
4. **📞 AFAD ve itfaiyeyi bilgilendirin**
5. **🏃 Enkaz altında kalma riski - Arama kurtarma ekibi çağırın**
"""
        elif risk_level == "HIGH":
            return """
### ⚠️ YÜKSEK RİSK ÖNLEMLERİ:
1. **🚶 Hasarlı binaları boşaltın**
2. **🔍 Yapı denetim uzmanı çağırın**
3. **🚧 Hasarlı bölgelere girişi engelleyin**
4. **📋 Hasar tespit raporu hazırlayın**
"""
        elif risk_level == "MODERATE":
            return """
### ⚠️ ORTA RİSK ÖNLEMLERİ:
1. **👁️ Hasarlı binaları yakından izleyin**
2. **📝 Detaylı inceleme planlayın**
3. **⚠️ Vatandaşları uyarın**
"""
        else:
            return """
### ✅ DURUM DEĞERLENDİRMESİ:
- Minimal hasar tespit edildi
- Rutin kontrollere devam edin
- Artçı sarsıntılara karşı dikkatli olun
"""
    
    def process_request(self, video_path: str) -> Dict[str, Any]:
        """Process damage assessment request"""
        logger.info(f"DamageEstimator processing video: {video_path}")
        
        result = self.analyze_earthquake_damage(video_path)
        
        return {
            "success": result["success"],
            "agent_name": self.name,
            "response": result["report"],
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