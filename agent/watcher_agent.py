import os
from typing import Dict, Any, List, Optional, Tuple
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from .state import AgentState
from .tools.video_classifier import VideoClassifier
from .config import VideoConfig, CameraConfig, RECORDINGS_DIR
from .prompts import WatcherAgentPrompts
import logging
import json
import traceback
from datetime import datetime
import sys
import importlib.util

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WatcherAgent:
    """Video gözetleme ve analiz agent'ı - SmolVLM2 kullanır"""
    
    def __init__(self):
        """Initialize watcher agent with SmolVLM2 only"""
        self.name = "Watcher Agent (SmolVLM2)"
        self.description = "Canlı kamera görüntülerinden deprem tespiti yapan uzman agent"
        self.model_loaded = False
        self.video_classifier = None
        self.shake_detector = None
        
        # Video classifier'ı başlat
        try:
            self.video_classifier = VideoClassifier()
            logger.info("VideoClassifier initialized")
            
            # SmolVLM2 Model'i yükle
            try:
                self.video_classifier.load_model()
                self.model_loaded = True
                logger.info("✅ SmolVLM2 model loaded successfully")
            except Exception as model_error:
                logger.error(f"⚠️ Could not load SmolVLM2 model: {model_error}")
                logger.info("Will work in video capture mode only (no analysis)")
                self.model_loaded = False
                
        except Exception as e:
            logger.error(f"❌ Could not initialize VideoClassifier: {e}")
            self.video_classifier = None
        
        # Shake detection'ı initialize et
        self._initialize_shake_detector()
    
    def _initialize_shake_detector(self):
        """Initialize shake detection functionality"""
        try:
            # shake_detection.py dosyasının yolunu bul
            current_dir = os.path.dirname(__file__)
            shake_detection_path = os.path.join(current_dir, "..", "shake_detection.py")
            shake_detection_path = os.path.abspath(shake_detection_path)
            
            if os.path.exists(shake_detection_path):
                # Dinamik import
                spec = importlib.util.spec_from_file_location("shake_detection", shake_detection_path)
                shake_detection = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(shake_detection)
                
                self.shake_detector = shake_detection
                logger.info("✅ Shake detection module loaded successfully")
            else:
                logger.warning(f"⚠️ Shake detection file not found at {shake_detection_path}")
                self.shake_detector = None
                
        except Exception as e:
            logger.error(f"❌ Could not load shake detection: {e}")
            self.shake_detector = None
    
    def _detect_shaking_in_video(self, video_path: str) -> Dict[str, Any]:
        """
        Video dosyasında sarsıntı tespiti yapar
        Returns:
            - shaking_detected: bool
            - total_shaking_duration: float (seconds)
            - shaking_events: List[Tuple[float, float]]
            - analysis_details: str
        """
        if not self.shake_detector:
            return {
                "shaking_detected": False,
                "total_shaking_duration": 0.0,
                "shaking_events": [],
                "analysis_details": "Shake detection module not available",
                "massive_shaking": False
            }
        
        try:
            logger.info(f"Analyzing video for shaking: {video_path}")
            
            # Shake detection parameters (optimized for earthquake detection)
            events, total_frames = self.shake_detector.detect_shaking(
                video_path=video_path,
                resize_width=640,
                threshold=0.8,  # CCTV mode threshold for better sensitivity
                alpha=0.5,      # CCTV mode alpha
                min_duration_sec=0.1,  # CCTV mode min duration
                show=False,
                write_output=False,
                max_frames=None,
                coherence_threshold=0.3,
                motion_consistency_threshold=0.7,
                enable_motion_filtering=True
            )
            
            # Calculate total shaking duration
            total_shaking_duration = sum(end - start for start, end in events)
            
            # Check for massive shaking (longer events or high frequency)
            massive_shaking = False
            if events:
                # Massive shaking criteria:
                # 1. Any single event longer than 2 seconds
                # 2. Total shaking duration > 4 seconds in 10 second clip
                # 3. More than 3 separate shaking events
                max_event_duration = max(end - start for start, end in events)
                if (max_event_duration > 2.0 or 
                    total_shaking_duration > 4.0 or 
                    len(events) > 3):
                    massive_shaking = True
            
            # Determine if shaking is detected based on criteria
            shaking_detected = total_shaking_duration > 4.0  # 4+ seconds in 10s clip
            
            # Create analysis details
            if not events:
                analysis_details = "🟢 Video stable - no significant shaking detected"
            elif massive_shaking:
                analysis_details = f"🔴 MASSIVE SHAKING detected! {len(events)} events, total duration: {total_shaking_duration:.1f}s"
            elif shaking_detected:
                analysis_details = f"🟡 Significant shaking detected: {len(events)} events, total duration: {total_shaking_duration:.1f}s"
            else:
                analysis_details = f"🟢 Minor shaking detected ({total_shaking_duration:.1f}s) - below threshold"
            
            logger.info(f"Shake detection results: detected={shaking_detected}, duration={total_shaking_duration:.1f}s, events={len(events)}")
            
            return {
                "shaking_detected": shaking_detected or massive_shaking,  # Pass to video classification if either condition met
                "total_shaking_duration": total_shaking_duration,
                "shaking_events": events,
                "analysis_details": analysis_details,
                "massive_shaking": massive_shaking
            }
            
        except Exception as e:
            logger.error(f"Shake detection error: {e}")
            return {
                "shaking_detected": False,
                "total_shaking_duration": 0.0,
                "shaking_events": [],
                "analysis_details": f"Shake detection error: {str(e)}",
                "massive_shaking": False
            }
    
    def check_ffmpeg(self) -> bool:
        """FFmpeg'in kurulu olup olmadığını kontrol et"""
        try:
            import subprocess
            result = subprocess.run(["ffmpeg", "-version"], 
                                  capture_output=True, 
                                  text=True, 
                                  timeout=5)
            return result.returncode == 0
        except:
            return False
    
    def analyze_location(self, location_key: str = "taksim", duration: int = VideoConfig.DEFAULT_DURATION) -> Dict[str, Any]:
        """Belirtilen konumdan video al ve analiz et"""
        logger.info(f"WatcherAgent analyzing location: {location_key}")
        if location_key != "demo":
            # FFmpeg kontrolü
            if not self.check_ffmpeg():
                error_msg = "FFmpeg yüklü değil. Video yakalama için FFmpeg gereklidir."
                logger.error(error_msg)
                return {
                    "success": False,
                    "error": error_msg,
                    "analysis": f"❌ {error_msg}\n\nKurulum:\n- Windows: choco install ffmpeg\n- Linux: sudo apt install ffmpeg\n- Mac: brew install ffmpeg"
                }
        
        # Video classifier kontrolü
        if not self.video_classifier:
            error_msg = "Video classifier başlatılamadı"
            logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "analysis": f"❌ {error_msg}"
            }
        
        try:
            # 1. Video yakala
            capture_result = self.video_classifier.capture_live_stream(location_key, duration)
            
            if not capture_result["success"]:
                return {
                    "success": False,
                    "error": capture_result["error"],
                    "analysis": f"❌ Video yakalanamadı: {capture_result['error']}"
                }
            
            video_path = capture_result["video_path"]
            location_name = capture_result["location"]
            timestamp = capture_result["timestamp"]
            
            # 2. SHAKE DETECTION - Initial step before video classification
            logger.info("Step 2: Analyzing video for shaking...")
            shake_results = self._detect_shaking_in_video(video_path)
            
            shaking_detected = shake_results["shaking_detected"]
            shake_analysis = shake_results["analysis_details"]
            massive_shaking = shake_results["massive_shaking"]
            
            # 3. Decision: Proceed to video classification only if shaking detected
            should_classify = shaking_detected or massive_shaking
            
            if should_classify:
                logger.info("🚨 Shaking detected - proceeding to video classification")
                
                # 4. Model yüklüyse analiz yap
                if self.model_loaded:
                    try:
                        logger.info("Analyzing video with SmolVLM2...")
                        classification = self.video_classifier.classify_video(video_path)
                        
                        # Deprem tespiti
                        is_earthquake = any(word in classification.upper() for word in ["YES", "EVET", "EARTHQUAKE", "DEPREM"])
                        
                        analysis = self._format_analysis_with_shake_and_model(
                            location_name,
                            timestamp,
                            shake_analysis,
                            classification,
                            is_earthquake,
                            massive_shaking
                        )
                        
                    except Exception as analysis_error:
                        logger.error(f"Video analysis error: {analysis_error}")
                        # Analiz hatası durumunda sadece shake detection ile video bilgisi
                        analysis = self._format_analysis_with_shake_only(
                            location_name,
                            timestamp,
                            shake_analysis,
                            f"Video classification error: {str(analysis_error)}",
                            massive_shaking
                        )
                        is_earthquake = False
                else:
                    # Model yüklü değilse sadece shake detection bilgisi
                    analysis = self._format_analysis_with_shake_only(
                        location_name,
                        timestamp,
                        shake_analysis,
                        "SmolVLM2 model not available - classification skipped",
                        massive_shaking
                    )
                    is_earthquake = False
            else:
                # Shaking detected değilse classification'a geçme, sadece shake sonuçlarını göster
                logger.info("✅ No significant shaking detected - skipping video classification")
                analysis = self._format_analysis_with_shake_only(
                    location_name,
                    timestamp,
                    shake_analysis,
                    "No significant shaking - video classification skipped",
                    massive_shaking
                )
                is_earthquake = False
            
            return {
                "success": True,
                "location": location_name,
                "timestamp": timestamp,
                "video_path": video_path,
                "earthquake_detected": is_earthquake,
                "shaking_detected": shaking_detected,
                "massive_shaking": massive_shaking,
                "shake_analysis": shake_analysis,
                "analysis": analysis
            }
            
        except Exception as e:
            error_msg = f"Genel hata: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            return {
                "success": False,
                "error": error_msg,
                "analysis": f"❌ {error_msg}"
            }
    
    def _format_analysis_with_shake_and_model(self, location: str, timestamp: str, shake_analysis: str, 
                                             classification: str, is_earthquake: bool, massive_shaking: bool) -> str:
        """Format analysis with both shake detection and model classification"""
        
        # Alert seviyesi - shake detection ve model sonuçlarını birleştir
        if massive_shaking:
            alert_emoji = "🚨🚨"
            alert_text = "MASSIVE SHAKING + MODEL ANALYSIS"
        elif is_earthquake and shake_analysis:
            alert_emoji = "🚨"
            alert_text = "EARTHQUAKE INDICATORS DETECTED"
        elif shake_analysis and "detected" in shake_analysis.lower():
            alert_emoji = "⚠️"
            alert_text = "SHAKING DETECTED - MODEL VERIFICATION"
        else:
            alert_emoji = "✅"
            alert_text = "STABLE VIDEO - NO ANOMALIES"
        
        recommendations = WatcherAgentPrompts.EMERGENCY_RECOMMENDATIONS if (is_earthquake or massive_shaking) else WatcherAgentPrompts.NORMAL_RECOMMENDATIONS
        
        return f"""
{alert_emoji} **{alert_text}**

### 📍 Location Analysis:
- **Location:** {location}
- **Timestamp:** {timestamp}

### 🔍 Shake Detection Results:
{shake_analysis}

### 🤖 AI Visual Analysis:
{classification}

### 📊 Final Assessment:
{'🚨 **EARTHQUAKE SITUATION DETECTED**' if (is_earthquake or massive_shaking) else '✅ **NORMAL CONDITIONS**'}

{recommendations}
"""

    def _format_analysis_with_shake_only(self, location: str, timestamp: str, shake_analysis: str, 
                                        reason: str, massive_shaking: bool) -> str:
        """Format analysis with only shake detection (no model classification)"""
        
        if massive_shaking:
            alert_emoji = "🚨🚨"
            alert_text = "MASSIVE SHAKING DETECTED"
        elif "detected" in shake_analysis.lower() and "significant" in shake_analysis.lower():
            alert_emoji = "⚠️"
            alert_text = "SHAKING DETECTED"
        else:
            alert_emoji = "✅"
            alert_text = "STABLE VIDEO"
        
        recommendations = WatcherAgentPrompts.EMERGENCY_RECOMMENDATIONS if massive_shaking else WatcherAgentPrompts.NORMAL_RECOMMENDATIONS
        
        return f"""
{alert_emoji} **{alert_text}**

### 📍 Location Analysis:
- **Location:** {location}
- **Timestamp:** {timestamp}

### 🔍 Shake Detection Results:
{shake_analysis}

### 🤖 AI Analysis Status:
{reason}

### 📊 Assessment:
{'🚨 **IMMEDIATE ATTENTION REQUIRED**' if massive_shaking else '✅ **MONITORING CONTINUES**'}

{recommendations}
"""

    def _get_recommendations(self, is_earthquake: bool) -> str:
        """Duruma göre öneriler"""
        if is_earthquake:
            return """
    ### ⚠️ **Acil Öneriler:**
    1. 📞 Yetkili birimlere derhal bildirim yapın
    2. 🚨 Bölgedeki insanları uyarın
    3. 🏃 Güvenli alanlara yönlendirin
    4. 📊 Artçı sarsıntılara karşı tedbir alın
    5. 📹 Video kaydını yetkililere iletin
    """
        else:
            return """
    ### ✅ **Durum Değerlendirmesi:**
    - Görüntülerde herhangi bir anormallik tespit edilmedi
    - Deprem veya hasar belirtisi görülmüyor
    - Rutin takibe devam edilebilir
    """

    def _format_analysis_without_model(self, location: str, timestamp: str, reason: str) -> str:
        """Model olmadan sadece video bilgisi"""
        return WatcherAgentPrompts.ANALYSIS_WITHOUT_MODEL_TEMPLATE.format(
            location=location,
            timestamp=timestamp,
            reason=reason
        )
    
    def _get_recommendations(self, is_earthquake: bool) -> str:
        """Duruma göre öneriler"""
        if is_earthquake:
            return WatcherAgentPrompts.EMERGENCY_RECOMMENDATIONS
        else:
            return WatcherAgentPrompts.NORMAL_RECOMMENDATIONS
    

    
    def analyze_multiple_locations(self, locations: List[str]) -> Dict[str, Any]:
        """Birden fazla konumu analiz et - Geliştirilmiş versiyon"""
        logger.info(f"Analyzing {len(locations)} locations: {locations}")
        
        results = []
        earthquake_detected_any = False
        
        # Her konum için analiz
        for idx, location in enumerate(locations):
            logger.info(f"[{idx+1}/{len(locations)}] Analyzing: {location}")
            
            # Progress bilgisi için
            try:
                result = self.analyze_location(location)
                results.append(result)
                
                if result.get("earthquake_detected", False) or result.get("massive_shaking", False):
                    earthquake_detected_any = True
                    if result.get("massive_shaking", False):
                        logger.warning(f"🚨🚨 MASSIVE SHAKING detected at {location}!")
                    else:
                        logger.warning(f"⚠️ Earthquake detected at {location}!")
                    
            except Exception as e:
                logger.error(f"Failed to analyze {location}: {e}")
                results.append({
                    "success": False,
                    "location": CameraConfig.CAMERA_STREAMS.get(location, {}).get("name", location),
                    "error": str(e)
                })
        
        # Özet rapor oluştur
        summary = self._create_detailed_summary(results, locations, earthquake_detected_any)
        
        return {
            "success": True,
            "results": results,
            "summary": summary,
            "earthquake_detected": earthquake_detected_any,
            "total_locations": len(locations),
            "successful_analyses": sum(1 for r in results if r.get("success", False))
        }
    def _create_detailed_summary(self, results: List[Dict], requested_locations: List[str], earthquake_detected: bool) -> str:
        """Detaylı özet rapor - İstenen konumları belirterek"""
        
        location_names = [CameraConfig.CAMERA_STREAMS.get(loc, {}).get("name", loc) 
                        for loc in requested_locations]
        
        total = len(results)
        successful = sum(1 for r in results if r["success"])
        failed = total - successful
        earthquakes = sum(1 for r in results if r.get("earthquake_detected", False))
        massive_shakings = sum(1 for r in results if r.get("massive_shaking", False))
        shakings = sum(1 for r in results if r.get("shaking_detected", False))
        
        # Başlık
        if len(location_names) == 2:
            title = f"{location_names[0]} ve {location_names[1]} Kamera Analizi"
        elif len(location_names) == 3:
            title = f"{', '.join(location_names[:-1])} ve {location_names[-1]} Kamera Analizi"
        else:
            title = f"{len(location_names)} Konum Kamera Analizi"
        
        if massive_shakings > 0:
            header = f"🚨🚨 **{massive_shakings} Konumda Massive Shaking Tespit Edildi!** 🚨🚨"
            alert_level = "KRİTİK"
        elif earthquake_detected:
            header = f"🚨 **{earthquakes} Konumda Deprem Belirtisi Tespit Edildi!** 🚨"
            alert_level = "KRİTİK"
        elif shakings > 0:
            header = f"⚠️ **{shakings} Konumda Sarsıntı Tespit Edildi**"
            alert_level = "DİKKAT"
        else:
            header = "✅ **Tüm Konumlar Güvenli**"
            alert_level = "NORMAL"
        
        report = f"""
    ## 📊 {title}

    {header}

    ### 📈 Analiz Özeti:
    - **İstenen Konumlar:** {', '.join(location_names)}
    - **Başarılı Analiz:** {successful}/{total}
    - **Deprem Tespiti:** {earthquakes} konum
    - **Massive Shaking:** {massive_shakings} konum
    - **Sarsıntı Tespiti:** {shakings} konum
    - **Durum:** {alert_level}

    ### 📍 Konum Bazlı Sonuçlar:
    """
        
        for idx, result in enumerate(results, 1):
            loc_name = result.get('location', requested_locations[idx-1] if idx-1 < len(requested_locations) else 'Bilinmeyen')
            
            if result["success"]:
                if result.get("massive_shaking"):
                    icon = "🚨🚨"
                    status = "**MASSIVE SHAKING**"
                    color = "🔴"
                elif result.get("earthquake_detected"):
                    icon = "🚨"
                    status = "**DEPREM BELİRTİSİ VAR**"
                    color = "🔴"
                elif result.get("shaking_detected"):
                    icon = "⚠️"
                    status = "**SARSINTI TESPİT EDİLDİ**"
                    color = "🟡"
                else:
                    icon = "✅"
                    status = "Normal"
                    color = "🟢"
                
                # Shake analysis detayını ekle
                shake_info = ""
                if result.get("shake_analysis"):
                    shake_info = f"\n    - Sarsıntı Analizi: {result['shake_analysis']}"
                
                report += f"""
    {color} **{idx}. {loc_name}** {icon}
    - Durum: {status}
    - Zaman: {result.get('timestamp', 'N/A')}
    - Video: ✅ 10 saniye kaydedildi{shake_info}
    - Analiz: Tamamlandı
    """
            else:
                report += f"""
    ⚫ **{idx}. {loc_name}** ❌
    - Durum: Analiz başarısız
    - Hata: {result.get('error', 'Bilinmeyen hata')}
    """
        
        # Öneriler
        if massive_shakings > 0:
            report += """
    ### 🚨🚨 **MASSIVE SHAKING - ACİL MÜDAHALE:**
    1. 📞 Acil servisleri derhal arayın (112)
    2. 🚨 Bölgeyi derhal boşaltın
    3. 🏃 İnsanları güvenli alanlara yönlendirin
    4. 📹 Tüm video kayıtları yetkililere iletilmeli
    5. 🔄 SÜREKLI İZLEME GEREKLİ
    """
        elif earthquake_detected:
            report += """
    ### ⚠️ **ACİL MÜDAHALE GEREKLİ:**
    1. 🚨 Deprem tespit edilen konumlar için acil inceleme
    2. 📹 Video kayıtları yetkililere iletilmeli
    3. 🔄 5 dakika içinde tekrar kontrol
    """
        elif shakings > 0:
            report += """
    ### ⚠️ **DİKKAT GEREKLİ:**
    1. 🔍 Sarsıntı tespit edilen konumları yakın takip edin
    2. 📹 Video kayıtları saklanmalı
    3. 🔄 10 dakika içinde tekrar kontrol
    """
        else:
            report += """
    ### ✅ **Sonuç:**
    İncelenen konumlarda herhangi bir anormallik tespit edilmemiştir.
    Rutin takibe devam edilebilir.
    """
        
        report += f"""
    ---
    _Analiz Zamanı: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}_
    _Model: SmolVLM2-500M Video_
    """
        
        return report
    
    def process_request_with_cameras(self, query: str, selected_cameras: List[str]) -> Dict[str, Any]:
        """Gemini tarafından seçilen kameralarla isteği işle"""
        logger.info(f"WatcherAgent processing with selected cameras: {selected_cameras}")
        
        try:
            # Eğer demo varsa önce onu kontrol et
            if "demo" in selected_cameras:
                logger.info("Demo mode requested via camera selection")
                result = self.analyze_location("demo")
                
                if result["success"]:
                    demo_response = self._format_demo_analysis(
                        result.get("timestamp", ""),
                        result.get("classification", ""),
                        result.get("earthquake_detected", False),
                        result.get("file_size", "N/A")
                    )
                    
                    return {
                        "success": True,
                        "agent_name": self.name,
                        "response": demo_response,
                        "video_path": result.get("video_path"),
                        "earthquake_detected": result.get("earthquake_detected", False),
                        "is_demo": True
                    }
                else:
                    return {
                        "success": False,
                        "agent_name": self.name,
                        "response": result.get("analysis", "Demo video işlenemedi"),
                        "error": result.get("error")
                    }
            
            # Birden fazla kamera varsa çoklu analiz
            if len(selected_cameras) > 1:
                logger.info(f"Multiple cameras analysis: {selected_cameras}")
                result = self.analyze_multiple_locations(selected_cameras)
                
                # Videoları hazırla
                all_videos = self._prepare_video_list(result.get("results", []))
                
                return {
                    "success": result["success"],
                    "agent_name": self.name,
                    "response": result["summary"],
                    "video_paths": all_videos if len(all_videos) > 1 else None,
                    "video_path": all_videos[0]["path"] if len(all_videos) == 1 else None,
                    "earthquake_detected": result.get("earthquake_detected", False)
                }
            
            # Tek kamera
            elif len(selected_cameras) == 1:
                location = selected_cameras[0]
                logger.info(f"Single camera analysis: {location}")
                
                result = self.analyze_location(location)
                
                return {
                    "success": result["success"],
                    "agent_name": self.name,
                    "response": result["analysis"],
                    "video_path": result.get("video_path"),
                    "earthquake_detected": result.get("earthquake_detected", False)
                }
            
            # Hiç kamera seçilmemişse fallback
            else:
                logger.warning("No cameras selected, falling back to default")
                return self.process_request(query)
                
        except Exception as e:
            error_msg = f"Camera-based process error: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            return {
                "success": False,
                "agent_name": self.name,
                "error": error_msg,
                "response": f"❌ Kamera analizi başarısız: {error_msg}"
            }
    
    def process_request(self, query: str) -> Dict[str, Any]:
        """Gelen isteği işle - Fallback metod (Gemini kamera seçimi başarısız olursa)"""
        logger.info(f"WatcherAgent fallback processing: {query}")
        
        try:
            query_lower = query.lower()
            
            # Demo kontrolü
            if "demo" in query_lower or "test" in query_lower or "örnek" in query_lower:
                logger.info("Demo mode requested")
                result = self.analyze_location("demo")
                
                if result["success"]:
                    demo_response = self._format_demo_analysis(
                        result.get("timestamp", ""),
                        result.get("classification", ""),
                        result.get("earthquake_detected", False),
                        result.get("file_size", "N/A")
                    )
                    
                    return {
                        "success": True,
                        "agent_name": self.name,
                        "response": demo_response,
                        "video_path": result.get("video_path"),
                        "earthquake_detected": result.get("earthquake_detected", False),
                        "is_demo": True
                    }
                else:
                    return {
                        "success": False,
                        "agent_name": self.name,
                        "response": result.get("analysis", "Demo video işlenemedi"),
                        "error": result.get("error")
                    }
            
            # Varsayılan olarak Taksim kamerasını kullan (fallback)
            logger.info("Using default location: taksim (Gemini selection failed)")
            location = "taksim"
            
            result = self.analyze_location(location)
            
            return {
                "success": result["success"],
                "agent_name": self.name,
                "response": result["analysis"],
                "video_path": result.get("video_path"),
                "earthquake_detected": result.get("earthquake_detected", False)
            }
            
        except Exception as e:
            error_msg = f"Fallback process error: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            return {
                "success": False,
                "agent_name": self.name,
                "error": error_msg,
                "response": f"❌ İstek işlenemedi: {error_msg}"
            }
            
    def _format_demo_analysis(self, timestamp: str, classification: str, is_earthquake: bool, file_size: str) -> str:
        """Demo analizi için özel format"""
        status = "🚨 Deprem belirtisi" if is_earthquake else "✅ Normal"
        summary = classification.strip() if classification else ""
        line = f"🎬 Demo Analizi: {status}"
        if summary:
            line += f" — {summary}"
        return line
    def _prepare_video_list(self, results: List[Dict]) -> List[Dict]:
        """Video listesini hazırla"""
        videos = []
        for res in results:
            if res.get("success") and res.get("video_path"):
                videos.append({
                    "path": res["video_path"],
                    "location": res["location"],
                    "timestamp": res.get("timestamp", ""),
                    "earthquake": res.get("earthquake_detected", False)
                })
        return videos
    def get_capabilities(self) -> List[str]:
        """Agent yeteneklerini döndür"""
        capabilities = [
            "Canlı kamera görüntülerini kaydetme",
            "10 saniyelik video kaydı",
            "Watermark ekleme (HIZIR AI)",
            f"{len(CameraConfig.CAMERA_STREAMS)} farklı konum",
            "Çoklu konum analizi"
        ]
        
        # Shake detection capabilities
        if self.shake_detector:
            capabilities.extend([
                "🔍 Otomatik sarsıntı tespiti",
                "📊 Massive shaking algılama",
                "⏱️ 4+ saniye sarsıntı eşik kontrolü",
                "🎯 Motion coherence analizi"
            ])
        else:
            capabilities.append("⚠️ Shake detection yüklü değil")
        
        if self.model_loaded:
            capabilities.extend([
                "SmolVLM2 ile deprem tespiti",
                "Video üzerinde sarsıntı analizi",
                "Hasar tespiti",
                "Otomatik görüntü analizi"
            ])
        else:
            capabilities.append("⚠️ SmolVLM2 yüklü değil - sadece kayıt modu")
        
        return capabilities