import os
from typing import Dict, Any, List, Optional
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from .state import AgentState
from .tools.video_classifier import VideoClassifier
import logging
import json
import traceback
from datetime import datetime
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
    
    def analyze_location(self, location_key: str = "taksim", duration: int = 10) -> Dict[str, Any]:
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
            
            # 2. Model yüklüyse analiz yap
            if self.model_loaded:
                try:
                    logger.info("Analyzing video with SmolVLM2...")
                    classification = self.video_classifier.classify_video(video_path)
                    
                    # Deprem tespiti
                    is_earthquake = any(word in classification.upper() for word in ["YES", "EVET", "EARTHQUAKE", "DEPREM"])
                    
                    analysis = self._format_analysis_with_model(
                        location_name,
                        timestamp,
                        classification,
                        is_earthquake
                    )
                    
                except Exception as analysis_error:
                    logger.error(f"Video analysis error: {analysis_error}")
                    # Analiz hatası durumunda sadece video bilgisi
                    analysis = self._format_analysis_without_model(
                        location_name,
                        timestamp,
                        f"Analiz hatası: {str(analysis_error)}"
                    )
                    is_earthquake = False
            else:
                # Model yüklü değilse sadece video bilgisi
                analysis = self._format_analysis_without_model(
                    location_name,
                    timestamp,
                    "SmolVLM2 modeli yüklü değil"
                )
                is_earthquake = False
            
            return {
                "success": True,
                "location": location_name,
                "timestamp": timestamp,
                "video_path": video_path,
                "earthquake_detected": is_earthquake,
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
    
    def _format_analysis_with_model(self, location: str, timestamp: str, classification: str, is_earthquake: bool) -> str:
        """Model analizi ile sonucu formatla"""
        
        # Analiz sonucunu temizle ve formatla
        if "Model yüklü değil" in classification:
            return self._format_analysis_without_model(location, timestamp, "SmolVLM2 modeli yüklü değil")
        
        if "Analiz hatası" in classification:
            return self._format_analysis_without_model(location, timestamp, classification)
        
        # Alert seviyesi
        if is_earthquake:
            alert_emoji = "🚨"
            alert_text = "DEPREM BELİRTİSİ TESPİT EDİLDİ!"
            alert_color = "red"
        else:
            alert_emoji = "✅"
            alert_text = "Normal Durum - Deprem Belirtisi Yok"
            alert_color = "green"
        
        return f"""
    ## 🎥 Canlı Kamera Analizi Sonucu

    ### {alert_emoji} **{alert_text}**

    **📍 Konum:** {location}
    **🕐 Zaman:** {timestamp}
    **⏱️ Kayıt Süresi:** 10 saniye
    **🤖 Analiz Modeli:** SmolVLM2-500M

    ### 📊 Analiz Detayı:
    > {classification}

    {self._get_recommendations(is_earthquake)}

    ---
    _Video kaydedildi ve SmolVLM2 modeli ile analiz edildi._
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
        return f"""
    ## 🎥 Kamera Kaydı Tamamlandı

    **📍 Konum:** {location}
    **🕐 Zaman:** {timestamp}
    **⏱️ Kayıt Süresi:** 10 saniye
    **📹 Durum:** ✅ Video başarıyla kaydedildi

    ### ℹ️ Bilgi:
    {reason}

    Video manuel inceleme için kaydedildi.
    İndirmek için aşağıdaki butonu kullanabilirsiniz.

    ---
    _HIZIR AI Video Kayıt Sistemi_
    """
    

    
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
                
                if result.get("earthquake_detected", False):
                    earthquake_detected_any = True
                    logger.warning(f"⚠️ Earthquake detected at {location}!")
                    
            except Exception as e:
                logger.error(f"Failed to analyze {location}: {e}")
                results.append({
                    "success": False,
                    "location": self.video_classifier.CAMERA_STREAMS.get(location, {}).get("name", location),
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
        
        location_names = [self.video_classifier.CAMERA_STREAMS.get(loc, {}).get("name", loc) 
                        for loc in requested_locations]
        
        total = len(results)
        successful = sum(1 for r in results if r["success"])
        failed = total - successful
        earthquakes = sum(1 for r in results if r.get("earthquake_detected", False))
        
        # Başlık
        if len(location_names) == 2:
            title = f"{location_names[0]} ve {location_names[1]} Kamera Analizi"
        elif len(location_names) == 3:
            title = f"{', '.join(location_names[:-1])} ve {location_names[-1]} Kamera Analizi"
        else:
            title = f"{len(location_names)} Konum Kamera Analizi"
        
        if earthquake_detected:
            header = f"🚨 **{earthquakes} Konumda Deprem Belirtisi Tespit Edildi!** 🚨"
            alert_level = "KRİTİK"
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
    - **Durum:** {alert_level}

    ### 📍 Konum Bazlı Sonuçlar:
    """
        
        for idx, result in enumerate(results, 1):
            loc_name = result.get('location', requested_locations[idx-1] if idx-1 < len(requested_locations) else 'Bilinmeyen')
            
            if result["success"]:
                if result.get("earthquake_detected"):
                    icon = "🚨"
                    status = "**DEPREM BELİRTİSİ VAR**"
                    color = "🔴"
                else:
                    icon = "✅"
                    status = "Normal"
                    color = "🟢"
                
                report += f"""
    {color} **{idx}. {loc_name}** {icon}
    - Durum: {status}
    - Zaman: {result.get('timestamp', 'N/A')}
    - Video: ✅ 10 saniye kaydedildi
    - Analiz: Tamamlandı
    """
            else:
                report += f"""
    ⚫ **{idx}. {loc_name}** ❌
    - Durum: Analiz başarısız
    - Hata: {result.get('error', 'Bilinmeyen hata')}
    """
        
        # Öneriler
        if earthquake_detected:
            report += """
    ### ⚠️ **ACİL MÜDAHALE GEREKLİ:**
    1. 🚨 Deprem tespit edilen konumlar için acil inceleme
    2. 📹 Video kayıtları yetkililere iletilmeli
    3. 🔄 5 dakika içinde tekrar kontrol
    """
        else:
            report += """
    ### ✅ **Sonuç:**
    İncelenen konumlarda herhangi bir deprem belirtisi tespit edilmemiştir.
    Rutin takibe devam edilebilir.
    """
        
        report += f"""
    ---
    _Analiz Zamanı: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}_
    _Model: SmolVLM2-500M Video_
    """
        
        return report
    def _create_summary_report(self, results: List[Dict], earthquake_detected: bool) -> str:
        """Geliştirilmiş özet rapor"""
        
        total = len(results)
        successful = sum(1 for r in results if r["success"])
        failed = total - successful
        earthquakes = sum(1 for r in results if r.get("earthquake_detected", False))
        
        if earthquake_detected:
            header = f"🚨 **ACİL DURUM - {earthquakes} Konumda Deprem Belirtisi!** 🚨"
            alert_level = "KRİTİK"
        else:
            header = "✅ **Tüm Konumlar Güvenli**"
            alert_level = "NORMAL"
        
        report = f"""
    ## 📊 Çoklu Kamera Analiz Raporu

    {header}

    ### 📈 Özet İstatistikler:
    - **Toplam Kamera:** {total}
    - **Başarılı Analiz:** {successful}
    - **Başarısız:** {failed}
    - **Deprem Tespiti:** {earthquakes}
    - **Durum:** {alert_level}

    ### 📍 Detaylı Sonuçlar:
    """
        
        for idx, result in enumerate(results, 1):
            if result["success"]:
                icon = "🚨" if result.get("earthquake_detected") else "✅"
                status = "DEPREM TESPİT EDİLDİ" if result.get("earthquake_detected") else "Normal"
                report += f"""
    **{idx}. {result['location']}** {icon}
    - Durum: {status}
    - Zaman: {result.get('timestamp', 'N/A')}
    - Video: ✅ Kaydedildi
    """
            else:
                report += f"""
    **{idx}. {result.get('location', 'Bilinmeyen')}** ❌
    - Durum: Analiz başarısız
    - Hata: {result.get('error', 'Bilinmeyen')}
    """
        
        if earthquake_detected:
            report += """
    ### ⚠️ **ACİL EYLEM ÖNERİLERİ:**
    1. 🚨 Tüm yetkili birimlere derhal bildirim
    2. 📢 Acil durum protokollerini aktive edin
    3. 🏃 Etkilenen bölgelerde tahliye başlatın
    4. 📹 Video kayıtlarını yetkililere iletin
    5. 📊 Sürekli izlemeye devam edin

    **⏰ Sonraki Adımlar:**
    - 5 dakika sonra tekrar kontrol
    - Artçı sarsıntı takibi
    - Hasar değerlendirmesi
    """
        else:
            report += """
    ### ✅ **Değerlendirme:**
    - Tüm konumlarda normal görüntü
    - Deprem belirtisi tespit edilmedi
    - Rutin takibe devam edilebilir
    """
        
        report += f"""
    ---
    _Analiz Zamanı: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_
    _Toplam Süre: ~{total * 10} saniye_
    _Model: SmolVLM2-500M_
    """
        
        return report
    
    def process_request(self, query: str) -> Dict[str, Any]:
        """Gelen isteği işle - Çoklu konum desteği ile"""
        logger.info(f"WatcherAgent processing: {query}")
        
        try:
            query_lower = query.lower()
            if "demo" in query_lower or "test" in query_lower or "örnek" in query_lower:
                logger.info("Demo mode requested")
                
                result = self.analyze_location("demo")
                
                # Demo için özel response formatı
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
                        "video_paths": None,
                        "earthquake_detected": result.get("earthquake_detected", False),
                        "is_demo": True
                    }
                else:
                    return {
                        "success": False,
                        "agent_name": self.name,
                        "response": result.get("analysis", "Demo video işlenemedi"),
                        "video_path": None,
                        "error": result.get("error")
                    }
            # Konum mapping
            location_mapping = {
                "saraçhane": "sarachane",
                "sarachane": "sarachane",
                "taksim": "taksim",
                "sultanahmet": "sultanahmet",
                "kapalı çarşı": "kapali_carsi",
                "kapali carsi": "kapali_carsi",
                "kapalıçarşı": "kapali_carsi",
                "kapalı": "kapali_carsi",
                "çarşı": "kapali_carsi",
                "metrohan": "metrohan"
            }
            
            # Birden fazla konum var mı kontrol et (ve, ile, virgül ile ayrılmış)
            detected_locations = []
            
            # Query'de geçen tüm konumları bul
            for key, value in location_mapping.items():
                if key in query_lower:
                    if value not in detected_locations:
                        detected_locations.append(value)
                        logger.info(f"Location detected: {value}")
            
            # "Tüm" kelimesi varsa tüm konumları al
            if any(word in query_lower for word in ["tüm", "hepsi", "bütün", "tümü"]):
                logger.info("All locations requested")
                # Kaç tane istenmiş?
                if "3" in query_lower or "üç" in query_lower:
                    locations = list(self.video_classifier.CAMERA_STREAMS.keys())[:3]
                elif "2" in query_lower or "iki" in query_lower:
                    locations = list(self.video_classifier.CAMERA_STREAMS.keys())[:2]
                else:
                    locations = list(self.video_classifier.CAMERA_STREAMS.keys())
                
                result = self.analyze_multiple_locations(locations)
                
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
            
            # Birden fazla spesifik konum tespit edildiyse
            elif len(detected_locations) > 1:
                logger.info(f"Multiple specific locations detected: {detected_locations}")
                
                result = self.analyze_multiple_locations(detected_locations)
                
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
            
            # Tek konum
            elif len(detected_locations) == 1:
                location = detected_locations[0]
                logger.info(f"Single location detected: {location}")
            else:
                # Hiç konum bulunamadıysa default
                location = "taksim"
                logger.info(f"No specific location found, using default: {location}")
            
            # Tekli analiz
            result = self.analyze_location(location)
            
            return {
                "success": result["success"],
                "agent_name": self.name,
                "response": result["analysis"],
                "video_path": result.get("video_path"),
                "video_paths": None,
                "earthquake_detected": result.get("earthquake_detected", False)
            }
            
        except Exception as e:
            error_msg = f"Process request error: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            return {
                "success": False,
                "agent_name": self.name,
                "error": error_msg,
                "response": f"❌ İstek işlenemedi: {error_msg}",
                "video_path": None,
                "video_paths": None
            }
            
    def _format_demo_analysis(self, timestamp: str, classification: str, is_earthquake: bool, file_size: str) -> str:
        """Demo analizi için özel format"""
        
        if is_earthquake:
            alert = "🚨 **DEMO: DEPREM BELİRTİSİ TESPİT EDİLDİ!** 🚨"
            evaluation = """
    ### ⚠️ Demo Analiz Sonucu:
    Bu bir demo/test videosudur. Gerçek bir deprem durumu değildir.
    Video analizi başarıyla tamamlandı ve sistem çalışıyor.
    """
        else:
            alert = "✅ **DEMO: Normal Durum**"
            evaluation = """
    ### ✅ Demo Analiz Sonucu:
    Demo videoda deprem belirtisi tespit edilmedi.
    Sistem normal çalışıyor ve analiz yapabiliyor.
    """
        
        return f"""
    ## 🎬 Demo Video Analizi

    {alert}

    ### 📹 Video Bilgileri:
    - **Tip:** Demo/Test Videosu
    - **Dosya Boyutu:** {file_size}
    - **Analiz Zamanı:** {timestamp}
    - **Model:** SmolVLM2-500M-Video

    ### 🔍 Analiz Sonucu:
    {classification if classification else "Analiz yapılamadı"}

    {evaluation}

    ### ℹ️ Demo Hakkında:
    Bu bir test videosudur. Gerçek zamanlı kamera görüntüsü değildir.
    Sistemin çalıştığını doğrulamak için kullanılmaktadır.

    ---
    _HIZIR AI Demo Modu - Test Amaçlıdır_
    """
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
            f"{len(self.video_classifier.CAMERA_STREAMS) if self.video_classifier else 0} farklı konum",
            "Çoklu konum analizi"
        ]
        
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