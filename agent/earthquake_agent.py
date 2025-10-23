import os
from typing import Dict, Any, List, Tuple
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from .state import AgentState
from .tools.earthquake_tool import EarthquakeTool
from .config import ModelConfig, EarthquakeConfig
from .prompts import EarthquakeAgentPrompts
import logging
import json
import folium
from folium import plugins
import base64
from io import BytesIO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EarthquakeAgent:
    """Deprem bilgilerini toplayan ve analiz eden Phi4 Agent"""
    
    def __init__(self):
        """Initialize earthquake agent with Phi4"""
        try:
            self.llm = OllamaLLM(
                model=ModelConfig.PHI4_MODEL,
                base_url=ModelConfig.PHI4_BASE_URL,
                temperature=ModelConfig.PHI4_TEMPERATURE,
                num_predict=ModelConfig.PHI4_NUM_PREDICT,
            )
            logger.info("Phi4 Agent başarıyla başlatıldı")
        except Exception as e:
            logger.error(f"Phi4 Agent başlatılamadı: {e}")
            raise
            
        self.earthquake_tool = EarthquakeTool()
        self.name = "Earthquake Information Agent (Phi4)"
        self.description = "Deprem verilerini toplayan ve analiz eden uzman agent"
        
    def get_earthquake_data(self) -> Dict[str, Any]:
        """Deprem verilerini topla"""
        try:
            logger.info("Deprem verileri toplanıyor...")
            
            # Ham veriyi al - daha detaylı
            earthquakes_list = self.earthquake_tool.get_detailed_earthquakes(limit=EarthquakeConfig.DEFAULT_LIMIT)
            
            # Büyük depremleri filtrele
            big_earthquakes = [eq for eq in earthquakes_list if eq.get('magnitude', 0) >= EarthquakeConfig.SIGNIFICANT_MAGNITUDE_THRESHOLD]
            
            return {
                "status": "success",
                "earthquakes": earthquakes_list,
                "significant_earthquakes": big_earthquakes,
                "total_count": len(earthquakes_list),
                "source": "Kandilli Rasathanesi"
            }
            
        except Exception as e:
            logger.error(f"Veri toplama hatası: {e}")
            return {
                "status": "error",
                "error": str(e),
                "earthquakes": []
            }
    
    def create_earthquake_map(self, earthquakes: List[Dict]) -> str:
        """Deprem haritası oluştur"""
        try:
            # Türkiye merkezli harita
            m = folium.Map(
                location=EarthquakeConfig.MAP_CENTER,
                zoom_start=EarthquakeConfig.MAP_ZOOM,
                tiles='OpenStreetMap',
                width=EarthquakeConfig.MAP_SIZE["width"],
                height=EarthquakeConfig.MAP_SIZE["height"]
            )
            
            # Harita kontrolleri ekle
            folium.plugins.Fullscreen().add_to(m)
            
            # Her deprem için marker ekle
            for eq in earthquakes:
                try:
                    lat = eq.get('latitude', 0)
                    lon = eq.get('longitude', 0)
                    mag = eq.get('magnitude', 0)
                    depth = eq.get('depth', 0)
                    location = eq.get('location', 'Bilinmiyor')
                    time = eq.get('time', '')
                    
                    # Magnitude'a göre renk ve boyut
                    color = "yellow"  # default
                    radius = 6       # default
                    
                    for threshold in sorted(EarthquakeConfig.MAGNITUDE_COLORS.keys(), reverse=True):
                        if mag >= threshold:
                            color = EarthquakeConfig.MAGNITUDE_COLORS[threshold]["color"]
                            radius = EarthquakeConfig.MAGNITUDE_COLORS[threshold]["radius"]
                            break
                    
                    # Popup içeriği
                    popup_html = f"""
                    <div style='font-family: Arial; width: 200px;'>
                        <h4 style='margin: 5px 0; color: {color};'>M {mag}</h4>
                        <p style='margin: 3px 0;'><b>📍 Konum:</b> {location}</p>
                        <p style='margin: 3px 0;'><b>🕐 Zaman:</b> {time}</p>
                        <p style='margin: 3px 0;'><b>🌊 Derinlik:</b> {depth} km</p>
                        <p style='margin: 3px 0;'><b>📌 Koordinat:</b> {lat:.3f}, {lon:.3f}</p>
                    </div>
                    """
                    
                    # Circle marker ekle (daha belirgin)
                    folium.CircleMarker(
                        location=[lat, lon],
                        radius=radius,
                        popup=folium.Popup(popup_html, max_width=250),
                        color='#000000',  # Siyah kenar çizgisi
                        fill=True,
                        fillColor=color,
                        fillOpacity=0.85,  # Daha opak
                        weight=3  # Daha kalın kenar
                    ).add_to(m)
                    
                    # Büyük depremler için etiket ekle
                    if mag >= 4.5:
                        folium.Marker(
                            location=[lat, lon],
                            icon=folium.DivIcon(
                                html=f'<div style="font-size: 10pt; color: red; font-weight: bold;">M{mag}</div>',
                                icon_size=(30, 20),
                                icon_anchor=(15, 10)
                            )
                        ).add_to(m)
                        
                except Exception as e:
                    logger.error(f"Marker eklenirken hata: {e}")
                    continue
            
            # Harita lejandı ekle (renkler güncellendi)
            legend_html = '''
            <div style="position: fixed; 
                        bottom: 50px; right: 50px; width: 160px; height: 130px; 
                        background-color: white; z-index:9999; font-size:13px;
                        border:3px solid #333; border-radius: 8px; padding: 12px;
                        box-shadow: 0 4px 6px rgba(0,0,0,0.3);">
                <p style="margin: 5px 0;"><b>📊 Deprem Büyüklükleri</b></p>
                <p style="margin: 5px 0;"><span style="color: #8B0000; font-size: 18px;">●</span> M ≥ 5.0</p>
                <p style="margin: 5px 0;"><span style="color: #FF0000; font-size: 16px;">●</span> M 4.0-4.9</p>
                <p style="margin: 5px 0;"><span style="color: #FF6600; font-size: 14px;">●</span> M 3.0-3.9</p>
                <p style="margin: 5px 0;"><span style="color: #FFD700; font-size: 12px;">●</span> M < 3.0</p>
            </div>
            '''
            m.get_root().html.add_child(folium.Element(legend_html))
            
            return m
            
        except Exception as e:
            logger.error(f"Harita oluşturma hatası: {e}")
            return None
    
    def analyze_earthquake_data(self, data: Dict[str, Any], query: str) -> Tuple[str, Any]:
        """Phi4 ile deprem verilerini analiz et ve harita döndür"""
        try:
            if data["status"] == "error":
                return f"Deprem verileri alınamadı: {data['error']}", None
            
            earthquakes = data.get("earthquakes", [])
            significant = data.get("significant_earthquakes", [])
            
            # Harita oluştur
            earthquake_map = self.create_earthquake_map(earthquakes) if earthquakes else None
            
            # İstatistikler
            stats = {
                "total": len(earthquakes),
                "significant": len(significant),
                "max_magnitude": max([eq.get('magnitude', 0) for eq in earthquakes]) if earthquakes else 0,
                "recent_location": earthquakes[0].get('location', 'Bilinmiyor') if earthquakes else 'Veri yok'
            }
            
            # Phi4'e analiz için prompt oluştur
            prompt = EarthquakeAgentPrompts.ANALYSIS_PROMPT_TEMPLATE.format(
                query=query,
                total=stats['total'],
                significant=stats['significant'],
                max_magnitude=stats['max_magnitude'],
                recent_location=stats['recent_location'],
                significant_earthquakes='\n'.join([
                    f"- M{eq['magnitude']} - {eq['location']} ({eq['time']})"
                    for eq in significant[:5]
                ])
            )

            # Phi4'ten analiz al
            analysis = self.llm.invoke(prompt)
            
            # Yanıtı formatla
            response = f"""📊 **Deprem Analizi Raporu**

{analysis}

📈 **İstatistikler:**
• Toplam {stats['total']} deprem kaydedildi
• {stats['significant']} tanesi M4.0 ve üzeri
• En büyük: M{stats['max_magnitude']}
• En son: {stats['recent_location']}

🗺️ **Harita aşağıda görüntülenmektedir**
_Kaynak: Kandilli Rasathanesi_"""
            
            return response, earthquake_map
            
        except Exception as e:
            logger.error(f"Analiz hatası: {e}")
            return f"Analiz yapılamadı: {str(e)}", None
    
    def process_request(self, query: str) -> Dict[str, Any]:
        """Deprem ile ilgili isteği işle"""
        logger.info(f"EarthquakeAgent işleme başladı: {query}")
        
        try:
            # 1. Veri topla
            earthquake_data = self.get_earthquake_data()
            
            # 2. Analiz et ve harita oluştur
            analysis, earthquake_map = self.analyze_earthquake_data(earthquake_data, query)
            
            # 3. Sonucu döndür
            return {
                "success": True,
                "agent_name": self.name,
                "response": analysis,
                "map": earthquake_map,  # Haritayı da döndür
                "raw_data": earthquake_data
            }
            
        except Exception as e:
            logger.error(f"İstek işleme hatası: {e}")
            return {
                "success": False,
                "agent_name": self.name,
                "error": str(e),
                "response": f"Deprem bilgileri alınamadı: {str(e)}",
                "map": None
            }
    
    def get_capabilities(self) -> List[str]:
        """Bu agentın yeteneklerini döndür"""
        return [
            "Son depremleri listeleme",
            "Büyük depremleri filtreleme",
            "Deprem haritası oluşturma",
            "Deprem analizi yapma",
            "İstatistik sunma",
            "Güvenlik önerileri verme"
        ]