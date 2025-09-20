import requests
import time
from datetime import datetime
from typing import List, Dict, Any
from bs4 import BeautifulSoup
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EarthquakeTool:
    """Deprem verilerini toplayan tool"""
    
    def __init__(self):
        self.kandilli_url = "http://www.koeri.boun.edu.tr/scripts/lst5.asp"
        self.last_check = 0
        self.cached_data = []
        self.cache_duration = 60  # 60 saniye cache
        
    def get_detailed_earthquakes(self, limit: int = 30) -> List[Dict]:
        """Detaylı deprem verilerini getir"""
        try:
            # Cache kontrolü
            if (time.time() - self.last_check) < self.cache_duration and self.cached_data:
                return self.cached_data[:limit]
            
            response = requests.get(self.kandilli_url, timeout=10)
            response.encoding = 'utf-8'
            
            soup = BeautifulSoup(response.text, 'html.parser')
            pre_tag = soup.find('pre')
            
            if not pre_tag:
                return []
            
            earthquake_data = pre_tag.text.strip()
            lines = earthquake_data.splitlines()
            
            earthquakes = []
            
            for line in lines[7:]:  # İlk 7 satır header
                line = line.strip()
                if not line or len(line.split()) < 10:
                    continue
                
                try:
                    parts = line.split()
                    date_str = parts[0]
                    time_str = parts[1]
                    latitude = float(parts[2])
                    longitude = float(parts[3])
                    depth = float(parts[4])
                    magnitude = float(parts[6])
                    location = ' '.join(parts[8:-1])
                    
                    earthquake = {
                        'time': f"{date_str} {time_str}",
                        'latitude': latitude,
                        'longitude': longitude,
                        'depth': depth,
                        'magnitude': magnitude,
                        'location': location,
                        'datetime': datetime.now().isoformat()
                    }
                    
                    earthquakes.append(earthquake)
                    
                except (ValueError, IndexError) as e:
                    continue
            
            self.cached_data = earthquakes
            self.last_check = time.time()
            
            return earthquakes[:limit]
            
        except Exception as e:
            logger.error(f"Deprem verisi alınırken hata: {e}")
            return []
    
    def get_recent_earthquakes(self, limit: int = 20) -> str:
        """Son depremleri formatlanmış string olarak getir"""
        earthquakes = self.get_detailed_earthquakes(limit)
        
        if not earthquakes:
            return "Son zamanlarda deprem kaydı bulunmuyor."
        
        result = f"Son {len(earthquakes)} deprem:\n\n"
        for i, eq in enumerate(earthquakes, 1):
            result += f"{i}. {eq['time']} - Büyüklük: {eq['magnitude']} ML\n"
            result += f"   Konum: {eq['location']}\n"
            result += f"   Derinlik: {eq['depth']} km\n"
            result += f"   Koordinat: {eq['latitude']}, {eq['longitude']}\n\n"
        
        return result
    
    def get_earthquakes_by_magnitude(self, min_magnitude: float = 3.0) -> List[Dict]:
        """Belirli büyüklüğün üzerindeki depremleri getir"""
        all_earthquakes = self.get_detailed_earthquakes(50)
        return [eq for eq in all_earthquakes if eq['magnitude'] >= min_magnitude]