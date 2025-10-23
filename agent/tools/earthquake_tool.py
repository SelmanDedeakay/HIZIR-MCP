import requests
import time
from datetime import datetime
from typing import List, Dict, Any
from bs4 import BeautifulSoup
import logging
from ..config import EarthquakeConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EarthquakeTool:
    """Deprem verilerini toplayan tool"""
    
    def __init__(self):
        self.kandilli_url = EarthquakeConfig.KANDILLI_URL
        self.last_check = 0
        self.cached_data = []
        self.cache_duration = EarthquakeConfig.CACHE_DURATION  # cache duration from config
        
    def get_detailed_earthquakes(self, limit: int = EarthquakeConfig.DEFAULT_LIMIT) -> List[Dict]:
        """Detaylı deprem verilerini getir"""
        try:
            # Cache kontrolü
            if (time.time() - self.last_check) < self.cache_duration and self.cached_data:
                return self.cached_data[:limit]
            
            response = requests.get(self.kandilli_url, timeout=EarthquakeConfig.REQUEST_TIMEOUT)
            response.encoding = EarthquakeConfig.ENCODING
            
            soup = BeautifulSoup(response.text, 'html.parser')
            pre_tag = soup.find('pre')
            
            if not pre_tag:
                return []
            
            earthquake_data = pre_tag.text.strip()
            lines = earthquake_data.splitlines()
            
            earthquakes = []
            
            for line in lines[EarthquakeConfig.HEADER_LINES_TO_SKIP:]:  # Skip header lines
                line = line.strip()
                if not line or len(line.split()) < EarthquakeConfig.MIN_FIELDS_PER_LINE:
                    continue
                
                try:
                    parts = line.split()
                    fields = EarthquakeConfig.DATA_FIELD_INDICES
                    date_str = parts[fields["date"]]
                    time_str = parts[fields["time"]]
                    latitude = float(parts[fields["latitude"]])
                    longitude = float(parts[fields["longitude"]])
                    depth = float(parts[fields["depth"]])
                    magnitude = float(parts[fields["magnitude"]])
                    location = ' '.join(parts[fields["location_start"]:fields["location_end"]])
                    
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

    