"""
Configuration settings for HIZIR-MCP Multi-Agent System
Centralized configuration file for all agents and tools
"""

import os
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent
RECORDINGS_DIR = "recordings"
DAMAGE_ANALYSIS_DIR = "damage_analysis"
DEMO_VIDEO_PATH = "demo.mp4"

# Model settings
class ModelConfig:
    """Model configuration settings"""
    
    # Gemini (Main Agent)
    GEMINI_MODEL = "gemini-2.0-flash-exp"
    GEMINI_TEMPERATURE = 0.7
    GEMINI_MAX_OUTPUT_TOKENS = 2048
    
    # Phi4 (Earthquake & Damage Agents)
    PHI4_MODEL = "phi4-mini:latest"
    PHI4_BASE_URL = "http://localhost:11434"
    PHI4_TEMPERATURE = 0.3
    PHI4_NUM_PREDICT = 1024
    
    # SmolVLM2 (Video Analysis)
    SMOLVLM2_MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    
    # YOLO11 (Damage Detection)
    YOLO_MODEL_PATH = "best.pt"

# Video processing settings
class VideoConfig:
    """Video processing configuration"""
    
    # Recording settings
    DEFAULT_DURATION = 10  # seconds
    SAMPLE_RATE = 5  # process every Nth frame
    
    # FFmpeg settings
    VIDEO_CODEC = "libx264"
    AUDIO_CODEC = "aac"
    PRESET = "fast"
    CRF = 23
    
    # Font paths for different operating systems
    FONT_PATHS = {
        "windows": [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/Arial.ttf",
            "C:/Windows/Fonts/calibri.ttf"
        ],
        "macos": [
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf"
        ],
        "linux": [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ]
    }
    
    # Alternative demo video paths
    DEMO_VIDEO_ALTERNATIVE_PATHS = [
        "demo.mp4",
        "./demo.mp4",
        "recordings/demo.mp4",
        "../demo.mp4"
    ]
    
    # Watermark settings
    WATERMARK_MAIN_TEXT = "HIZIR AI"
    WATERMARK_SUB_TEXT = "DEPREM ANALİZİ"
    WATERMARK_LIVE_TEXT = "● CANLI"
    WATERMARK_DEMO_TEXT = "TEST ANALİZİ"
    
    WATERMARK_FONT_SIZES = {
        "main": 40,
        "sub": 25,
        "location": 20,
        "timestamp": 18,
        "live": 20
    }
    
    WATERMARK_COLORS = {
        "main": "white",
        "sub": "white", 
        "location": "white",
        "timestamp": "white",
        "live": "red",
        "demo": "red"
    }

# Camera stream settings
class CameraConfig:
    """Camera stream configuration"""
    
    CAMERA_STREAMS = {
        "demo": {
            "url": "LOCAL_DEMO",
            "name": "Demo Video",
            "location": "Test"
        },
        "kapali_carsi": {
            "url": "https://livestream.ibb.gov.tr/cam_turistik/b_kapalicarsi.stream/playlist.m3u8",
            "name": "Kapalı Çarşı",
            "location": "İstanbul"
        },
        "metrohan": {
            "url": "https://livestream.ibb.gov.tr/cam_turistik/b_metrohan.stream/playlist.m3u8",
            "name": "Metrohan",
            "location": "İstanbul"
        },
        "sarachane": {
            "url": "https://livestream.ibb.gov.tr/cam_turistik/b_sarachane.stream/playlist.m3u8",
            "name": "Saraçhane",
            "location": "İstanbul"
        },
        "sultanahmet": {
            "url": "https://livestream.ibb.gov.tr/cam_turistik/b_sultanahmet.stream/playlist.m3u8",
            "name": "Sultanahmet",
            "location": "İstanbul"
        },
        "taksim": {
            "url": "https://livestream.ibb.gov.tr/cam_turistik/b_taksim_meydan.stream/playlist.m3u8",
            "name": "Taksim Meydanı",
            "location": "İstanbul"
        },
        "kahramanmaras_turkoglu": {
            "url": "https://camstream.kahramanmaras.bel.tr/live/turkoglu.stream/playlist.m3u8",
            "name": "Türkoğlu",
            "location": "Kahramanmaraş"
        },
        "kahramanmaras_caglayan": {
            "url": "https://camstream.kahramanmaras.bel.tr/live/caglayan-cerit.stream/playlist.m3u8",
            "name": "Çağlayan Cerit",
            "location": "Kahramanmaraş"
        },
        "kahramanmaras_kapalicarsi": {
            "url": "https://camstream.kahramanmaras.bel.tr/live/kapalicarsi1.stream/playlist.m3u8",
            "name": "Kapalı Çarşı",
            "location": "Kahramanmaraş"
        },
        "denizli_delikliçinar": {
            "url": "http://212.175.207.19:1935/canliyayin/dbbBelediye2.stream/playlist.m3u8",
            "name": "Delikliçınar Şehitler Meydanı",
            "location": "Denizli"
        }
    }

# Earthquake detection settings
class EarthquakeConfig:
    """Earthquake detection configuration"""
    
    KANDILLI_URL = "http://www.koeri.boun.edu.tr/scripts/lst5.asp"
    CACHE_DURATION = 60  # seconds
    DEFAULT_LIMIT = 30
    SIGNIFICANT_MAGNITUDE_THRESHOLD = 4.0
    
    # Request settings
    REQUEST_TIMEOUT = 10  # seconds
    ENCODING = 'utf-8'
    
    # Data parsing settings
    HEADER_LINES_TO_SKIP = 7
    MIN_FIELDS_PER_LINE = 10
    DATA_FIELD_INDICES = {
        "date": 0,
        "time": 1,
        "latitude": 2,
        "longitude": 3,
        "depth": 4,
        "magnitude": 6,
        "location_start": 8,
        "location_end": -1
    }
    
    # Map settings
    MAP_CENTER = [39.0, 35.0]  # Turkey center
    MAP_ZOOM = 6
    MAP_SIZE = {
        "width": "100%",
        "height": "400px"
    }
    
    # Magnitude color mapping (Daha belirgin renkler ve boyutlar)
    MAGNITUDE_COLORS = {
        5.0: {"color": "#8B0000", "radius": 20},  # Dark red - daha büyük
        4.0: {"color": "#FF0000", "radius": 16},  # Bright red
        3.0: {"color": "#FF6600", "radius": 12},  # Bright orange
        0.0: {"color": "#FFD700", "radius": 8}    # Gold - sarıdan daha belirgin
    }

# Damage detection settings
class DamageConfig:
    """Damage detection configuration"""
    
    # Model settings
    DEFAULT_MODEL_PATH = "best.pt"
    
    # Output settings
    OUTPUT_DIR = "damage_analysis"
    VIDEO_CODEC = "mp4v"
    
    CLASS_NAMES = ['Global Collapse', 'Non-Collapse', 'Partial Collapse']
    
    # Detection thresholds
    DEFAULT_CONF = 0.35
    IOU_THRESHOLD = 0.45
    MAX_DETECTIONS = 300
    
    # Class-specific confidence thresholds
    CLASS_CONF_THRESHOLDS = {
        'Global Collapse': 0.40,
        'Partial Collapse': 0.45,
        'Non-Collapse': 0.50,
    }
    
    # Stabilization settings
    MIN_HITS_CONFIRM = {
        'Global Collapse': 2,
        'Partial Collapse': 3,
        'Non-Collapse': 3,
    }
    
    # Risk assessment weights
    RISK_WEIGHTS = {
        "Global Collapse": 1.0,
        "Partial Collapse": 0.6,
        "Non-Collapse": 0.0
    }
    
    # Risk level thresholds
    RISK_THRESHOLDS = {
        "CRITICAL": {"min_collapsed": 1, "min_percentage": 60},
        "HIGH": {"min_percentage": 35, "min_moderate": 3},
        "MODERATE": {"min_percentage": 15, "min_moderate": 1},
        "LOW": {"min_percentage": 0}
    }
    
    # Visualization colors
    CLASS_COLORS = {
        'Global Collapse': (0, 0, 255),      # Red
        'Partial Collapse': (0, 165, 255),   # Orange
        'Non-Collapse': (0, 255, 0)          # Green
    }

# Agent routing settings
class RoutingConfig:
    """Agent routing configuration"""
    
    # Watcher keywords
    WATCHER_KEYWORDS = [
        "kamera", "video", "canlı", "izle", "görüntü", "kontrol et",
        "taksim", "sultanahmet", "kapalı çarşı", "saraçhane", "metrohan",
        "watch", "stream", "analiz et", "bak", "göster", "kaydet",
        "görüntüle", "monitör", "gözle", "takip"
    ]
    
    # Earthquake keywords
    EARTHQUAKE_KEYWORDS = [
        "deprem", "earthquake", "sarsıntı", "zelzele", "kandilli", 
        "koeri", "afad", "richter", "fay", "merkez üssü", "şiddet",
        "büyüklük", "artçı", "öncü", "son deprem", "depremler"
    ]

# Logging settings
class LoggingConfig:
    """Logging configuration"""
    
    LEVEL = "INFO"
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# File system settings  
class FileSystemConfig:
    """File system configuration"""
    
    # Font paths by OS
    FONT_PATHS = {
        "Windows": [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/Arial.ttf",
            "C:/Windows/Fonts/calibri.ttf"
        ],
        "Darwin": [  # macOS
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf"
        ],
        "Linux": [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ]
    }

# UI settings
class UIConfig:
    """UI configuration for Streamlit app"""
    
    PAGE_TITLE = "AI Agent Chat"
    PAGE_ICON = "🤖"
    LAYOUT = "wide"
    INITIAL_SIDEBAR_STATE = "expanded"
    
    # Quick action buttons
    QUICK_ACTIONS = {
        "📹 Taksim": "Taksim kamerasını kontrol et",
        "🌍 Depremler": "Son depremleri göster"
    }

# Export all configs
__all__ = [
    'ModelConfig',
    'VideoConfig', 
    'CameraConfig',
    'EarthquakeConfig',
    'DamageConfig',
    'RoutingConfig',
    'LoggingConfig',
    'FileSystemConfig',
    'UIConfig',
    'PROJECT_ROOT',
    'RECORDINGS_DIR',
    'DAMAGE_ANALYSIS_DIR',
    'DEMO_VIDEO_PATH'
]