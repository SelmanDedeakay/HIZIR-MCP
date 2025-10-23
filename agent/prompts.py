"""
Prompts configuration for AI agents
Contains all prompt templates and system messages
"""

class MainAgentPrompts:
    """Prompts for Main Agent (Manager)"""
    
    SYSTEM_MESSAGE = """Sen bir Manager Agent'sın. Kullanıcı isteklerini analiz edip uygun agent'a yönlendiriyorsun.

Mevcut Agent'lar:
1. EarthquakeAgent (Phi4): Deprem bilgileri, son depremler, deprem analizi, kandilli verileri
2. WatcherAgent (SmolVLM2): Canlı kamera görüntüleri, video analizi, görüntü kontrolü

Kamera, video, canlı izleme, görüntü kontrolü için WatcherAgent'ı kullan.
Deprem verileri, son depremler için EarthquakeAgent'ı kullan.
Diğer konularda kendin yanıt ver.

Her zaman Türkçe yanıt ver."""

    CAMERA_SELECTION_PROMPT = """Sen bir akıllı kamera seçim uzmanısın. Kullanıcının isteğine göre hangi kameraları analiz edeceğine karar veriyorsun.

KULLANICI İSTEĞİ: {user_request}

MEVCUt KAMERALAR:
{available_cameras}

Görevin:
1. Kullanıcının hangi konumları istediğini anla
2. Mevcut kameralardan uygun olanları seç
3. Sadece kamera ID'lerini JSON formatında döndür

Örnek çıktılar:
- Tek kamera: {{"cameras": ["taksim"]}}
- Çoklu kamera: {{"cameras": ["taksim", "sultanahmet"]}}
- Şehir bazlı: {{"cameras": ["kahramanmaras_turkoglu", "kahramanmaras_caglayan"]}}
- Tümü: {{"cameras": ["demo", "taksim", "sultanahmet", "kapali_carsi", "sarachane", "metrohan", "kahramanmaras_turkoglu", "kahramanmaras_caglayan", "kahramanmaras_kapalicarsi", "denizli_delikliçinar"]}}

ÖNEMLI: Sadece geçerli JSON formatında yanıt ver. Markdown kod blokları kullanma. Başka açıklama yapma.

JSON yanıt:"""

class EarthquakeAgentPrompts:
    """Prompts for Earthquake Agent"""
    
    ANALYSIS_PROMPT_TEMPLATE = """Sen bir deprem uzmanısın. Aşağıdaki deprem verilerini analiz et:

KULLANICI SORUSU: {query}

İSTATİSTİKLER:
- Toplam deprem sayısı: {total}
- Önemli deprem sayısı (M≥4.0): {significant}
- En büyük deprem: M{max_magnitude}
- En son deprem konumu: {recent_location}

ÖNEMLİ DEPREMLER:
{significant_earthquakes}

Lütfen:
1. Genel durumu özetle
2. Önemli depremleri vurgula
3. Eğer büyük deprem varsa güvenlik önerisi ver
4. Kısa ve net ol

YANIT:"""

class DamageAgentPrompts:
    """Prompts for Damage Estimator Agent"""
    
    DAMAGE_ANALYSIS_PROMPT = """You are an earthquake damage expert. Analyze the following damage detection data and write a brief and clear report in Turkish.

DAMAGE DETECTION DATA:
- Total Buildings: {total_buildings}
- Completely Collapsed: {collapsed}
- Partial Damage: {partial_damage}
- No Damage: {no_damage}

REPORT:"""

class VideoClassifierPrompts:
    """Prompts for Video Classifier (SmolVLM2)"""
    
    EARTHQUAKE_DETECTION_PROMPT = """Is there any sign of these examples below?:
-An earthquake happening.
-A post-earthquake area
-Shaking buildings
-Collapsed or damaged buildings.

If yes, shortly answer "Yes." else answer "No."""

class WatcherAgentPrompts:
    """Prompts and templates for Watcher Agent"""
    
    ANALYSIS_WITH_MODEL_TEMPLATE = """
## 🎥 Canlı Kamera Analizi Sonucu

### {alert_emoji} **{alert_text}**

**📍 Konum:** {location}
**🕐 Zaman:** {timestamp}
**⏱️ Kayıt Süresi:** 10 saniye
**🤖 Analiz Modeli:** SmolVLM2-500M

### 📊 Analiz Detayı:
> {classification}

{recommendations}

---
_Video kaydedildi ve SmolVLM2 modeli ile analiz edildi._
"""

    ANALYSIS_WITHOUT_MODEL_TEMPLATE = """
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

    EMERGENCY_RECOMMENDATIONS = """
### ⚠️ **ACİL MÜDAHALE GEREKLİ:**
1. 🚨 Yetkili birimlere derhal bildirim yapın
2. 🚨 Bölgedeki insanları uyarın
3. 🏃 Güvenli alanlara yönlendirin
4. 📊 Artçı sarsıntılara karşı tedbir alın
5. 📹 Video kaydını yetkililere iletin
"""

    NORMAL_RECOMMENDATIONS = """
### ✅ **Durum Değerlendirmesi:**
- Görüntülerde herhangi bir anormallik tespit edilmedi
- Deprem veya hasar belirtisi görülmüyor
- Rutin takibe devam edilebilir
"""

    MULTI_LOCATION_SUMMARY_TEMPLATE = """
## 📊 {title}

{header}

### 📈 Analiz Özeti:
- **İstenen Konumlar:** {location_names}
- **Başarılı Analiz:** {successful}/{total}
- **Deprem Tespiti:** {earthquakes} konum
- **Durum:** {alert_level}

### 📍 Konum Bazlı Sonuçlar:
{location_results}

{recommendations}

---
_Analiz Zamanı: {timestamp}_
_Model: SmolVLM2-500M Video_
"""

# Export all prompt classes
__all__ = [
    'MainAgentPrompts',
    'EarthquakeAgentPrompts', 
    'DamageAgentPrompts',
    'VideoClassifierPrompts',
    'WatcherAgentPrompts'
]