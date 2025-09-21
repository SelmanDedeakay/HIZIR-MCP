import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
import logging
from typing import Optional, Dict, Any
import os
import subprocess
import tempfile
import shutil
from datetime import datetime
import traceback
import platform

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoClassifier:
    """Handles video capture and classification with SmolVLM2"""
    
    def __init__(self):
        self.model_path = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.is_loaded = False
        self.demo_video_path = "demo.mp4"  # Placeholder demo video path
        # Camera streams
        self.CAMERA_STREAMS = {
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
        }

    def load_model(self):
        """Load the SmolVLM2 model and processor."""
        if self.is_loaded:
            logger.info("Model already loaded.")
            return True

        try:
            logger.info(f"Loading SmolVLM2 model on {self.device}...")
            logger.info(f"Model path: {self.model_path}")
            
            # Load processor
            self.processor = AutoProcessor.from_pretrained(self.model_path)
            logger.info("Processor loaded successfully")
            
            # Load model
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=self.dtype,
            ).to(self.device)
            
            self.is_loaded = True
            logger.info(f"✅ SmolVLM2 model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading SmolVLM2 model: {e}")
            logger.error(traceback.format_exc())
            self.is_loaded = False
            self.processor = None
            self.model = None
            return False
    def process_demo_video(self) -> Dict[str, Any]:
        """Process demo video file"""
        logger.info("Processing demo video...")
        
        # Demo dosyası var mı kontrol et
        if not os.path.exists(self.demo_video_path):
            # Alternatif yollar dene
            alternative_paths = [
                "demo.mp4",
                "./demo.mp4",
                "recordings/demo.mp4",
                "../demo.mp4"
            ]
            
            demo_found = False
            for path in alternative_paths:
                if os.path.exists(path):
                    self.demo_video_path = path
                    demo_found = True
                    logger.info(f"Demo video found at: {path}")
                    break
            
            if not demo_found:
                return {
                    "success": False,
                    "error": "Demo video bulunamadı. Lütfen 'demo.mp4' dosyasını proje dizinine ekleyin.",
                    "video_path": None
                }
        
        try:
            # Demo videoya watermark ekle (opsiyonel)
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Watermark'lı kopya oluştur
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            recordings_dir = "recordings"
            os.makedirs(recordings_dir, exist_ok=True)
            output_path = os.path.join(recordings_dir, f"demo_analysis_{timestamp}.mp4")
            
            # FFmpeg ile watermark ekle
            if self._add_watermark_to_demo(self.demo_video_path, output_path, current_time):
                final_path = output_path
                logger.info(f"Demo video with watermark saved to: {final_path}")
            else:
                # Watermark başarısız olursa orijinali kopyala
                import shutil
                shutil.copy2(self.demo_video_path, output_path)
                final_path = output_path
                logger.info(f"Demo video copied to: {final_path}")
            
            # Video bilgilerini al
            file_size = os.path.getsize(final_path) / (1024 * 1024)  # MB
            
            return {
                "success": True,
                "video_path": final_path,
                "location": "Demo Video",
                "timestamp": current_time,
                "duration": "Demo",
                "file_size": f"{file_size:.2f} MB",
                "is_demo": True
            }
            
        except Exception as e:
            logger.error(f"Error processing demo video: {e}")
            return {
                "success": False,
                "error": f"Demo video işlenemedi: {str(e)}",
                "video_path": None
            }
    
    def _add_watermark_to_demo(self, input_path: str, output_path: str, timestamp: str) -> bool:
        """Add watermark to demo video"""
        try:
            font_file = self._get_system_font()
            
            # Watermark filter
            if font_file and os.path.exists(font_file):
                filter_parts = [
                    f"drawtext=fontfile='{font_file}':text='HIZIR AI - DEMO':fontsize=40:fontcolor=red:borderw=3:bordercolor=white:x=(w-text_w)/2:y=30",
                    f"drawtext=fontfile='{font_file}':text='TEST ANALİZİ':fontsize=25:fontcolor=white:borderw=2:bordercolor=black:x=(w-text_w)/2:y=80",
                    f"drawtext=fontfile='{font_file}':text='Demo Video':fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=10",
                    f"drawtext=fontfile='{font_file}':text='{timestamp}':fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=45"
                ]
            else:
                filter_parts = [
                    "drawtext=text='HIZIR AI - DEMO':fontsize=40:fontcolor=red:borderw=3:bordercolor=white:x=(w-text_w)/2:y=30",
                    "drawtext=text='TEST ANALIZI':fontsize=25:fontcolor=white:borderw=2:bordercolor=black:x=(w-text_w)/2:y=80",
                    "drawtext=text='Demo Video':fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=10",
                    f"drawtext=text='{timestamp}':fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=45"
                ]
            
            vf_string = ",".join(filter_parts)
            
            cmd = [
                "ffmpeg",
                "-i", input_path,
                "-vf", vf_string,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-c:a", "copy",
                "-y",
                output_path
            ]
            
            logger.info("Adding watermark to demo video...")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            return proc.returncode == 0
            
        except Exception as e:
            logger.error(f"Failed to add watermark: {e}")
            return False
    def capture_live_stream(self, location_key: str, duration: int = 10) -> Dict[str, Any]:
        """Capture video from live stream with watermark"""
        logger.info(f"Capturing video from: {location_key}")
        if location_key == "demo":
            return self.process_demo_video()
        if location_key not in self.CAMERA_STREAMS:
            return {
                "success": False,
                "error": f"Geçersiz konum: {location_key}",
                "video_path": None
            }
        
        stream_info = self.CAMERA_STREAMS[location_key]
        m3u8_url = stream_info["url"]
        location_name = stream_info["name"]
        
        tmp_path = None
        permanent_path = None
        
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp_path = tmp.name
            
            # Get current datetime
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            location_display = location_name.upper()
            
            # Get system font
            font_file = self._get_system_font()
            
            # Build filter complex for watermark
            if font_file and os.path.exists(font_file):
                # With font file
                filter_parts = [
                    f"drawtext=fontfile='{font_file}':text='HIZIR AI':fontsize=40:fontcolor=white:borderw=3:bordercolor=black:x=(w-text_w)/2:y=30",
                    f"drawtext=fontfile='{font_file}':text='DEPREM ANALİZİ':fontsize=25:fontcolor=white:borderw=2:bordercolor=black:x=(w-text_w)/2:y=80",
                    f"drawtext=fontfile='{font_file}':text='{location_display}':fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=10",
                    f"drawtext=fontfile='{font_file}':text='{current_time}':fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=45",
                    f"drawtext=fontfile='{font_file}':text='● CANLI':fontsize=20:fontcolor=red:box=1:boxcolor=white@0.9:boxborderw=5:x=w-tw-10:y=10"
                ]
            else:
                # Without font file (use system default)
                filter_parts = [
                    "drawtext=text='HIZIR AI':fontsize=40:fontcolor=white:borderw=3:bordercolor=black:x=(w-text_w)/2:y=30",
                    "drawtext=text='DEPREM ANALIZI':fontsize=25:fontcolor=white:borderw=2:bordercolor=black:x=(w-text_w)/2:y=80",
                    f"drawtext=text='{location_display}':fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=10",
                    f"drawtext=text='{current_time}':fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=10:y=45",
                    "drawtext=text='CANLI':fontsize=20:fontcolor=red:box=1:boxcolor=white@0.9:boxborderw=5:x=w-tw-10:y=10"
                ]
            
            vf_string = ",".join(filter_parts)
            
            # FFmpeg command with watermark
            cmd = [
                "ffmpeg",
                "-i", m3u8_url,
                "-t", str(duration),
                "-vf", vf_string,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-c:a", "aac",
                "-y",
                tmp_path
            ]
            
            logger.info("Running FFmpeg with watermark...")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=duration+20)
            
            if proc.returncode != 0:
                # Try without watermark
                logger.warning("Watermark failed, trying simple capture...")
                cmd_simple = [
                    "ffmpeg",
                    "-i", m3u8_url,
                    "-t", str(duration),
                    "-c", "copy",
                    "-y",
                    tmp_path
                ]
                proc = subprocess.run(cmd_simple, capture_output=True, text=True, timeout=duration+15)
                
                if proc.returncode != 0:
                    return {
                        "success": False,
                        "error": f"Video yakalanamadı",
                        "video_path": None
                    }
            
            # Verify file
            if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                return {
                    "success": False,
                    "error": "Video dosyası oluşturulamadı",
                    "video_path": None
                }
            
            # Save permanently
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            recordings_dir = "recordings"
            os.makedirs(recordings_dir, exist_ok=True)
            permanent_path = os.path.join(recordings_dir, f"{location_key}_{timestamp}.mp4")
            shutil.move(tmp_path, permanent_path)
            
            logger.info(f"Video saved to: {permanent_path}")
            
            return {
                "success": True,
                "video_path": permanent_path,
                "location": location_name,
                "timestamp": current_time,
                "duration": duration
            }
            
        except Exception as e:
            logger.error(f"Error capturing stream: {e}")
            return {
                "success": False,
                "error": str(e),
                "video_path": None
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except:
                    pass
    
    def _get_system_font(self):
        """Get system font path based on OS"""
        system = platform.system()
        font_paths = []
        
        if system == "Windows":
            font_paths = [
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/Arial.ttf",
                "C:/Windows/Fonts/calibri.ttf"
            ]
        elif system == "Darwin":  # macOS
            font_paths = [
                "/System/Library/Fonts/Helvetica.ttc",
                "/Library/Fonts/Arial.ttf"
            ]
        else:  # Linux
            font_paths = [
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
            ]
        
        for font in font_paths:
            if os.path.exists(font):
                return font
        
        return None
    
    def classify_video(self, video_path: str) -> str:
        """Classify a video for earthquake signs using SmolVLM2"""
        if not self.is_loaded:
            logger.warning("Model not loaded, returning demo message")
            return "Model yüklü değil - Demo video kaydedildi"
        
        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return "Video dosyası bulunamadı"
        
        try:
            logger.info(f"Classifying video: {video_path}")
            
            # Simple prompt for clear response
            prompt = """Is there any sign of these examples below?:
            -An earthquake happening.
            -A post-earthquake area
            -Shaking buildings
            -Collapsed or damaged buildings.

            If yes, shortly answer "Yes." else answer "No."""
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "path": video_path},
                        {"type": "text", "text": prompt}
                    ]
                },
            ]
            
            # Process with model
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device, dtype=self.dtype)
            
            # Generate response
            generated_ids = self.model.generate(
                **inputs, 
                do_sample=False, 
                max_new_tokens=50,
                temperature=0.1
            )
            
            generated_texts = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )
            
            # Extract response
            response = generated_texts[0]
            if "Assistant:" in response:
                response = response.split("Assistant:")[-1].strip()
            
            logger.info(f"Classification result: {response}")
            return response
            
        except Exception as e:
            logger.error(f"Classification error: {e}")
            logger.error(traceback.format_exc())
            return f"Analiz hatası: Model çalıştırılamadı"