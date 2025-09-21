import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from typing import Dict, Any, List, Tuple
import logging
import os
from datetime import datetime
from collections import defaultdict
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DamageDetector:
    """YOLO11 based damage detection with object tracking"""
    
    def __init__(self, model_path: str = "best.pt"):
        """Initialize damage detector with YOLO11 model"""
        self.model_path = model_path
        self.model = None
        self.is_loaded = False
        
        # Class names
        self.class_names = ['Global Collapse', 'Non-Collapse', 'Partial Collapse']
        
        # Tracking için
        self.tracker = None
        self.tracked_objects = {}  # Object ID -> Info
        self.frame_count = 0
        
        # İstatistikler
        self.detection_stats = {
            'Global Collapse': 0,
            'Non-Collapse': 0,
            'Partial Collapse': 0,
            'total_unique_buildings': 0
        }
        
    def load_model(self):
        """Load YOLO11 model"""
        try:
            if not os.path.exists(self.model_path):
                logger.error(f"Model file not found: {self.model_path}")
                return False
            
            logger.info(f"Loading YOLO11 model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # ByteTrack tracker initialize
            self.tracker = sv.ByteTrack(
                track_thresh=0.25,
                track_buffer=30,
                match_thresh=0.8,
                frame_rate=30
            )
            
            self.is_loaded = True
            logger.info("✅ YOLO11 model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load YOLO11 model: {e}")
            self.is_loaded = False
            return False
    
    def analyze_video(self, video_path: str, sample_rate: int = 5) -> Dict[str, Any]:
        """
        Analyze video for building damage
        
        Args:
            video_path: Path to video file
            sample_rate: Process every Nth frame (5 = process 1 frame per 5 frames)
        """
        if not self.is_loaded:
            logger.error("Model not loaded")
            return {
                "success": False,
                "error": "YOLO11 model not loaded"
            }
        
        if not os.path.exists(video_path):
            logger.error(f"Video not found: {video_path}")
            return {
                "success": False,
                "error": "Video file not found"
            }
        
        try:
            logger.info(f"Analyzing video: {video_path}")
            
            # Reset tracking
            self.reset_tracking()
            
            # Video capture
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"Video info: {total_frames} frames @ {fps:.2f} FPS")
            
            # Process video
            processed_frames = []
            detections_timeline = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Sample frames
                if self.frame_count % sample_rate == 0:
                    # Run detection
                    results = self.model(frame, conf=0.5)
                    
                    if len(results) > 0 and results[0].boxes is not None:
                        # Convert to supervision format
                        detections = sv.Detections.from_ultralytics(results[0])
                        
                        # Apply tracking
                        detections = self.tracker.update_with_detections(detections)
                        
                        # Process tracked objects
                        self.process_tracked_objects(detections, self.frame_count / fps)
                        
                        # Store frame info
                        frame_info = {
                            "frame_num": self.frame_count,
                            "timestamp": self.frame_count / fps,
                            "detections": self.extract_detection_info(detections)
                        }
                        detections_timeline.append(frame_info)
                        
                        # Annotate frame (opsiyonel)
                        annotated_frame = self.annotate_frame(frame.copy(), detections)
                        processed_frames.append(annotated_frame)
                
                self.frame_count += 1
            
            cap.release()
            
            # Analiz sonuçları
            analysis_result = self.compile_analysis_results(detections_timeline)
            
            # Özet video oluştur (opsiyonel)
            output_video_path = None
            if processed_frames:
                output_video_path = self.create_summary_video(processed_frames, video_path, fps)
            
            return {
                "success": True,
                "statistics": self.detection_stats,
                "timeline": detections_timeline,
                "analysis": analysis_result,
                "output_video": output_video_path,
                "total_frames_processed": self.frame_count,
                "unique_buildings_detected": len(self.tracked_objects)
            }
            
        except Exception as e:
            logger.error(f"Video analysis error: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def process_tracked_objects(self, detections: sv.Detections, timestamp: float):
        """Process and update tracked objects"""
        if detections.tracker_id is None:
            return
        
        for i, tracker_id in enumerate(detections.tracker_id):
            if tracker_id not in self.tracked_objects:
                # Yeni obje
                class_id = detections.class_id[i]
                class_name = self.class_names[class_id]
                confidence = detections.confidence[i]
                bbox = detections.xyxy[i]
                
                self.tracked_objects[tracker_id] = {
                    "id": int(tracker_id),
                    "class": class_name,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "max_confidence": float(confidence),
                    "detection_count": 1,
                    "avg_confidence": float(confidence),
                    "bbox": bbox.tolist()
                }
                
                # İstatistik güncelle
                self.detection_stats[class_name] += 1
                self.detection_stats['total_unique_buildings'] += 1
                
            else:
                # Mevcut objeyi güncelle
                obj = self.tracked_objects[tracker_id]
                obj["last_seen"] = timestamp
                obj["detection_count"] += 1
                new_conf = float(detections.confidence[i])
                obj["avg_confidence"] = (obj["avg_confidence"] * (obj["detection_count"] - 1) + new_conf) / obj["detection_count"]
                obj["max_confidence"] = max(obj["max_confidence"], new_conf)
                obj["bbox"] = detections.xyxy[i].tolist()
    
    def extract_detection_info(self, detections: sv.Detections) -> List[Dict]:
        """Extract detection information for timeline"""
        info = []
        if detections.tracker_id is None:
            return info
        
        for i in range(len(detections)):
            info.append({
                "tracker_id": int(detections.tracker_id[i]),
                "class": self.class_names[detections.class_id[i]],
                "confidence": float(detections.confidence[i]),
                "bbox": detections.xyxy[i].tolist()
            })
        
        return info
    
    def annotate_frame(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Annotate frame with detections"""
        # Box annotator
        box_annotator = sv.BoxAnnotator(
            thickness=2,
            text_thickness=1,
            text_scale=0.5
        )
        
        # Label annotator
        labels = []
        for i in range(len(detections)):
            if detections.tracker_id is not None:
                label = f"#{detections.tracker_id[i]} {self.class_names[detections.class_id[i]]} {detections.confidence[i]:.2f}"
            else:
                label = f"{self.class_names[detections.class_id[i]]} {detections.confidence[i]:.2f}"
            labels.append(label)
        
        # Annotate
        annotated = box_annotator.annotate(
            scene=frame,
            detections=detections,
            labels=labels
        )
        
        # Add stats overlay
        self.add_stats_overlay(annotated)
        
        return annotated
    
    def add_stats_overlay(self, frame: np.ndarray):
        """Add statistics overlay to frame"""
        h, w = frame.shape[:2]
        
        # Background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Add text
        cv2.putText(frame, "HIZIR AI - Damage Analysis", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset = 60
        for class_name, count in self.detection_stats.items():
            if class_name != 'total_unique_buildings':
                color = self.get_class_color(class_name)
                cv2.putText(frame, f"{class_name}: {count}", (20, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 25
        
        cv2.putText(frame, f"Total Buildings: {self.detection_stats['total_unique_buildings']}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def get_class_color(self, class_name: str) -> Tuple[int, int, int]:
        """Get color for class visualization"""
        colors = {
            'Global Collapse': (0, 0, 255),      # Red
            'Partial Collapse': (0, 165, 255),   # Orange
            'Non-Collapse': (0, 255, 0)          # Green
        }
        return colors.get(class_name, (255, 255, 255))
    
    def compile_analysis_results(self, timeline: List[Dict]) -> Dict[str, Any]:
        """Compile final analysis results"""
        
        # Kritik durumları belirle
        critical_buildings = []
        moderate_buildings = []
        safe_buildings = []
        
        for obj_id, obj_info in self.tracked_objects.items():
            if obj_info["class"] == "Global Collapse":
                critical_buildings.append(obj_info)
            elif obj_info["class"] == "Partial Collapse":
                moderate_buildings.append(obj_info)
            else:
                safe_buildings.append(obj_info)
        
        # Risk seviyesi
        risk_level = "LOW"
        if len(critical_buildings) > 0:
            risk_level = "CRITICAL"
        elif len(moderate_buildings) > 2:
            risk_level = "HIGH"
        elif len(moderate_buildings) > 0:
            risk_level = "MODERATE"
        
        return {
            "risk_level": risk_level,
            "critical_buildings": critical_buildings,
            "moderate_buildings": moderate_buildings,
            "safe_buildings": safe_buildings,
            "summary": {
                "total_buildings": len(self.tracked_objects),
                "collapsed": len(critical_buildings),
                "partial_damage": len(moderate_buildings),
                "no_damage": len(safe_buildings),
                "risk_percentage": (len(critical_buildings) + len(moderate_buildings) * 0.5) / max(len(self.tracked_objects), 1) * 100
            }
        }
    
    def create_summary_video(self, frames: List[np.ndarray], original_path: str, fps: float) -> str:
        """Create summary video with annotations"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = "damage_analysis"
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, f"damage_analysis_{timestamp}.mp4")
            
            if frames:
                h, w = frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps/5, (w, h))  # Slower playback
                
                for frame in frames:
                    out.write(frame)
                
                out.release()
                logger.info(f"Summary video saved: {output_path}")
                return output_path
                
        except Exception as e:
            logger.error(f"Failed to create summary video: {e}")
            return None
    
    def reset_tracking(self):
        """Reset tracking state"""
        self.tracked_objects = {}
        self.frame_count = 0
        self.detection_stats = {
            'Global Collapse': 0,
            'Non-Collapse': 0,
            'Partial Collapse': 0,
            'total_unique_buildings': 0
        }
        if self.tracker:
            self.tracker = sv.ByteTrack(
                track_thresh=0.25,
                track_buffer=30,
                match_thresh=0.8,
                frame_rate=30
            )