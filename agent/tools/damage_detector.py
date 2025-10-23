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
from ..config import DamageConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DamageDetector:
    """YOLO11 based damage detection with object tracking"""
    
    def __init__(self, model_path: str = DamageConfig.DEFAULT_MODEL_PATH):
        """Initialize damage detector with YOLO11 model"""
        self.model_path = model_path
        self.model = None
        self.is_loaded = False
        
        # Class names
        self.class_names = DamageConfig.CLASS_NAMES
        
        # Tracking için
        self.tracker = None
        self.tracked_objects = {}  # Object ID -> Info
        self.frame_count = 0
        # Inference params
        self.default_conf = DamageConfig.DEFAULT_CONF
        self.iou_threshold = DamageConfig.IOU_THRESHOLD
        self.max_det = DamageConfig.MAX_DETECTIONS
        # Class thresholds (post-filter)
        self.class_conf_thresholds = DamageConfig.CLASS_CONF_THRESHOLDS
        # Stabilization params
        self.min_hits_confirm = DamageConfig.MIN_HITS_CONFIRM
        
        # İstatistikler
        self.detection_stats = {
            'Global Collapse': 0,
            'Non-Collapse': 0,
            'Partial Collapse': 0,
            'total_unique_buildings': 0
        }

    def _create_box_annotator(self) -> "sv.BoxAnnotator":
        """Create a BoxAnnotator that is compatible with different supervision versions."""
        try:
            # Newer API may not accept text_thickness; try full first
            return sv.BoxAnnotator(
                thickness=2,
                text_thickness=1,
                text_scale=0.5
            )
        except TypeError:
            try:
                # Fallback without text_thickness
                return sv.BoxAnnotator(
                    thickness=2,
                    text_scale=0.5
                )
            except TypeError:
                # Final fallback to defaults
                return sv.BoxAnnotator()
        
    def load_model(self):
        """Load YOLO11 model"""
        try:
            if not os.path.exists(self.model_path):
                logger.error(f"Model file not found: {self.model_path}")
                return False
            
            logger.info(f"Loading YOLO11 model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # ByteTrack tracker initialize (compatible with multiple supervision versions)
            try:
                # Newer supervision may not accept init kwargs
                self.tracker = sv.ByteTrack()
            except TypeError:
                # Fallback: try with fewer/older args if available
                try:
                    self.tracker = sv.ByteTrack(track_thresh=0.25)
                except Exception:
                    self.tracker = sv.ByteTrack()
            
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
                    results = self.model(frame, conf=self.default_conf, iou=self.iou_threshold, max_det=self.max_det)
                    
                    if len(results) > 0 and results[0].boxes is not None:
                        # Convert to supervision format
                        detections = sv.Detections.from_ultralytics(results[0])
                        # Filter detections by per-class confidence thresholds
                        detections = self._filter_detections(detections)
                        
                        # Apply tracking (API differences handled)
                        if hasattr(self.tracker, "update_with_detections"):
                            detections = self.tracker.update_with_detections(detections)
                        else:
                            # Some versions use update(detections)
                            detections = self.tracker.update(detections)
                        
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
            # Skip invalid class ids
            class_id = int(detections.class_id[i]) if i < len(detections.class_id) else None
            if class_id is None or class_id < 0 or class_id >= len(self.class_names):
                continue

            class_name_current = self.class_names[class_id]
            confidence = float(detections.confidence[i]) if i < len(detections.confidence) else 0.0
            bbox = detections.xyxy[i]

            if tracker_id not in self.tracked_objects:
                # Yeni obje
                
                self.tracked_objects[tracker_id] = {
                    "id": int(tracker_id),
                    "class": class_name_current,  # stabilized class (majority vote)
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "max_confidence": float(confidence),
                    "detection_count": 1,
                    "avg_confidence": float(confidence),
                    "bbox": bbox.tolist(),
                    "class_votes": defaultdict(int),
                    "confirmed": False,
                    "counted": False
                }
                # İlk oy
                self.tracked_objects[tracker_id]["class_votes"][class_name_current] += 1
                
            else:
                # Mevcut objeyi güncelle
                obj = self.tracked_objects[tracker_id]
                obj["last_seen"] = timestamp
                obj["detection_count"] += 1
                new_conf = float(confidence)
                obj["avg_confidence"] = (obj["avg_confidence"] * (obj["detection_count"] - 1) + new_conf) / obj["detection_count"]
                obj["max_confidence"] = max(obj["max_confidence"], new_conf)
                obj["bbox"] = bbox.tolist()
                # Vote current class
                obj["class_votes"][class_name_current] += 1
                # Stabilize class using majority vote
                stabilized_class = max(obj["class_votes"].items(), key=lambda kv: kv[1])[0]
                obj["class"] = stabilized_class
                
            # Confirm object when min hits reached for its stabilized class
            obj = self.tracked_objects[tracker_id]
            min_hits = self.min_hits_confirm.get(obj["class"], 3)
            if not obj["confirmed"] and obj["detection_count"] >= min_hits:
                obj["confirmed"] = True
                # İstatistik güncelle sadece ilk kez onaylandığında
                if not obj["counted"]:
                    self.detection_stats[obj["class"]] += 1
                    self.detection_stats['total_unique_buildings'] += 1
                    obj["counted"] = True
    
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
        # Box annotator (version-safe)
        box_annotator = self._create_box_annotator()
        
        # Label annotator
        labels = []
        for i in range(len(detections)):
            trk = None if detections.tracker_id is None else detections.tracker_id[i]
            cls_idx = int(detections.class_id[i]) if i < len(detections.class_id) else -1
            base_class = self.class_names[cls_idx] if 0 <= cls_idx < len(self.class_names) else "?"
            conf = float(detections.confidence[i]) if i < len(detections.confidence) else 0.0
            if trk is not None and trk in self.tracked_objects:
                obj = self.tracked_objects[trk]
                stable_class = obj.get("class", base_class)
                avg_conf = obj.get("avg_confidence", conf)
                mark = "✓" if obj.get("confirmed", False) else "~"
                label = f"#{int(trk)} {stable_class} {avg_conf:.2f} {mark}"
            else:
                label = f"{base_class} {conf:.2f}"
            labels.append(label)
        
        # Annotate
        try:
            annotated = box_annotator.annotate(
                scene=frame,
                detections=detections,
                labels=labels
            )
        except TypeError:
            # Some versions may have different signature; try without labels
            annotated = box_annotator.annotate(
                scene=frame,
                detections=detections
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
        for class_name in ['Global Collapse', 'Partial Collapse', 'Non-Collapse']:
            count = self.detection_stats.get(class_name, 0)
            color = self.get_class_color(class_name)
            cv2.putText(frame, f"{class_name}: {count}", (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25
        
        cv2.putText(frame, f"Total Buildings: {self.detection_stats['total_unique_buildings']}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def get_class_color(self, class_name: str) -> Tuple[int, int, int]:
        """Get color for class visualization"""
        return DamageConfig.CLASS_COLORS.get(class_name, (255, 255, 255))
    
    def compile_analysis_results(self, timeline: List[Dict]) -> Dict[str, Any]:
        """Compile final analysis results"""
        # Consider only confirmed objects for final analysis
        confirmed_objs = [o for o in self.tracked_objects.values() if o.get("confirmed", False)]
        critical_buildings = [o for o in confirmed_objs if o["class"] == "Global Collapse"]
        moderate_buildings = [o for o in confirmed_objs if o["class"] == "Partial Collapse"]
        safe_buildings = [o for o in confirmed_objs if o["class"] == "Non-Collapse"]

        # Weighted risk score
        weights = DamageConfig.RISK_WEIGHTS
        total = max(len(confirmed_objs), 1)
        weighted_sum = 0.0
        for o in confirmed_objs:
            w = weights.get(o["class"], 0.0)
            weighted_sum += w * float(o.get("avg_confidence", 0.5))
        risk_percentage = (weighted_sum / total) * 100.0

        # Risk level thresholds
        thresholds = DamageConfig.RISK_THRESHOLDS
        if len(critical_buildings) >= thresholds["CRITICAL"]["min_collapsed"] or risk_percentage >= thresholds["CRITICAL"]["min_percentage"]:
            risk_level = "CRITICAL"
        elif risk_percentage >= thresholds["HIGH"]["min_percentage"] or len(moderate_buildings) >= thresholds["HIGH"]["min_moderate"]:
            risk_level = "HIGH"
        elif risk_percentage >= thresholds["MODERATE"]["min_percentage"] or len(moderate_buildings) >= thresholds["MODERATE"]["min_moderate"]:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        return {
            "risk_level": risk_level,
            "critical_buildings": critical_buildings,
            "moderate_buildings": moderate_buildings,
            "safe_buildings": safe_buildings,
            "summary": {
                "total_buildings": len(confirmed_objs),
                "collapsed": len(critical_buildings),
                "partial_damage": len(moderate_buildings),
                "no_damage": len(safe_buildings),
                "risk_percentage": risk_percentage
            }
        }
    
    def create_summary_video(self, frames: List[np.ndarray], original_path: str, fps: float) -> str:
        """Create summary video with annotations"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = DamageConfig.OUTPUT_DIR
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, f"damage_analysis_{timestamp}.mp4")
            
            if frames:
                h, w = frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*DamageConfig.VIDEO_CODEC)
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
            try:
                self.tracker = sv.ByteTrack()
            except TypeError:
                try:
                    self.tracker = sv.ByteTrack(track_thresh=0.25)
                except Exception:
                    self.tracker = sv.ByteTrack()

    def _filter_detections(self, detections: sv.Detections) -> sv.Detections:
        """Filter detections by per-class confidence thresholds."""
        if len(detections) == 0:
            return detections
        try:
            import numpy as np
            cls = np.array(detections.class_id)
            conf = np.array(detections.confidence)
            mask = np.zeros(len(cls), dtype=bool)
            for idx in range(len(cls)):
                c = int(cls[idx])
                if 0 <= c < len(self.class_names):
                    cname = self.class_names[c]
                    th = self.class_conf_thresholds.get(cname, self.default_conf)
                    mask[idx] = conf[idx] >= th
            return detections[mask]
        except Exception:
            return detections