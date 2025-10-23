import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np


def resize_keep_aspect(image: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        return image
    h, w = image.shape[:2]
    if w == target_width:
        return image
    scale = target_width / float(w)
    new_size = (target_width, max(1, int(round(h * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def calculate_motion_coherence(flow: np.ndarray, mag: np.ndarray, min_magnitude: float = 0.5) -> float:
    """
    Calculate motion coherence - how consistent the flow directions are.
    Returns value between 0 (chaotic) and 1 (coherent).
    """
    # Only consider pixels with significant motion
    mask = mag > min_magnitude
    if np.sum(mask) < 10:  # Not enough motion pixels
        return 1.0
    
    # Get flow vectors for significant motion areas
    flow_x = flow[..., 0][mask]
    flow_y = flow[..., 1][mask]
    
    # Calculate angles
    angles = np.arctan2(flow_y, flow_x)
    
    # Calculate circular variance (measure of angular dispersion)
    # Coherent motion will have low circular variance
    cos_sum = np.sum(np.cos(angles))
    sin_sum = np.sum(np.sin(angles))
    n = len(angles)
    
    # Circular variance ranges from 0 (perfectly coherent) to 1 (completely random)
    circular_variance = 1 - np.sqrt(cos_sum**2 + sin_sum**2) / n
    
    # Convert to coherence (1 - variance)
    coherence = 1 - circular_variance
    return max(0.0, min(1.0, coherence))


def analyze_motion_patterns(flow_history: List[np.ndarray], mag_history: List[float]) -> Tuple[float, float]:
    """
    Analyze motion patterns over time to detect characteristics of shaking vs smooth movement.
    Returns (motion_variability, direction_consistency).
    """
    if len(flow_history) < 3 or len(mag_history) < 3:
        return 0.0, 1.0
    
    # Calculate magnitude variability (shaking has high variability)
    mag_array = np.array(mag_history[-10:])  # Look at last 10 frames
    if len(mag_array) > 1:
        mag_variability = np.std(mag_array) / (np.mean(mag_array) + 1e-6)
    else:
        mag_variability = 0.0
    
    # Calculate direction consistency over time
    if len(flow_history) >= 3:
        recent_flows = flow_history[-3:]
        coherences = []
        for flow in recent_flows:
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            coherence = calculate_motion_coherence(flow, mag)
            coherences.append(coherence)
        direction_consistency = np.mean(coherences)
    else:
        direction_consistency = 1.0
    
    return mag_variability, direction_consistency


def estimate_global_motion(flow: np.ndarray, mag: np.ndarray) -> Tuple[float, float]:
    """
    Estimate global camera motion by analyzing dominant flow direction.
    Returns (dominant_magnitude, motion_uniformity).
    """
    # Use only pixels with significant motion
    mask = mag > np.percentile(mag, 70)  # Top 30% of motion
    if np.sum(mask) < 20:
        return 0.0, 1.0
    
    flow_subset = flow[mask]
    
    # Calculate dominant motion vector
    median_flow_x = np.median(flow_subset[:, 0])
    median_flow_y = np.median(flow_subset[:, 1])
    dominant_magnitude = np.sqrt(median_flow_x**2 + median_flow_y**2)
    
    # Calculate how uniform the motion is (deviation from dominant direction)
    flow_x_centered = flow_subset[:, 0] - median_flow_x
    flow_y_centered = flow_subset[:, 1] - median_flow_y
    deviations = np.sqrt(flow_x_centered**2 + flow_y_centered**2)
    
    if dominant_magnitude > 0:
        uniformity = 1.0 - (np.mean(deviations) / dominant_magnitude)
        uniformity = max(0.0, min(1.0, uniformity))
    else:
        uniformity = 1.0
    
    return dominant_magnitude, uniformity


def detect_shaking(
    video_path: str,
    resize_width: int = 640,
    threshold: float = 0.8,
    alpha: float = 0.5,
    min_duration_sec: float = 0.1,
    show: bool = False,
    write_output: bool = False,
    max_frames: int | None = None,
    coherence_threshold: float = 0.3,
    motion_consistency_threshold: float = 0.7,
    enable_motion_filtering: bool = True,
) -> Tuple[List[Tuple[float, float]], int]:
    """
    Detect shaking in a video using Farneback optical flow with motion coherence analysis.

    Args:
        coherence_threshold: Threshold for motion coherence (0-1). Lower = more coherent motion required
        motion_consistency_threshold: Threshold for rejecting smooth camera movements (0-1)
        enable_motion_filtering: Whether to enable motion pattern filtering

    Returns (events, total_frames):
      - events: list of (start_time_sec, end_time_sec) intervals where shaking detected.
      - total_frames: processed frame count.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not fps or fps <= 0:
        # fall back to a reasonable default if unknown
        fps = 30.0

    writer = None
    if write_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # We'll write at the resized resolution
        ret, frame0 = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError("Could not read first frame for output setup.")
        frame0 = resize_keep_aspect(frame0, resize_width)
        h0, w0 = frame0.shape[:2]
        out_path = os.path.splitext(video_path)[0] + "_shake_annotated.mp4"
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w0, h0))
        # Reset capture to beginning
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    prev_gray = None
    ema_score = 0.0
    in_shake = False
    below_count = 0
    events: List[Tuple[int, int]] = []  # frame-index intervals (start, end)
    start_idx = -1
    
    # Motion analysis history
    flow_history: List[np.ndarray] = []
    mag_history: List[float] = []
    motion_history_length = 10

    fb_params = dict(
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_keep_aspect(frame, resize_width)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            prev_gray = gray
            if show:
                cv2.imshow("Shaking Detection", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
            if writer is not None:
                writer.write(frame)
            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
            continue

        # Compute dense optical flow
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, **fb_params)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)

        # Robust global motion magnitude via median
        med_mag = float(np.median(mag))
        
        # Store flow and magnitude history for motion analysis
        flow_history.append(flow.copy())
        mag_history.append(med_mag)
        if len(flow_history) > motion_history_length:
            flow_history.pop(0)
            mag_history.pop(0)

        # Enhanced motion analysis
        is_likely_shaking = True
        motion_coherence = 1.0
        motion_variability = 0.0
        direction_consistency = 1.0
        global_motion_mag = 0.0
        motion_uniformity = 1.0
        
        if enable_motion_filtering and len(flow_history) >= 3:
            # Calculate motion coherence (how chaotic vs coherent the motion is)
            motion_coherence = calculate_motion_coherence(flow, mag)
            
            # Analyze motion patterns over time
            motion_variability, direction_consistency = analyze_motion_patterns(flow_history, mag_history)
            
            # Estimate global camera motion
            global_motion_mag, motion_uniformity = estimate_global_motion(flow, mag)
            
            # Determine if motion characteristics suggest shaking vs smooth camera movement
            # Shaking characteristics: low coherence, high variability, low consistency
            # Smooth movement characteristics: high coherence, low variability, high consistency
            
            coherence_score = 1.0 - motion_coherence  # Higher = more chaotic (shake-like)
            variability_score = min(1.0, motion_variability)  # Higher = more variable (shake-like)
            consistency_score = 1.0 - direction_consistency  # Higher = less consistent (shake-like)
            
            # Combined shake likelihood score
            shake_score = (coherence_score + variability_score + consistency_score) / 3.0
            
            # Additional check: if motion is very uniform and has high magnitude, likely smooth camera movement
            if motion_uniformity > motion_consistency_threshold and global_motion_mag > med_mag * 0.8:
                is_likely_shaking = False
            elif shake_score < coherence_threshold:
                is_likely_shaking = False

        # Exponential moving average to smooth noise
        if frame_idx == 1:  # Changed from 0 since we now start from frame 1
            ema_score = med_mag
        else:
            ema_score = alpha * med_mag + (1.0 - alpha) * ema_score

        # Determine shaking state (now incorporating motion analysis)
        motion_threshold = threshold
        if not in_shake and ema_score > motion_threshold and is_likely_shaking:
            in_shake = True
            start_idx = frame_idx
            below_count = 0
        elif in_shake:
            # Hysteresis: require score to drop well below threshold for a few frames
            # Also consider motion characteristics
            below_threshold = ema_score < motion_threshold * 0.8
            not_shaking_motion = enable_motion_filtering and not is_likely_shaking
            
            if below_threshold or not_shaking_motion:
                below_count += 1
            else:
                below_count = 0

            if below_count >= max(2, int(round(0.1 * fps))):
                # End shake
                end_idx = frame_idx
                # Enforce min duration
                if (end_idx - start_idx) / fps >= min_duration_sec:
                    events.append((start_idx, end_idx))
                in_shake = False
                start_idx = -1
                below_count = 0

        # Visualization/annotation
        if show or writer is not None:
            annotated = frame.copy()
            color = (0, 0, 255) if in_shake else (0, 200, 0)
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1] - 1, annotated.shape[0] - 1), color, 2)
            
            # Main info
            cv2.putText(
                annotated,
                f"med|EMA mag: {med_mag:.2f} | {ema_score:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            
            # Motion analysis info
            if enable_motion_filtering and len(flow_history) >= 3:
                cv2.putText(
                    annotated,
                    f"Coherence: {motion_coherence:.2f} | Uniformity: {motion_uniformity:.2f}",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    f"Variability: {motion_variability:.2f} | Consistency: {direction_consistency:.2f}",
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                
                # Motion classification
                motion_type = "SMOOTH MOTION" if not is_likely_shaking else "CHAOTIC MOTION"
                motion_color = (0, 255, 255) if not is_likely_shaking else (255, 0, 255)
                cv2.putText(
                    annotated,
                    motion_type,
                    (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    motion_color,
                    2,
                    cv2.LINE_AA,
                )
            
            if in_shake:
                cv2.putText(
                    annotated,
                    "SHAKING DETECTED",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            if show:
                cv2.imshow("Shaking Detection", annotated)
                # Press ESC to exit early
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            if writer is not None:
                writer.write(annotated)

        prev_gray = gray
        frame_idx += 1

        if max_frames is not None and frame_idx >= max_frames:
            break

    # If ended while still in shake, close it
    if in_shake and start_idx >= 0:
        end_idx = frame_idx
        if (end_idx - start_idx) / fps >= min_duration_sec:
            events.append((start_idx, end_idx))

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    # Convert frame intervals to time intervals
    time_events = [
        (round(s / fps, 3), round(e / fps, 3)) for (s, e) in events
    ]
    return time_events, frame_idx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect shaking in a video via optical flow (OpenCV Farneback)")
    p.add_argument("--video", type=str, default="demo-shaking.mp4", help="Path to input video")
    p.add_argument("--resize-width", type=int, default=640, help="Resize width for processing (keep aspect)")
    p.add_argument("--threshold", type=float, default=1.2, help="EMA median flow magnitude threshold (px/frame)")
    p.add_argument("--alpha", type=float, default=0.3, help="EMA smoothing factor [0,1]")
    p.add_argument("--min-duration", type=float, default=0.3, help="Minimum shaking duration to report (sec)")
    p.add_argument("--show", action="store_true", help="Show live annotated preview (ESC to quit)")
    p.add_argument("--write-output", action="store_true", help="Write annotated MP4 next to the input video")
    p.add_argument("--max-frames", type=int, default=None, help="Process at most this many frames (debug)")
    
    # Motion filtering parameters
    p.add_argument("--coherence-threshold", type=float, default=0.3, 
                   help="Motion coherence threshold (0-1, lower = more coherent motion required)")
    p.add_argument("--motion-consistency-threshold", type=float, default=0.7,
                   help="Motion consistency threshold (0-1, higher = stricter smooth motion detection)")
    p.add_argument("--disable-motion-filtering", action="store_true",
                   help="Disable motion pattern filtering (use basic magnitude-only detection)")
    
    # Preset configurations
    p.add_argument("--cctv-mode", action="store_true", 
                   help="Use CCTV-optimized settings: threshold=0.8, alpha=0.5, min-duration=0.1")
    p.add_argument("--drone-filter", action="store_true",
                   help="Use drone-filtering settings: threshold=2.5, alpha=0.2, min-duration=0.5")
    p.add_argument("--camera-aware", action="store_true",
                   help="Use camera-movement-aware settings: enhanced motion filtering, higher coherence threshold")
    
    return p.parse_args()


def main() -> int:
    args = parse_args()
    
    # Apply preset configurations
    if args.cctv_mode:
        args.threshold = 0.8
        args.alpha = 0.5
        args.min_duration = 0.1
        print("Using CCTV-optimized settings for vibration/shake detection")
    elif args.drone_filter:
        args.threshold = 2.5
        args.alpha = 0.2
        args.min_duration = 0.5
        print("Using drone-filtering settings to ignore smooth movements")
    elif args.camera_aware:
        args.threshold = 1.0
        args.alpha = 0.3
        args.min_duration = 0.2
        args.coherence_threshold = 0.4
        args.motion_consistency_threshold = 0.8
        print("Using camera-movement-aware settings for better distinction between shaking and camera movement")
    
    if not os.path.exists(args.video):
        print(f"Input video not found: {args.video}")
        return 2

    try:
        events, total = detect_shaking(
            video_path=args.video,
            resize_width=args.resize_width,
            threshold=args.threshold,
            alpha=args.alpha,
            min_duration_sec=args.min_duration,
            show=args.show,
            write_output=args.write_output,
            max_frames=args.max_frames,
            coherence_threshold=args.coherence_threshold,
            motion_consistency_threshold=args.motion_consistency_threshold,
            enable_motion_filtering=not args.disable_motion_filtering,
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1

    print("=== Shaking Detection Summary ===")
    filtering_status = "enabled" if not args.disable_motion_filtering else "disabled"
    print(f"Settings: threshold={args.threshold}, alpha={args.alpha}, min_duration={args.min_duration}s")
    print(f"Motion filtering: {filtering_status} (coherence_threshold={args.coherence_threshold}, consistency_threshold={args.motion_consistency_threshold})")
    
    if events:
        for i, (s, e) in enumerate(events, start=1):
            print(f"Event {i}: {s:.3f}s -> {e:.3f}s (duration {(e - s):.3f}s)")
        total_dur = sum(e - s for s, e in events)
        print(f"Total shaking time: {total_dur:.3f}s across {len(events)} event(s)")
    else:
        print("No shaking events detected with current threshold.")
    print(f"Processed frames: {total}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
