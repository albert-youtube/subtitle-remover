#!/usr/bin/env python3
"""
SubClear v3 — Flask server with LaMa AI + OpenCV inpainting
"""
import os, sys, uuid, json, threading, time, subprocess, shutil, tempfile
import cv2
import cv2
import numpy as np
import base64
from PIL import Image

# ──────────────────────────────────────────────────────────
# LaMa AI model (iopaint) — lazy-loaded on first use
# ──────────────────────────────────────────────────────────
_lama_model = None
_lama_lock  = threading.Lock()
LAMA_AVAILABLE = False

try:
    import torch
    from iopaint.model_manager import ModelManager
    from iopaint.schema import InpaintRequest, HDStrategy, LDMSampler
    LAMA_AVAILABLE = True
    print("  ✅ iopaint (LaMa) available")
except ImportError:
    print("  ⚠️  iopaint not installed — LaMa AI disabled (pip install iopaint)")

def get_lama_model():
    """Lazy-load and cache the LaMa model (thread-safe)."""
    global _lama_model
    if _lama_model is not None:
        return _lama_model
    with _lama_lock:
        if _lama_model is None:
            print("[LaMa] Loading model (first use — may download ~200 MB)...")
            device = "cuda" if (LAMA_AVAILABLE and hasattr(__import__('torch'),'cuda') and __import__('torch').cuda.is_available()) else "cpu"
            _lama_model = ModelManager(name="lama", device=device)
            print(f"[LaMa] Model loaded on {device}")
    return _lama_model
from flask import Flask, request, jsonify, send_file, Response, send_from_directory

app = Flask(__name__, static_folder='.', static_url_path='')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, 'jobs')
os.makedirs(JOBS_DIR, exist_ok=True)

# Extend PATH so we find ffmpeg/ffprobe on macOS (Homebrew etc.)
EXTRA_PATHS = ['/usr/local/bin', '/opt/homebrew/bin', '/opt/local/bin', '/usr/bin', '/bin']
for p in EXTRA_PATHS:
    if p not in os.environ.get('PATH', ''):
        os.environ['PATH'] = p + ':' + os.environ.get('PATH', '')

def find_bin(name):
    # Direct path check first (most reliable)
    for p in EXTRA_PATHS:
        full = os.path.join(p, name)
        if os.path.isfile(full) and os.access(full, os.X_OK):
            return full
    return shutil.which(name)

FFMPEG  = find_bin('ffmpeg')
FFPROBE = find_bin('ffprobe')
print(f"  ffmpeg:  {FFMPEG}")
print(f"  ffprobe: {FFPROBE}")

# job_id -> {"progress": 0-100, "status": "...", "done": bool, "error": null|str}
jobs = {}

# ──────────────────────────────────────────────────────────
# Serve static files
# ──────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/ffmpeg/<path:filename>')
def ffmpeg_static(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'ffmpeg'), filename)

# ──────────────────────────────────────────────────────────
# Probe video info
# ──────────────────────────────────────────────────────────
def probe_video(path):
    """Return (width, height, fps, duration, has_audio) via ffprobe"""
    cmd = [
        FFPROBE, '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', path
    ]
    out = subprocess.check_output(cmd)
    info = json.loads(out)
    w = h = fps = dur = 0
    has_audio = False
    for s in info.get('streams', []):
        if s.get('codec_type') == 'video' and not w:
            w = s.get('width', 0)
            h = s.get('height', 0)
            fps_str = s.get('r_frame_rate', '25/1')
            try:
                n, d = fps_str.split('/')
                fps = float(n) / float(d)
            except:
                fps = 25.0
            dur = float(s.get('duration', info.get('format', {}).get('duration', 0)))
        if s.get('codec_type') == 'audio':
            has_audio = True
    return w, h, fps, dur, has_audio

# ──────────────────────────────────────────────────────────
# Inpainting helpers
# ──────────────────────────────────────────────────────────
def build_mask(frame_h, frame_w, regions):
    """Build a binary mask: white = region to remove"""
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    for r in regions:
        x, y, w, h = int(r['x']), int(r['y']), int(r['w']), int(r['h'])
        # Clamp to frame boundaries
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)
        mask[y1:y2, x1:x2] = 255
    return mask

def inpaint_frame_lama(frame, mask, radius=7):
    """LaMa AI inpainting — best quality, neural network-based."""
    model = get_lama_model()
    # Convert to RGB numpy; mask is expected as 2D [H, W] natively
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    req = InpaintRequest(
        hd_strategy=HDStrategy.CROP,
        hd_strategy_crop_margin=32, # Minimum context needed to reconstruct
        hd_strategy_crop_trigger_size=100,
        hd_strategy_resize_limit=384, # HUGE SPEEDUP: The cropped box will be resized down to this max dimension before entering the heavy neural net, then scaled back up exactly. Since it's just filling a hole, visual loss is negligible but speed is 5x faster.
    )
    result_bgr = model(img_rgb, mask, req)
    return result_bgr

def inpaint_frame_telea(frame, mask, radius=5):
    """OpenCV Telea fast-marching inpainting — much better than delogo"""
    return cv2.inpaint(frame, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)

def inpaint_frame_ns(frame, mask, radius=5):
    """OpenCV Navier-Stokes inpainting — better for smoother regions"""
    return cv2.inpaint(frame, mask, inpaintRadius=radius, flags=cv2.INPAINT_NS)

def inpaint_frame_multipass(frame, mask, radius=7):
    """Multi-pass: NS then TELEA — best quality for complex backgrounds"""
    # Dilate mask slightly to catch anti-aliased edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_d = cv2.dilate(mask, kernel, iterations=2)
    # First pass: NS (good at smooth gradients)
    result = cv2.inpaint(frame, mask_d, inpaintRadius=radius, flags=cv2.INPAINT_NS)
    # Second pass: Telea refine
    result = cv2.inpaint(result, mask_d, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return result

INPAINT_METHODS = {
    'lama':      inpaint_frame_lama,
    'multipass': inpaint_frame_multipass,
    'telea':     inpaint_frame_telea,
    'ns':        inpaint_frame_ns,
}

# ──────────────────────────────────────────────────────────
# Processing pipeline
# ──────────────────────────────────────────────────────────
def process_job(job_id, input_path, params, mask_path=None):
    job = jobs[job_id]
    work_dir = os.path.dirname(input_path)

    try:
        regions = params.get('regions', [])
        # Use lama if available, fallback to multipass
        default_method = 'lama' if LAMA_AVAILABLE else 'multipass'
        method = params.get('method', default_method)
        # If lama requested but not available, fallback
        if method == 'lama' and not LAMA_AVAILABLE:
            method = 'multipass'
        inpaint_radius = int(params.get('radius', 7))
        preview_secs = params.get('preview_secs', None)
        crf = params.get('crf', 18)
        mode = params.get('mode', 'hard')  # 'soft' or 'hard'

        inpaint_fn = INPAINT_METHODS.get(method, inpaint_frame_multipass)

        job['status'] = 'Probing video...'
        job['progress'] = 2

        vw, vh, fps, dur, has_audio = probe_video(input_path)
        if not vw:
            raise RuntimeError("Could not read video metadata")

        output_path = os.path.join(work_dir, 'output.mp4')

        # ── SOFT subtitle removal ──────────────────────────
        if mode == 'soft':
            job['status'] = 'Removing embedded subtitle tracks...'
            job['progress'] = 10
            ext = os.path.splitext(input_path)[1]
            out_ext = ext if ext in ('.mp4', '.mkv') else '.mp4'
            soft_out = os.path.join(work_dir, 'output' + out_ext)
            cmd = [
                FFMPEG, '-y', '-i', input_path,
                '-map', '0', '-map', '-0:s',
                '-c', 'copy', soft_out
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            job['output_path'] = soft_out
            job['progress'] = 100
            job['status'] = 'Done'
            job['done'] = True
            return

        # ── HARD subtitle inpainting ───────────────────────
        if mask_path and os.path.exists(mask_path):
            # Load user-drawn mask from frontend
            loaded_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if loaded_mask is not None:
                shape_h, shape_w = loaded_mask.shape
                if shape_h != vh or shape_w != vw:
                    loaded_mask = cv2.resize(loaded_mask, (vw, vh), interpolation=cv2.INTER_NEAREST)
                _, mask = cv2.threshold(loaded_mask, 127, 255, cv2.THRESH_BINARY)
            else:
                raise RuntimeError("Invalid mask image provided")
        else:
            if not regions:
                raise RuntimeError("No mask or regions specified for hard-coded removal")
            mask = build_mask(vh, vw, regions)

        frames_dir = os.path.join(work_dir, 'frames')
        out_frames_dir = os.path.join(work_dir, 'out_frames')
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(out_frames_dir, exist_ok=True)

        # Step 1: Extract audio
        audio_path = os.path.join(work_dir, 'audio.aac')
        if has_audio:
            job['status'] = 'Extracting audio...'
            job['progress'] = 5
            t_arg = ['-t', str(preview_secs)] if preview_secs else []
            subprocess.run(
                [FFMPEG, '-y', '-i', input_path] + t_arg +
                ['-vn', '-acodec', 'copy', audio_path],
                capture_output=True
            )

        # Step 2: Extract frames
        job['status'] = 'Extracting frames...'
        job['progress'] = 10
        t_arg = ['-t', str(preview_secs)] if preview_secs else []
        subprocess.run(
            [FFMPEG, '-y', '-i', input_path] + t_arg +
            ['-q:v', '2', os.path.join(frames_dir, '%08d.jpg')],
            check=True, capture_output=True
        )

        frame_files = sorted(os.listdir(frames_dir))
        total = len(frame_files)
        if total == 0:
            raise RuntimeError("No frames extracted from video")

        job['status'] = f'Inpainting {total} frames ({method})...'

        # Step 3: Inpaint frames
        for i, fname in enumerate(frame_files):
            if job.get('cancelled'):
                job['status'] = 'Cancelled by user.'
                job['done'] = True
                return
                
            frame = cv2.imread(os.path.join(frames_dir, fname))
            if frame is None:
                continue
            result = inpaint_fn(frame, mask, inpaint_radius)
            cv2.imwrite(os.path.join(out_frames_dir, fname), result, [cv2.IMWRITE_JPEG_QUALITY, 97])

            progress = 10 + int((i + 1) / total * 75)
            if i % 5 == 0 or i == total - 1:
                job['progress'] = progress
                job['status'] = f'Inpainting frame {i+1}/{total} ({method})...'
                # Render a live preview frame (resize for speed/bandwidth)
                h, w = result.shape[:2]
                scale = 480 / max(h, w) if max(h, w) > 480 else 1.0
                if scale < 1.0:
                    preview_frame = cv2.resize(result, (int(w*scale), int(h*scale)))
                else:
                    preview_frame = result
                _, buffer = cv2.imencode('.jpg', preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                job['last_frame'] = base64.b64encode(buffer).decode('utf-8')

        # Step 4: Re-encode
        job['status'] = 'Encoding output video...'
        job['progress'] = 86

        video_only = os.path.join(work_dir, 'video_only.mp4')
        subprocess.run([
            FFMPEG, '-y',
            '-framerate', str(fps),
            '-i', os.path.join(out_frames_dir, '%08d.jpg'),
            '-c:v', 'libx264',
            '-crf', str(crf),
            '-preset', 'slow',
            '-pix_fmt', 'yuv420p',
            video_only
        ], check=True, capture_output=True)

        # Step 5: Mux audio
        job['status'] = 'Muxing audio...'
        job['progress'] = 95

        if has_audio and os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            subprocess.run([
                FFMPEG, '-y',
                '-i', video_only,
                '-i', audio_path,
                '-c', 'copy',
                '-shortest',
                output_path
            ], check=True, capture_output=True)
        else:
            shutil.copy(video_only, output_path)

        job['output_path'] = output_path
        job['progress'] = 100
        job['status'] = 'Done'
        job['done'] = True

    except Exception as e:
        job['error'] = str(e)
        job['status'] = f'Error: {e}'
        job['done'] = True
        print(f"[Job {job_id}] Error: {e}", file=sys.stderr)
        import traceback; traceback.print_exc()
    finally:
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
        except:
            pass

# ──────────────────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────────────────
@app.route('/api/process', methods=['POST'])
def api_process():
    if 'video' not in request.files:
        return jsonify(error='No video file'), 400

    video_file = request.files['video']
    params_raw = request.form.get('params', '{}')
    try:
        params = json.loads(params_raw)
    except:
        params = {}

    # Save uploaded video and mask to job dir
    job_id = str(uuid.uuid4())
    work_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(work_dir, exist_ok=True)
    
    ext = os.path.splitext(video_file.filename)[1] or '.mp4'
    input_path = os.path.join(work_dir, f'input{ext}')
    video_file.save(input_path)

    mask_file = request.files.get('mask')
    mask_path = None
    if mask_file:
        mask_path = os.path.join(work_dir, 'mask.png')
        mask_file.save(mask_path)
    elif params.get('mask_base64'):
        # Fallback if sent as base64 string in params
        mask_path = os.path.join(work_dir, 'mask.png')
        b64_data = params['mask_base64'].split(',')[1] if ',' in params['mask_base64'] else params['mask_base64']
        with open(mask_path, 'wb') as f:
            f.write(base64.b64decode(b64_data))

    jobs[job_id] = {
        'progress': 0,
        'status': 'Queued...',
        'done': False,
        'error': None,
        'output_path': None,
        'last_frame': None
    }

    t = threading.Thread(target=process_job, args=(job_id, input_path, params, mask_path), daemon=True)
    t.start()

    return jsonify(job_id=job_id)

@app.route('/api/progress/<job_id>')
def api_progress(job_id):
    def gen():
        while True:
            job = jobs.get(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                return
            yield f"data: {json.dumps({'progress': job['progress'], 'status': job['status'], 'done': job['done'], 'error': job['error'], 'last_frame': job.get('last_frame')})}\n\n"
            if job['done']:
                return
            time.sleep(0.5)
    return Response(gen(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

@app.route('/api/download/<job_id>')
def api_download(job_id):
    job = jobs.get(job_id)
    if not job or not job.get('output_path'):
        return jsonify(error='Not ready'), 404
    path = job['output_path']
    if not os.path.exists(path):
        return jsonify(error='File not found'), 404
    return send_file(path, mimetype='video/mp4',
                     as_attachment=True,
                     download_name=f'subclear_{job_id[:8]}.mp4')

@app.route('/api/cancel/<job_id>', methods=['POST'])
def api_cancel(job_id):
    job = jobs.get(job_id)
    if job:
        job['cancelled'] = True
        return jsonify(success=True)
    return jsonify(error='Job not found'), 404

@app.route('/api/status')
def api_status():
    return jsonify(
        ready=bool(FFMPEG and FFPROBE),
        ffmpeg=bool(FFMPEG),
        ffprobe=bool(FFPROBE),
        ffmpeg_path=FFMPEG,
        lama_available=LAMA_AVAILABLE,
        opencv=True
    )

# ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    PORT = 8765
    print(f"✅ SubClear v3 server started!")
    print(f"🤖 LaMa AI: {'ENABLED' if LAMA_AVAILABLE else 'DISABLED (pip install iopaint)'}")
    print(f"🌐 Open: http://localhost:{PORT}")
    print(f"   Press Ctrl+C to stop.\n")
    app.run(host='0.0.0.0', port=PORT, debug=False, threaded=True)
