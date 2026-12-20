from flask import Flask, request, jsonify, send_from_directory, render_template_string
import smtplib
from email.message import EmailMessage
import cv2
import os
from face_detection import FaceDetectionSystem
import threading
import time
import uuid
from typing import Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

app = Flask(__name__)
jobs: Dict[str, dict] = {}
jobs_lock = threading.Lock()
job_events: Dict[str, threading.Event] = {}
# Store latest encoded live frames in memory to avoid ERR_CONTENT_LENGTH_MISMATCH
live_frames: Dict[str, bytes] = {}
live_frames_lock = threading.Lock()

def send_email(to_email: str, subject: str, body: str, attachment_path: str | None = None) -> dict:
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT") or 587)
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASS")
    from_email = os.getenv("FROM_EMAIL") or (user or "")

    # Email is optional: skip cleanly when SMTP is not configured.
    if not host or not user or not password:
        return {"ok": False, "error": "SMTP not configured"}

    msg = EmailMessage()
    msg["From"] = from_email
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        # Attach image if exists
        if attachment_path and os.path.exists(attachment_path):
            with open(attachment_path, "rb") as f:
                data = f.read()

            msg.add_attachment(
                data,
                maintype="image",
                subtype="jpeg",
                filename=os.path.basename(attachment_path),
            )

        # Connect to SMTP server
        with smtplib.SMTP(host, port) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)

        return {"ok": True}

    except Exception as e:
        # Never log credentials, SMTP settings or recipient addresses.
        return {"ok": False, "error": str(e)}

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.get("/old")
def index():
    return "Deprecated"
    """
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>Face Detection</title>"
        "<style>"
        ":root{--bg:#0f172a;--card:#111827;--muted:#9ca3af;--text:#e5e7eb;--pri:#4f46e5;--pri-hover:#4338ca;--success:#22c55e;--error:#ef4444}"
        "*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,Ubuntu,sans-serif;background:var(--bg);color:var(--text)}"
        ".wrap{max-width:1100px;margin:0 auto;padding:24px}header{display:flex;align-items:center;justify-content:space-between;padding:24px 0}"
        ".brand{font-weight:700;font-size:20px;letter-spacing:.4px}"
        ".grid{display:grid;grid-template-columns:repeat(2,1fr);gap:24px} @media(max-width:900px){.grid{grid-template-columns:1fr}}"
        ".card{background:var(--card);border-radius:16px;padding:20px;box-shadow:0 8px 24px rgba(0,0,0,.35)}.card h2{margin:0 0 12px 0;font-size:18px}"
        ".muted{color:var(--muted);font-size:13px}label{display:block;margin:10px 0 6px}input[type=file]{width:100%;padding:10px;background:#0b1220;color:var(--text);border:1px solid #1f2937;border-radius:10px}"
        ".btn{appearance:none;border:0;background:var(--pri);color:#fff;border-radius:12px;padding:10px 14px;font-weight:600;cursor:pointer}"
        ".btn:disabled{opacity:.6;cursor:not-allowed}.btn:hover{background:var(--pri-hover)}"
        "#progress{margin-top:16px;background:#0b1220;border-radius:10px;overflow:hidden;height:12px}#progress .bar{height:100%;width:0;background:var(--success);transition:width .3s}"
        "#progress .txt{margin-top:6px;font-size:12px;color:var(--muted)}"
        ".alert{display:none;margin-top:12px;background:rgba(239,68,68,.15);color:#fecaca;border:1px solid rgba(239,68,68,.4);padding:10px;border-radius:10px}"
        ".preview{margin-top:10px;border:1px dashed #334155;border-radius:10px;padding:10px;display:flex;gap:10px;align-items:center}"
        ".preview img{max-height:80px;border-radius:8px}"
        "#result{margin-top:20px}.panel{margin-top:24px;background:#0b1220;border:1px solid #1f2937;border-radius:16px;padding:16px}"
        "footer{margin-top:24px;color:var(--muted);font-size:12px;text-align:center}"
        "</style></head><body><div class=\"wrap\"><header><div class=\"brand\">DeepFace Detection</div></header>"
        "<div class=\"grid\">"
        "<div class=\"card\"><h2>Image Detection</h2><div class=\"muted\">Upload reference and target image</div>"
        "<form id=\"imgForm\"><label>Reference image<input type=\"file\" name=\"reference\" accept=\"image/*\" required></label>"
        "<label>Target image<input type=\"file\" name=\"target\" accept=\"image/*\" required></label>"
        "<div class=\"preview\" id=\"imgPreview\"></div><button class=\"btn\" type=\"submit\">Verify</button></form></div>"
        "<div class=\"card\"><h2>Video Detection</h2><div class=\"muted\">Upload reference image and a video</div>"
        "<form id=\"vidForm\"><label>Reference image<input type=\"file\" name=\"reference\" accept=\"image/*\" required></label>"
        "<label>Target video<input type=\"file\" name=\"video\" accept=\"video/*\" required></label>"
        "<div class=\"preview\" id=\"vidPreview\"></div><button class=\"btn\" type=\"submit\">Verify Video</button></form></div>"
        "</div><div id=\"progress\"><div class=\"bar\"></div></div><div class=\"txt\" id=\"pTxt\"></div><div class=\"alert\" id=\"alert\"></div>"
        "<div id=\"result\"></div><div class=\"panel\"><h3 style=\"margin:0 0 8px 0\">Response</h3><pre id=\"log\" style=\"white-space:pre-wrap\"></pre></div><footer>Powered by DeepFace • VGG-Face + OpenCV</footer></div>"
        "<script>const imgForm=document.getElementById('imgForm');const vidForm=document.getElementById('vidForm');const bar=document.querySelector('#progress .bar');const pTxt=document.getElementById('pTxt');const alertBox=document.getElementById('alert');const res=document.getElementById('result');const log=document.getElementById('log');function setProgress(v,s){bar.style.width=(v||0)+'%';pTxt.textContent=s||''}function setAlert(t){alertBox.textContent=t||'';alertBox.style.display=t?'block':'none'}function disable(form,flag){form.querySelector('button').disabled=flag}function previewImage(input,box){box.innerHTML='';if(input.files&&input.files[0]){const r=new FileReader();r.onload=()=>{const i=document.createElement('img');i.src=r.result;box.appendChild(i)};r.readAsDataURL(input.files[0])}}function previewVideo(input,box){box.innerHTML='';if(input.files&&input.files[0]){const p=document.createElement('div');p.textContent=input.files[0].name;box.appendChild(p)}}async function poll(job){let done=false;while(!done){await new Promise(r=>setTimeout(r,500));const s=await fetch('/status/'+job);const j=await s.json();setProgress(j.progress||0,j.status||'');done=!!j.done;if(j.error){setAlert('Error: '+j.error);break}}const r=await fetch('/result/'+job);const data=await r.json();log.textContent=JSON.stringify(data,null,2);res.innerHTML='';if(data.output_url){const img=document.createElement('img');img.src=data.output_url;img.style.maxWidth='100%';res.appendChild(img);if(data.timestamp){const p=document.createElement('p');p.textContent='Timestamp: '+data.timestamp;res.appendChild(p)}}}
        "imgForm.addEventListener('change',(e)=>{const t=e.target;if(t.name==='reference'||t.name==='target'){previewImage(t,document.getElementById('imgPreview'))}});vidForm.addEventListener('change',(e)=>{const t=e.target;if(t.name==='reference'||t.name==='video'){previewVideo(t,document.getElementById('vidPreview'))}});"
        "imgForm.addEventListener('submit',async(e)=>{e.preventDefault();setAlert('');setProgress(0,'Starting...');disable(imgForm,true);const fd=new FormData(imgForm);const res=await fetch('/verify/start',{method:'POST',body:fd});const j=await res.json();if(!j.job_id){setAlert('Error starting job');disable(imgForm,false);return}await poll(j.job_id);disable(imgForm,false)});"
        "vidForm.addEventListener('submit',async(e)=>{e.preventDefault();setAlert('');setProgress(0,'Starting video...');disable(vidForm,true);const fd=new FormData(vidForm);const res=await fetch('/verify_video/start',{method:'POST',body:fd});const j=await res.json();if(!j.job_id){setAlert('Error starting job');disable(vidForm,false);return}await poll(j.job_id);disable(vidForm,false)});"
        </script></body></html>"
    """

@app.get("/")
def ui_index():
    return send_from_directory(os.path.dirname(__file__), "fac.html")

@app.get("/output/<path:filename>")
def serve_output(filename: str):
    return send_from_directory("output", filename)

@app.post("/verify")
def verify():
    model = "VGG-Face"
    detector = "opencv"
    ref_file = request.files.get("reference")
    tgt_file = request.files.get("target")
    if not ref_file or not tgt_file:
        return jsonify({"error": "reference and target files are required"}), 400
    os.makedirs("output", exist_ok=True)
    os.makedirs("output/uploads", exist_ok=True)
    ref_path = os.path.join("output", "uploads", "reference.jpg")
    tgt_path = os.path.join("output", "uploads", "target.jpg")
    ref_file.save(ref_path)
    tgt_file.save(tgt_path)
    system = FaceDetectionSystem(model_name=model, detector_backend=detector)
    if not system.load_reference_image(ref_path):
        return jsonify({"error": "failed to process reference image"}), 400
    matches = system.find_person_in_image(tgt_path)
    output_img = os.path.join("output", "detection_result.jpg")
    if matches:
        system.visualize_results(tgt_path, matches, output_img, show=False)
    data = {"matches": matches}
    if matches:
        data["output_url"] = "/output/detection_result.jpg"
    return jsonify(data)

@app.post("/verify/start")
def verify_start():
    ref_file = request.files.get("reference")
    tgt_file = request.files.get("target")
    if not ref_file or not tgt_file:
        return jsonify({"error": "reference and target files are required"}), 400
    person = {
        "name": request.form.get("name"),
        "age": request.form.get("age"),
        "gender": request.form.get("gender"),
        "last_seen": request.form.get("last_seen"),
        "description": request.form.get("description"),
        "email": request.form.get("email"),
    }
    job_id = uuid.uuid4().hex
    job_dir = os.path.join("output", "uploads", job_id)
    os.makedirs(job_dir, exist_ok=True)
    ref_path = os.path.join(job_dir, "reference.jpg")
    tgt_path = os.path.join(job_dir, "target.jpg")
    ref_file.save(ref_path)
    tgt_file.save(tgt_path)
    with jobs_lock:
        jobs[job_id] = {"progress": 5, "status": "Files uploaded", "done": False, "person": person}
    threading.Thread(target=_process_job, args=(job_id, ref_path, tgt_path), daemon=True).start()
    return jsonify({"job_id": job_id})

@app.get("/status/<job_id>")
def status(job_id: str):
    with jobs_lock:
        info = jobs.get(job_id)
    if not info:
        return jsonify({"error": "unknown job"}), 404
    return jsonify(info)

@app.get("/result/<job_id>")
def result(job_id: str):
    with jobs_lock:
        info = jobs.get(job_id)
    if not info:
        return jsonify({"error": "unknown job"}), 404
    if not info.get("done"):
        return jsonify({"error": "not ready"}), 409
    return jsonify({
        "matches": info.get("matches", []),
        "output_url": info.get("output_url"),
        "timestamp": info.get("timestamp"),
        "email_sent": info.get("email_sent"),
        "recipient_email": info.get("recipient_email"),
        "email_error": info.get("email_error"),
    })

def _update(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)

def _process_job(job_id: str, ref_path: str, tgt_path: str):
    person = {}
    try:
        with jobs_lock:
            person = jobs.get(job_id, {}).get("person", {})
        
        name = person.get("name") or "Unknown"
        _update(job_id, progress=10, status="Loading reference")
        system = FaceDetectionSystem(model_name="VGG-Face", detector_backend="opencv")
        if not system.load_reference_image(ref_path):
            _update(job_id, status="Failed to process reference", done=True, error="reference error")
            return
        _update(job_id, progress=30, status="Detecting faces in target")
        matches = []
        faces = []
        try:
            faces = []
        except Exception:
            faces = []
        _update(job_id, progress=40, status="Verifying faces")
        matches = system.find_person_in_image(tgt_path)
        steps = max(1, len(matches))
        for i in range(steps):
            pct = 40 + int(50 * (i + 1) / steps)
            _update(job_id, progress=pct, status=f"Verifying face {i+1}/{steps}")
            time.sleep(0.05)
        output_img = os.path.join("output", job_id + "_detection_result.jpg")
        _update(job_id, progress=95, status="Rendering output")
        if matches:
            system.visualize_results(tgt_path, matches, output_img, show=False)
        email_sent = None
        recipient_email = None
        email_error = None

        if matches:
            recipient_email = person.get("email")

            if recipient_email:
                subject = "Positive Match Detected"
                
                body_lines = [
                    "A positive match was detected.",
                    f"Name: {name}",
                    f"Age: {person.get('age') or ''}",
                    f"Gender: {person.get('gender') or ''}",
                    f"Last Seen: {person.get('last_seen') or ''}",
                    f"Description: {person.get('description') or ''}",
                ]

                body = "\n".join(body_lines)

                res = send_email(
                    recipient_email,
                    subject,
                    body,
                    output_img
                )

                email_sent = res.get("ok")
                email_error = res.get("error")
        
        _update(job_id, progress=100, status="Completed", done=True, matches=matches, output_url=("/output/" + os.path.basename(output_img)) if matches else None, email_sent=email_sent, recipient_email=recipient_email, email_error=email_error)
    except Exception as e:
        _update(job_id, status="Error", done=True, error=str(e))

@app.post("/verify_video/start")
def verify_video_start():
    ref_file = request.files.get("reference")
    vid_file = request.files.get("video")
    if not ref_file or not vid_file:
        return jsonify({"error": "reference and video files are required"}), 400
    person = {
        "name": request.form.get("name"),
        "age": request.form.get("age"),
        "gender": request.form.get("gender"),
        "last_seen": request.form.get("last_seen"),
        "description": request.form.get("description"),
        "email": request.form.get("email"),
    }
    job_id = uuid.uuid4().hex
    job_dir = os.path.join("output", "uploads", job_id)
    os.makedirs(job_dir, exist_ok=True)
    ref_path = os.path.join(job_dir, "reference.jpg")
    vid_path = os.path.join(job_dir, "target.mp4")
    ref_file.save(ref_path)
    vid_file.save(vid_path)
    with jobs_lock:
        jobs[job_id] = {"progress": 5, "status": "Files uploaded", "done": False, "person": person}
    threading.Thread(target=_process_video_job, args=(job_id, ref_path, vid_path), daemon=True).start()
    return jsonify({"job_id": job_id})

def _process_video_job(job_id: str, ref_path: str, vid_path: str):
    person = {}
    try:
        with jobs_lock:
            person = jobs.get(job_id, {}).get("person", {})
        
        name = person.get("name") or "Unknown"
        _update(job_id, progress=10, status="Loading reference")
        system = FaceDetectionSystem(model_name="VGG-Face", detector_backend="opencv")
        if not system.load_reference_image(ref_path):
            _update(job_id, status="Failed to process reference", done=True, error="reference error")
            return
        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            _update(job_id, status="Cannot open video", done=True, error="video error")
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        best_conf = -1.0
        best_frame = None
        best_time = None
        out_img = os.path.join("output", job_id + "_best_frame.jpg")
        stride = 5
        _update(job_id, progress=20, status="Processing video frames")
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            matches = []
            if idx % stride == 0:
                matches = system.find_person_in_frame(frame)
            # choose highest-confidence match that is verified
            if matches:
                verified = [m for m in matches if m.get('is_match')]
                if verified:
                    top = max(verified, key=lambda m: m.get('confidence', 0.0))
                    if top.get('confidence', 0.0) > best_conf:
                        best_conf = top.get('confidence', 0.0)
                        # annotate a copy of the frame with all verified boxes
                        annotated = frame.copy()
                        tsec = idx / fps if fps else 0.0
                        mm = int(tsec // 60)
                        ss = tsec % 60
                        ts = f"{mm:02d}:{ss:05.2f}"
                        for m in verified:
                            x,y,wf,hf = m['x'], m['y'], m['w'], m['h']
                            color = (0,255,0)
                            label = f"MATCH {m['confidence']:.2f} @ {ts}"
                            cv2.rectangle(annotated, (x,y), (x+wf,y+hf), color, 2)
                            cv2.rectangle(annotated, (x, y-20), (x+wf, y), color, -1)
                            cv2.putText(annotated, label, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                        best_frame = annotated
                        best_time = ts
            idx += 1
            if total > 0:
                pct = 20 + int(70 * (idx / total))
                if pct > 90:
                    pct = 90
                _update(job_id, progress=pct, status=f"Frame {idx}/{total}")
        cap.release()
        if best_frame is not None:
            cv2.imwrite(out_img, best_frame)
            email_sent = None
            recipient_email = None
            email_error = None
            
            matches = [{"name": name, "confidence": best_conf, "is_match": True}]
            recipient_email = person.get("email")
            
            if recipient_email:
                subject = "Positive Match Detected (Video)"
                body_lines = [
                    f"A positive match was detected in video.",
                    f"Timestamp: {best_time}",
                    f"Name: {name}",
                    f"Age: {person.get('age') or ''}",
                    f"Gender: {person.get('gender') or ''}",
                    f"Last Seen: {person.get('last_seen') or ''}",
                    f"Description: {person.get('description') or ''}",
                ]
                body = "\n".join(body_lines)
                res = send_email(recipient_email, subject, body, out_img)
                email_sent = res.get("ok")
                email_error = res.get("error")
            _update(job_id, progress=100, status="Completed", done=True, matches=matches, output_url=("/output/" + os.path.basename(out_img)), timestamp=best_time, email_sent=email_sent, recipient_email=recipient_email, email_error=email_error)
        else:
            _update(job_id, progress=100, status="Completed", done=True, matches=[], output_url=None)
    except Exception as e:
        _update(job_id, status="Error", done=True, error=str(e))

@app.post("/verify_live/start")
def verify_live_start():
    ref_file = request.files.get("reference")
    if not ref_file:
        return jsonify({"error": "reference image is required"}), 400
    os.makedirs("output", exist_ok=True)
    person = {
        "name": request.form.get("name"),
        "age": request.form.get("age"),
        "gender": request.form.get("gender"),
        "last_seen": request.form.get("last_seen"),
        "description": request.form.get("description"),
        "email": request.form.get("email"),
    }
    job_id = uuid.uuid4().hex
    job_dir = os.path.join("output", "uploads", job_id)
    os.makedirs(job_dir, exist_ok=True)
    ref_path = os.path.join(job_dir, "reference.jpg")
    ref_file.save(ref_path)
    with jobs_lock:
        jobs[job_id] = {"progress": 5, "status": "Live starting", "done": False, "person": person, "type": "live", "output_url": None}
    evt = threading.Event()
    job_events[job_id] = evt
    threading.Thread(target=_process_live_job, args=(job_id, ref_path), daemon=True).start()
    return jsonify({"job_id": job_id})

@app.post("/verify_live/stop")
def verify_live_stop():
    job_id = request.form.get("job_id") or request.args.get("job_id")
    if not job_id:
        return jsonify({"error": "job_id required"}), 400
    evt = job_events.get(job_id)
    if not evt:
        return jsonify({"error": "unknown job"}), 404
    evt.set()
    return jsonify({"ok": True, "job_id": job_id})

@app.get("/live/status/<job_id>")
def live_status(job_id: str):
    with jobs_lock:
        info = jobs.get(job_id)
    if not info:
        return jsonify({"error": "unknown job"}), 404
    return jsonify(info)

@app.get("/live/frame/<job_id>")
def live_frame(job_id: str):
    with live_frames_lock:
        frame_bytes = live_frames.get(job_id)
    
    if frame_bytes:
        from flask import Response
        # Set no-cache headers to ensure the browser always gets the latest frame
        return Response(frame_bytes, mimetype='image/jpeg', headers={
            'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
            'Pragma': 'no-cache',
            'Expires': '0'
        })
    
    # Fallback if frame not in memory yet
    filename = job_id + "_live.jpg"
    path = os.path.join("output", filename)
    if not os.path.exists(path):
        # Return a 1x1 transparent GIF if frame doesn't exist yet to avoid 404
        import base64
        from flask import Response
        pixel = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
        return Response(pixel, mimetype='image/gif')
    return send_from_directory("output", filename)

def _save_frame_atomic(job_id, path, frame):
    """Saves a frame to a path and updates the in-memory buffer."""
    # Update in-memory buffer first (fastest)
    try:
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            with live_frames_lock:
                live_frames[job_id] = buf.tobytes()
    except Exception:
        pass

    # Also save to disk for logging/email (slower, but background thread)
    tmp_path = path + ".tmp"
    cv2.imwrite(tmp_path, frame)
    try:
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

def _process_live_job(job_id: str, ref_path: str):
    person = {}
    try:
        with jobs_lock:
            person = jobs.get(job_id, {}).get("person", {})
        
        name = person.get("name") or "Unknown"
        _update(job_id, progress=10, status="Loading reference")
        system = FaceDetectionSystem(model_name="VGG-Face", detector_backend="opencv")
        if not system.load_reference_image(ref_path):
            _update(job_id, status="Failed to process reference", done=True, error="reference error")
            return
        os.makedirs("output", exist_ok=True)
        backends = [
            (0, None),
            (0, cv2.CAP_DSHOW) if hasattr(cv2, 'CAP_DSHOW') else (None, None),
            (0, cv2.CAP_MSMF) if hasattr(cv2, 'CAP_MSMF') else (None, None),
            (0, cv2.CAP_ANY) if hasattr(cv2, 'CAP_ANY') else (None, None),
        ]
        cap = None
        used = None
        for dev, backend in backends:
            if dev is None:
                continue
            cap = cv2.VideoCapture(dev, backend) if backend is not None else cv2.VideoCapture(dev)
            if cap and cap.isOpened():
                used = backend
                break
        if not cap or not cap.isOpened():
            _update(job_id, status="Cannot open camera", done=True, error="camera error")
            return
        for _ in range(5):
            ok, _frm = cap.read()
            if ok:
                break
            time.sleep(0.1)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        best_conf = -1.0
        emailed = False
        out_img = os.path.join("output", job_id + "_live.jpg")
        stride = 3
        _update(job_id, progress=20, status="Live processing")
        idx = 0
        evt = job_events.get(job_id)
        # Write initial frame if available to avoid 404 on first fetch
        ok_init, frame_init = cap.read()
        if ok_init:
            _save_frame_atomic(job_id, out_img, frame_init)
            _update(job_id, output_url=("/output/" + os.path.basename(out_img)))
        while evt and not evt.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            matches = []
            if idx % stride == 0:
                matches = system.find_person_in_frame(frame)
            annotated = frame.copy() # copy to avoid modification while drawing
            verified = [m for m in matches if m.get('is_match')]
            if verified:
                tsec = idx / fps if fps else 0.0
                mm = int(tsec // 60)
                ss = tsec % 60
                ts = f"{mm:02d}:{ss:05.2f}"
                for m in verified:
                    x,y,wf,hf = m['x'], m['y'], m['w'], m['h']
                    color = (0,255,0)
                    label = f"MATCH {m['confidence']:.2f} @ {ts}"
                    cv2.rectangle(annotated, (x,y), (x+wf,y+hf), color, 2)
                    cv2.rectangle(annotated, (x, y-20), (x+wf, y), color, -1)
                    cv2.putText(annotated, label, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                _save_frame_atomic(job_id, out_img, annotated)
                
                # Report matches in status
                top = max(verified, key=lambda m: m.get('confidence', 0.0))
                best_conf_in_verified = top.get('confidence', 0.0)
                matches_status = [{"name": name, "confidence": best_conf_in_verified, "is_match": True}]
                _update(job_id, output_url=("/output/" + os.path.basename(out_img)), timestamp=ts, matches=matches_status)
                
                if best_conf_in_verified > best_conf:
                    best_conf = best_conf_in_verified
                if not emailed:
                    recipient_email = person.get("email")
                    if recipient_email:
                        subject = "Positive Match Detected (Live)"
                        body_lines = [
                            "A positive match was detected in live camera.",
                            f"Name: {name}",
                            f"Age: {person.get('age') or ''}",
                            f"Gender: {person.get('gender') or ''}",
                            f"Last Seen: {person.get('last_seen') or ''}",
                            f"Description: {person.get('description') or ''}",
                        ]
                        body = "\n".join(body_lines)
                        res = send_email(recipient_email, subject, body, out_img)
                        _update(job_id, email_sent=res.get("ok"), recipient_email=recipient_email, email_error=res.get("error"))
                        emailed = True
            else:
                _save_frame_atomic(job_id, out_img, annotated)
                _update(job_id, output_url=("/output/" + os.path.basename(out_img)), matches=[])
            if idx % 20 == 0:
                _update(job_id, progress=90, status=f"Live frame {idx}")
            idx += 1
            time.sleep(0.03)
        cap.release()
        _update(job_id, progress=100, status="Completed", done=True)
    except Exception as e:
        _update(job_id, status="Error", done=True, error=str(e))

if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    app.run(host="0.0.0.0", port=5000)

