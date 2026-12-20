# AI Missing Person Identification System

**Find a reference face in images, video and live camera feeds — with annotated results and email alerts.**

A computer-vision project that compares a reference photo against faces in a target image, a video, or a live webcam stream. It draws bounding boxes with confidence scores and can send an email notification with the annotated frame when a match is found.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=flat-square&logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![DeepFace](https://img.shields.io/badge/DeepFace-VGG--Face-FF6F00?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Status](https://img.shields.io/badge/status-diploma%20project-2563EB?style=flat-square)

---

## The problem

Finding one person in hours of footage or a folder of photos is slow and error-prone when done manually. This project explores a practical pipeline: enrol one clear reference photo, then search for that face across images, recorded video and a live camera feed, with a human-readable result instead of a raw similarity number.

## Features

- **Reference face enrolment** from a single photo using DeepFace embeddings.
- **Image verification** with annotated bounding boxes and confidence scores.
- **Video verification** in a background job — every 5th frame is checked, the highest-confidence match is kept, and the timestamp is reported.
- **Live webcam verification** with start/stop controls and an annotated frame stream in the browser.
- **Email alerts** through SMTP when a match is found, with the annotated image attached.
- **Job API** with progress polling, so the UI stays responsive during long jobs.
- **Command-line mode** for quick local checks without the web UI.
- **Web interface** served by Flask (`fac.html`), using `fetch` and `FormData`.

## How it works

1. The reference photo is converted into a face embedding with DeepFace (`VGG-Face` by default).
2. OpenCV and DeepFace detect faces in the target image, video frames or live frames.
3. Each detected face is compared with the reference embedding; the distance is converted into a confidence score using the model threshold.
4. Matches are drawn on the output image with bounding boxes and scores.
5. For long jobs, Flask starts a background thread and returns a `job_id`; the UI polls for status and the final result.
6. If an email address is supplied and a match is found, an SMTP message is sent with the annotated image attached.

## Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>fac.html"] -->|"upload + poll"| API["Flask API<br/>app.py"]
    CLI["CLI<br/>face_detection.py"] --> Engine

    API --> Jobs["Threaded job manager<br/>jobs + events"]
    Jobs --> Engine["FaceDetectionSystem"]
    Live["Live camera loop"] --> Engine

    Engine --> DF["DeepFace<br/>VGG-Face embeddings"]
    Engine --> CV["OpenCV<br/>detect + annotate"]
    Engine --> Out["output/<br/>annotated images"]
    Jobs --> Mail["SMTP email<br/>on match"]

    Out --> UI
```

**Design notes**

- **Jobs are threaded, not queued.** `app.py` keeps jobs in memory with a lock and per-job events; the frontend polls `/status/<job_id>`.
- **No database.** Results and uploads live on disk under `output/`; restarting the server clears the job registry.
- **Analysis is local.** Nothing is uploaded to a third-party service; DeepFace runs on the machine.
- **The model threshold decides matches.** Confidence is normalised with the threshold returned by DeepFace, so results depend on the chosen model and detector.

## Technology stack

| Layer | Technology | Version |
| --- | --- | --- |
| Language | Python | 3.10.11 (tested) |
| Web framework | Flask | 3.1.2 |
| Face recognition | DeepFace (VGG-Face) | 0.0.96 |
| Computer vision | OpenCV | 4.12.0.88 |
| Deep learning runtime | TensorFlow | 2.20.0 |
| Numerics | NumPy | 2.2.6 |
| Visualisation | Matplotlib | 3.10.7 |
| Images | Pillow | 12.0.0 |
| Email | `smtplib` (standard library) | — |

## Project structure

```text
ai-missing-person-identification/
├── app.py                 # Flask server, job manager, SMTP alerts
├── face_detection.py      # FaceDetectionSystem + CLI
├── fac.html               # single-page web UI
├── requirements.txt       # pinned dependencies
├── .env.example           # SMTP configuration template
├── .gitignore
└── output/                # generated at runtime (not committed)
    ├── uploads/
    └── *.jpg
```

## Installation

**Requirements:** Python 3.10, a webcam for live mode, and internet access on the first run (DeepFace downloads model weights).

```powershell
# Windows
git clone https://github.com/me-shubu07/ai-missing-person-identification.git
cd ai-missing-person-identification
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# macOS / Linux
git clone https://github.com/me-shubu07/ai-missing-person-identification.git
cd ai-missing-person-identification
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> TensorFlow and DeepFace are large downloads. If installation fails, confirm that your Python version matches the TensorFlow wheel available for your platform.

## Configuration

Email alerts are optional. The app reads these environment variables:

| Variable | Purpose | Example |
| --- | --- | --- |
| `SMTP_HOST` | SMTP server | `smtp.gmail.com` |
| `SMTP_PORT` | SMTP port | `587` |
| `SMTP_USER` | SMTP username | `you@gmail.com` |
| `SMTP_PASS` | SMTP password or app password | `your-app-password` |
| `FROM_EMAIL` | Sender address | `you@gmail.com` |

Set them in your shell before starting the server:

```powershell
$env:SMTP_HOST="smtp.gmail.com"
$env:SMTP_PORT="587"
$env:SMTP_USER="you@gmail.com"
$env:SMTP_PASS="your-app-password"
$env:FROM_EMAIL="you@gmail.com"
python app.py
```

```bash
export SMTP_HOST=smtp.gmail.com
export SMTP_PORT=587
export SMTP_USER=you@gmail.com
export SMTP_PASS=your-app-password
export FROM_EMAIL=you@gmail.com
python app.py
```

The app does **not** load a `.env` file automatically; `.env.example` is a reference template. Never commit real credentials.

## Run

**Web interface**

```bash
python app.py
```

Open <http://localhost:5000>. Upload a reference photo and a target image, video or live camera source.

**Command line**

```bash
python face_detection.py --ref reference.jpg --target target.jpg --model VGG-Face --detector opencv --output output/detection_result.jpg
```

Use `--no-show` to skip the preview window. Supported detectors include `opencv`, `mtcnn` and `retinaface` (availability depends on the DeepFace installation).

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `GET` | `/` | Web interface |
| `POST` | `/verify` | Synchronous image verification |
| `POST` | `/verify/start` | Start an image job |
| `GET` | `/status/<job_id>` | Job progress and status |
| `GET` | `/result/<job_id>` | Final job result |
| `POST` | `/verify_video/start` | Start a video job |
| `POST` | `/verify_live/start` | Start a live camera job |
| `POST` | `/verify_live/stop` | Stop a live camera job |
| `GET` | `/live/status/<job_id>` | Live job status |
| `GET` | `/live/frame/<job_id>` | Latest annotated live frame |
| `GET` | `/output/<filename>` | Serve generated output files |

## Screenshots

<!-- Add real screenshots after running the app locally:
| Home | Result | Live camera |
| --- | --- | --- |
| ![Home](docs/screenshots/home.png) | ![Result](docs/screenshots/result.png) | ![Live](docs/screenshots/live.png) |
-->

No mockups or generated images are included in this repository.

## Privacy and responsible use

- Use this project only with **consent** and for lawful, educational purposes.
- Do not use it for surveillance, tracking or automated decisions about people.
- Uploaded photos and generated frames are stored under `output/`. Delete them when you are done and never commit them.
- This is a **demonstration project**, not a production identification system. Always verify a possible match manually.

## Limitations

- Job state is kept **in memory**; restarting the server loses pending jobs and history.
- There is **no authentication, rate limiting or upload-size policy** — run it locally, not on the public internet.
- Inference runs on CPU by default and video processing is slow on long files.
- One reference face is enrolled per job.
- Match quality depends on lighting, face angle, image resolution, model and detector choice.
- The web UI is a single HTML file; it is functional, not a polished product.

## Future improvements

- Persistent job and result storage (SQLite or Redis) with a proper task queue.
- Authentication, upload limits and input validation for safe deployment.
- Multiple reference faces / watchlist mode.
- Face-quality checks and liveness detection to reduce false matches.
- Docker image and automated tests for the API.
- Cleaner UI with progress history and downloadable reports.

## Author

**Shubham R. Jadhav**
B.Tech Artificial Intelligence & Machine Learning · Maharashtra, India

- GitHub: [@me-shubu07](https://github.com/me-shubu07)
- Project: [AI Missing Person Identification](https://github.com/me-shubu07/ai-missing-person-identification)

## License

License to be added before the public GitHub release.
