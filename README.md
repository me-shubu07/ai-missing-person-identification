# AI Missing Person Identification System

**Find a reference face in images, video and live camera feeds — with annotated results and email alerts.**

A computer-vision project that compares a reference photo against faces in a target image, a recorded video, or a live webcam stream. It draws bounding boxes with confidence scores and can send an email notification with the annotated frame when a match is found.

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

- **Register a missing person** — name, age, gender, last-seen location, description and alert email are saved in the browser (`localStorage`) and sent along with image, video and live-camera verification requests.
- **Reference face enrolment** from a single photo using DeepFace embeddings.
- **Image verification** with annotated bounding boxes and confidence scores.
- **Video verification** in a background job — every 5th frame is checked, the highest-confidence match is kept, and the frame timestamp is reported.
- **Live camera verification** with start/stop controls: frames are captured from the server's webcam, matched every 3rd frame, and the latest annotated frame is streamed to the browser from an in-memory buffer.
- **Email alerts** through SMTP when a match is found, with the annotated image attached. Email is optional and skipped cleanly when SMTP is not configured.
- **Alert log** in the browser — the last 50 match and error alerts from real jobs, stored in `localStorage`.
- **Job API** with progress polling, so the UI stays responsive during long jobs.
- **Command-line mode** for quick local checks without the web UI.
- **Web interface** served by Flask (`fac.html`) with light/dark themes, using `fetch` and `FormData`.

## How it works

1. The reference photo is converted into a face embedding with DeepFace (`VGG-Face` by default).
2. OpenCV and DeepFace detect faces in the target image, video frames or live frames.
3. Each detected face is compared with the reference embedding; the distance is converted into a confidence score using the model threshold.
4. Matches are drawn on the output image with bounding boxes and scores.
5. For long jobs, Flask starts a background thread and returns a `job_id`; the UI polls for status and the final result.
6. If an email address is part of the registered details and a match is found, an SMTP message is sent with the annotated image attached.

## Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>fac.html"] -->|"upload + poll"| API["Flask API<br/>app.py"]
    UI <--> LS["Browser localStorage<br/>registered person + alerts"]
    CLI["CLI<br/>face_detection.py"] --> Engine

    API --> Jobs["Threaded job manager<br/>jobs + events"]
    Jobs --> Engine["FaceDetectionSystem"]
    Live["Live camera loop"] --> Engine

    Engine --> DF["DeepFace<br/>VGG-Face embeddings"]
    Engine --> CV["OpenCV<br/>detect + annotate"]
    Engine --> Out["output/<br/>annotated images"]
    Live --> Mem["In-memory live frames"]
    Mem --> UI
    Jobs --> Mail["SMTP email<br/>on match"]

    Out --> UI
```

**Design notes**

- **Jobs are threaded, not queued.** `app.py` keeps jobs in memory with a lock and per-job events; the frontend polls `/status/<job_id>` or `/live/status/<job_id>`.
- **No database.** Registered person details and the alert log live in the browser's `localStorage`; uploads and results are written on disk under `output/`; the job registry is cleared when the server restarts.
- **Registration is a browser convenience.** The Register tab saves the person's details and reuses them for every verification request. The image and video Verify buttons stay disabled until a person is registered; live camera attaches the saved details when present. The reference image is chosen in each verification form, so every check sends the details plus the reference photo(s) it needs.
- **Live frames are served from memory.** The latest annotated JPEG is kept in an in-memory buffer with no-cache headers to avoid partial-frame responses; frames are also saved to `output/`.
- **Analysis is local.** Nothing is uploaded to a third-party service; DeepFace runs on the machine.
- **The model threshold decides matches.** Confidence is normalised with the threshold returned by DeepFace, so results depend on the chosen model and detector.
- **Secrets are never logged.** SMTP credentials and recipient addresses are read from the environment and are not printed to the console.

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
| Configuration | python-dotenv | 1.0.0 |
| Email | `smtplib` (standard library) | — |
| Frontend | HTML, CSS, vanilla JavaScript | — |

## Project structure

```text
ai-missing-person-identification/
├── app.py                 # Flask server, job manager, live frames, SMTP alerts
├── face_detection.py      # FaceDetectionSystem + CLI
├── fac.html               # single-page web UI (Register, Live Camera, Video Detection, Alerts)
├── requirements.txt       # pinned dependencies
├── install.ps1            # Windows helper: venv, install, launch
├── EMAIL_SETUP.md         # SMTP / Gmail app-password setup guide
├── PROJECT_EXPLANATION.md # deeper walkthrough of the pipeline
├── .env.example           # SMTP configuration template (placeholder values only)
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

> TensorFlow and DeepFace are large downloads. If installation fails, confirm that your Python version matches the TensorFlow wheel available for your platform. On Windows you can also review `install.ps1`, which creates `venv`, installs the requirements and launches the app.

## Configuration

Email alerts are optional. The app reads these variables:

| Variable | Purpose | Example |
| --- | --- | --- |
| `SMTP_HOST` | SMTP server | `smtp.gmail.com` |
| `SMTP_PORT` | SMTP port | `587` |
| `SMTP_USER` | SMTP username | `you@gmail.com` |
| `SMTP_PASS` | SMTP password or app password | `your-app-password` |
| `FROM_EMAIL` | Sender address | `you@gmail.com` |

The easiest way is to copy `.env.example` to `.env` in the project root and fill in your own values. `app.py` loads `.env` automatically with `python-dotenv`; variables already set in your shell take precedence.

```powershell
Copy-Item .env.example .env
# edit .env with your SMTP details
python app.py
```

`.env` is listed in `.gitignore` — never commit real credentials. See [EMAIL_SETUP.md](EMAIL_SETUP.md) for provider-specific steps (including Gmail app passwords).

If SMTP is not configured, the app still works; only email delivery is skipped and the result reports `"SMTP not configured"` in `email_error`.

## Run

**Web interface**

```bash
python app.py
```

Open <http://localhost:5000>.

1. **Register** — save the missing person's details (stored in this browser) and optionally run image verification from the same tab.
2. **Live Camera** — choose a reference photo, start the live camera job and watch annotated frames stream in; stop any time.
3. **Video Detection** — upload a reference photo and a video; the best matching frame is shown with its timestamp.
4. **Alerts** — review the last 50 match/error alerts recorded by this browser; clear them at any time.

On a match, the annotated frame is shown in the UI, an alert entry is added, and — if the registered email and SMTP are configured — an email is sent with the image attached.

**Command line**

```bash
python face_detection.py --ref reference.jpg --target target.jpg --model VGG-Face --detector opencv --output output/detection_result.jpg
```

Use `--no-show` to skip the preview window. Supported detectors include `opencv`, `mtcnn` and `retinaface` (availability depends on the DeepFace installation).

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `GET` | `/` | Web interface (`fac.html`) |
| `POST` | `/verify` | Synchronous image verification |
| `POST` | `/verify/start` | Start an image job (reference + target + person details) |
| `GET` | `/status/<job_id>` | Job progress, status and matches |
| `GET` | `/result/<job_id>` | Final result, output URL, timestamp and email status |
| `POST` | `/verify_video/start` | Start a video job (reference + video + person details) |
| `POST` | `/verify_live/start` | Start a live camera job (reference + person details) |
| `POST` | `/verify_live/stop` | Stop a live camera job (`job_id` form field or query parameter) |
| `GET` | `/live/status/<job_id>` | Live job status, latest matches and output URL |
| `GET` | `/live/frame/<job_id>` | Latest annotated live frame (JPEG, no-cache) |
| `GET` | `/output/<filename>` | Serve generated output files |

Person detail fields accepted by the start endpoints: `name`, `age`, `gender`, `last_seen`, `description`, `email`.

## Screenshots

<!-- Add real screenshots after running the app locally:
| Register | Video Detection | Live Camera | Alerts |
| --- | --- | --- | --- |
| ![Register](docs/screenshots/register.png) | ![Video](docs/screenshots/video.png) | ![Live](docs/screenshots/live.png) | ![Alerts](docs/screenshots/alerts.png) |
-->

No mockups or generated images are included in this repository.

## Privacy and responsible use

- Use this project only with **consent** and for lawful, educational purposes.
- Do not use it for surveillance, tracking or automated decisions about people.
- Uploaded photos, videos, live frames and annotated results are stored under `output/` on the machine running the server. Delete them when you are done and never commit them.
- Registered details and alerts are kept only in the browser's `localStorage`; there is no server-side database.
- Keep `.env` private. The app does not print SMTP credentials, server settings or recipient addresses to the console.
- This is a **demonstration project**, not a production identification system. Always verify a possible match manually.

## Limitations

- There is **no database or user accounts**: registered details and alerts are browser-local (not shared across browsers or devices), and the job registry is kept **in memory** — restarting the server loses pending jobs and history.
- The reference image is not stored by the Register tab; it is uploaded again in each verification form.
- Live mode opens camera device `0` on the **server** machine and sends an email only for the first match in a live session.
- There is **no authentication, rate limiting or upload-size policy** — run it locally, not on the public internet.
- Inference runs on CPU by default and video processing is slow on long files.
- One reference face is enrolled per job.
- Match quality depends on lighting, face angle, image resolution, model and detector choice.
- Alerts exist only for this browser's sessions; there is no external dispatch to authorities or mobile devices.
- The web UI is a single HTML file; it is functional, not a polished product.

## Future improvements

- Persistent storage (SQLite or Redis) with a proper task queue, plus server-side accounts.
- Authentication, upload limits and input validation for safe deployment.
- Multiple reference faces / watchlist mode.
- Face-quality checks and liveness detection to reduce false matches.
- Docker image and automated tests for the API.
- Cleaner UI with progress history and downloadable reports.

## Author

**Shubham R. Jadhav**
B.Tech Artificial Intelligence & Machine Learning · Maharashtra, India

- GitHub: [@me-shubu07](https://github.com/me-shubu07)
- LinkedIn: [Shubham Jadhav](https://www.linkedin.com/in/shubham-jadhav-a82088356)
- Project: [AI Missing Person Identification](https://github.com/me-shubu07/ai-missing-person-identification)

## License

No license file is included yet.
