# Project Explanation: DeepFace Detection & Recognition System

## 1. Project Overview
This project is a **Face Detection and Recognition System** capable of identifying a specific person in images and videos. It uses state-of-the-art deep learning models via the `DeepFace` library to compare a "reference" face (the person you want to find) against faces found in "target" images or video frames.

The project offers two ways to interact:
1.  **Command Line Interface (CLI)**: For quick, local processing of files.
2.  **Web Application (Flask)**: A user-friendly web interface to upload files, view progress, and receive email notifications upon detection.

---

## 2. Directory Structure & Key Files

### Core Files
*   **`face_detection.py`**: The heart of the application. It contains the `FaceDetectionSystem` class which handles:
    *   Loading and encoding the reference image.
    *   Detecting faces in target images/frames.
    *   Comparing embeddings to find matches.
    *   Visualizing results (drawing bounding boxes).
*   **`app.py`**: The Flask web server backend. It handles:
    *   HTTP API endpoints for file uploads.
    *   Background job management (threading) to process long-running tasks without blocking the UI.
    *   Email notifications.
*   **`fac.html`**: The frontend user interface. It is a single-page HTML/JS application that communicates with `app.py`.
*   **`requirements.txt`**: Lists all Python dependencies required to run the project.

### Directories
*   **`output/`**: Generated directory where uploaded files and processing results are saved.
*   **`venv/`**: (Excluded from analysis) The Python virtual environment containing installed libraries.

---

## 3. Technologies & Dependencies

| Library | Purpose | Why it's used |
| :--- | :--- | :--- |
| **DeepFace** | Face Recognition | Provides easy access to top models (VGG-Face, Google FaceNet, etc.) for accurate face verification. |
| **OpenCV (`cv2`)** | Image Processing | Used for reading images/videos, drawing bounding boxes, and manipulating frames. |
| **Flask** | Web Framework | Lightweight framework to serve the API and static HTML files. |
| **NumPy** | Math Operations | Handles image arrays (matrices) efficiently. |
| **Matplotlib** | Visualization | Used in the CLI to display images with results. |
| **Threading** | Concurrency | Allows the server to process video/images in the background while keeping the UI responsive. |
| **SMTP** | Email | Built-in Python library to send email notifications when a match is found. |

---

## 4. How It Works (Core Functionality)

### A. The Detection Logic (`face_detection.py`)
1.  **Initialization**: The `FaceDetectionSystem` is initialized with a model (default: `VGG-Face`) and a detector backend (default: `opencv`).
2.  **Loading Reference**: 
    *   The `load_reference_image` function uses `DeepFace.represent` to generate a numerical "embedding" (vector) of the reference face.
    *   This embedding represents the unique facial features of the person.
3.  **Scanning Target**:
    *   `find_person_in_image` detects *all* faces in a target image.
    *   It compares each detected face against the reference embedding using `DeepFace.verify`.
    *   It calculates a **distance** score (lower is better) and converts it to a **confidence** score (0% to 100%).
4.  **Visualization**:
    *   If a match is found (confidence > threshold), a green box is drawn.
    *   If no match, a red box is drawn (or ignored depending on settings).

### B. The Web Backend (`app.py`)
1.  **Job System**:
    *   Since video processing takes time, the app uses a "Job" system.
    *   When you upload files, the server creates a unique `job_id` and starts a background thread (`threading.Thread`).
    *   It returns the `job_id` immediately so the frontend can poll for status.
2.  **Polling**:
    *   The frontend checks `/status/<job_id>` every 0.5 seconds to update the progress bar.
    *   Status updates include text like "Loading reference", "Processing video frames", etc.
3.  **Email Alerts**:
    *   If an email is provided and a match is found, the system uses `smtplib` to send an email with the result image attached.

### C. The Frontend (`fac.html`)
*   Simple HTML/CSS/JS single-page app with four tabs: Register, Live Camera, Video Detection and Alerts.
*   Uses `FormData` to upload files via AJAX (`fetch`).
*   Polls the server for progress and displays the final result image, live annotated frame or error message.
*   Stores the registered person's details and the alert log in the browser's `localStorage`; the alert log is filled only from real verification results.

---

## 5. Workflows

### Image Verification Flow
1.  User uploads **Reference Image** and **Target Image**.
2.  Server saves files to `output/uploads/`.
3.  System loads Reference Image embedding.
4.  System detects faces in Target Image.
5.  System compares faces.
6.  Result image is generated with bounding boxes.
7.  User sees the result on the web page.

### Video Verification Flow
1.  User uploads **Reference Image** and **Target Video**.
2.  System processes the video frame-by-frame (checking every 5th frame for speed).
3.  If a match is found, it tracks the **highest confidence** match.
4.  The "Best Frame" (highest confidence match) is saved.
5.  (Optional) An email is sent to the user.
6.  The best frame is displayed on the web page with a timestamp.

### Live Camera Flow
1.  User selects a reference image in the Live Camera tab and starts the job.
2.  The server opens the webcam, compares every 3rd frame and draws matches on annotated frames.
3.  The latest annotated JPEG is kept in memory and served from `/live/frame/<job_id>`.
4.  The UI polls `/live/status/<job_id>` and refreshes the frame; the job stops with the Stop button.
5.  (Optional) An email is sent for the first match in the session.

---

## 6. Usage Guide

### Prerequisites
Ensure you have Python installed and dependencies loaded:
```bash
pip install -r requirements.txt
```

### Running the Web Interface (Recommended)
1.  Start the server:
    ```bash
    python app.py
    ```
2.  Open your browser to `http://localhost:5000`.
3.  Use the UI to upload images or videos.

### Running the CLI
For quick checks without the web UI:
```bash
# Basic usage
python face_detection.py --ref person.jpg --target group_photo.jpg

# Specify output path and don't show window
python face_detection.py --ref person.jpg --target group_photo.jpg --output result.jpg --no-show
```

### Environment Variables (Optional)
For email functionality, copy `.env.example` to `.env` and fill in your SMTP details
(`app.py` loads `.env` automatically via `python-dotenv`), or set these environment variables before running `app.py`:
*   `SMTP_HOST` (e.g., smtp.gmail.com)
*   `SMTP_PORT` (e.g., 587)
*   `SMTP_USER` (your email)
*   `SMTP_PASS` (your app password)
*   `FROM_EMAIL` (optional, defaults to user)
