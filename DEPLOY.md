# Putting DermaSync online (free)

The easiest option is **Streamlit Community Cloud**. It is free, gives you a public HTTPS
link like `https://dermasync.streamlit.app`, and redeploys every time you push to GitHub.
HTTPS also matters because browsers only allow the webcam on HTTPS sites.

## What is already prepared in this project

| File | Why it is needed online |
|---|---|
| `requirements.txt` | Exact Python package versions (the trained models need scikit-learn 1.9.1) |
| `packages.txt` | Linux system libraries OpenCV and MediaPipe need on the server (`libgl1`, `libglib2.0-0`, `libegl1`, `libgles2`) |
| `.streamlit/config.toml` | White + blue theme |
| `models/skin_model.pkl`, `models/visual_model.pkl`, `models/calibration.json` | Trained models (committed) |
| `vision_utils.ensure_face_model()` | Downloads the MediaPipe face model on the server's first run |
| `.gitignore` | Keeps private files **off** GitHub: your photos (`My Photos/`), the copyrighted DermNet images (`data/train`, `data/testing`), the proposal `.docx` files (student IDs), `.venv/`, `outputs/` |

## Steps

### 1. Put the project on GitHub (one time)

1. Create a free account at https://github.com and click **New repository**
   (name it e.g. `dermasync`; Public is required for the free Streamlit plan).
2. Install Git for Windows from https://git-scm.com/download/win if `git --version` fails.
3. In PowerShell, in the project folder:

```powershell
git init
git add .
git status          # CHECK: no "My Photos", no "data/train", no "data/testing", no .docx
git commit -m "DermaSync web app"
git branch -M main
git remote add origin https://github.com/<your-username>/dermasync.git
git push -u origin main
```

### 2. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `<your-username>/dermasync`, branch: `main`, main file: `app.py`.
4. Open **Advanced settings** and choose **Python 3.11**. This matters: the default
   (3.14) cannot load MediaPipe's library. The Python version can only be chosen when the app
   is created. To change it later, delete the app and deploy it again.
5. Pick a URL such as `dermasync`, then click **Deploy**.

The first build takes about 5-10 minutes. After that, every `git push` updates the live app.

### 3. Check the live app

- Open the link on your phone and laptop.
- Run through the flow: landing page, then upload, then questions, then result.
- Try **Take a photo** once. The browser asks for camera permission, which only works on HTTPS.

## Good to know

- **Sleep mode:** free apps go to sleep after a few days without visitors. The first
  visitor then waits about 30 seconds for it to wake up. Open the link before your defense.
- **Resources:** the free tier has about 1 GB of memory, which is enough for DermaSync.
- **Privacy:** photos are processed in the server's memory and are never saved. The
  footer says so. Don't add any feature that stores photos without asking users first.
- **Medical disclaimer:** keep the "not a medical diagnosis" text on every page.
- **Updating:** change code, then `git add .`, `git commit -m "..."`, `git push`.

## Alternatives

| Platform | Notes |
|---|---|
| Hugging Face Spaces (Streamlit SDK) | Free, 16 GB RAM on the CPU tier, also redeploys from git |
| Render / Railway | Run `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`; free tiers are limited |
| Your own laptop on the local network | `streamlit run app.py --server.address 0.0.0.0`, then open `http://<laptop-ip>:8501` on a phone on the same Wi-Fi (camera needs HTTPS, so use upload) |
