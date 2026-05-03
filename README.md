# Student Churn Predictor

Two-service app:
- **FastAPI** (`api/`) serves the trained Random Forest churn model.
- **Streamlit** (`frontend/`) is the user-facing form that calls the API.

Both services live in the same repo and are deployed as **two separate Railway services** pointing to that repo.

## Project layout

```
.
├── api/
│   ├── main.py              # FastAPI app + /predict endpoint
│   └── preprocessing.py     # Re-derives label encoders + defaults from CSV
├── frontend/
│   └── app.py               # Streamlit UI
├── random_forest_churn.joblib
├── student_churn_dataset_dirty.csv   # required at runtime by the API
├── requirements.txt
├── railway.json             # default config (used by the API service)
└── README.md
```

## Run locally

Create a venv and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

In one terminal, start the API:

```powershell
uvicorn api.main:app --reload --port 8000
```

In another, start the UI:

```powershell
$env:API_URL = "http://localhost:8000"
streamlit run frontend/app.py
```

Open <http://localhost:8501>.

## Deploy to Railway

### 1. Create a Railway account
1. Go to <https://railway.com> and sign up (GitHub login is easiest).
2. Verify your email if prompted.
3. The free trial (Hobby plan) gives you enough usage to host both services.

### 2. Push this repo to GitHub
Railway deploys from a GitHub repo, so push everything in this folder to a new GitHub repo first.

```powershell
git init
git add .
git commit -m "initial commit"
gh repo create student-churn-predictor --public --source=. --push
```

(Or create the repo via the GitHub UI and `git remote add origin ... && git push`.)

### 3. Create the API service
1. In Railway, click **New Project → Deploy from GitHub repo** and pick your repo.
2. Railway auto-detects Python, installs `requirements.txt`, and uses the `startCommand` from `railway.json` (`uvicorn api.main:app ...`).
3. Once the build is green, open the service → **Settings → Networking → Generate Domain**. You'll get something like `https://student-churn-api-production.up.railway.app`.
4. Test it: `https://<your-api-domain>/health` should return `{"ok": true}`.

### 4. Add the Streamlit service (same repo)
1. In the same Railway project, click **+ New → GitHub Repo** and pick the same repo again.
2. Open the new service → **Settings → Deploy → Custom Start Command**, set:
   ```
   streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false
   ```
3. Open **Variables** and add:
   - `API_URL` = `https://<your-api-domain>` (from step 3, no trailing slash)
4. Open **Settings → Networking → Generate Domain** to get the public Streamlit URL.

### 5. Use it
Open the Streamlit URL. Fill in the form, click **Predict churn**, see the result.

## How prediction works
- The API loads `random_forest_churn.joblib` once at startup.
- It re-runs the same preprocessing on `student_churn_dataset_dirty.csv` to derive:
  - the 16 features the model expects (matches `model.feature_names_in_`),
  - label encoder mappings for `subscription_plan` and `student_level`,
  - per-column default values (median for numeric, mode for categorical).
- `POST /predict` accepts a partial feature dict. Missing fields are filled from defaults, categorical strings are encoded, the model is called, and the probability + label are returned.

### Features the model uses
Numeric: `tenure_months`, `login_freq_monthly`, `quiz_avg_score`, `course_progress_pct`, `streak_days`, `xp_points`, `avg_session_duration_min`, `days_since_last_login`, `courses_enrolled`, `courses_completed`, `forum_posts`, `monthly_charge`, `notifications_unread`, `support_tickets`.
Categorical: `subscription_plan` (BASIC / FREE / PREMIUM / UNKNOWN), `student_level` (ADVANCED / BEGINNER / INTERMEDIATE / UNKNOWN).

## Endpoints
- `GET /` — service info
- `GET /health` — readiness probe (used by Railway healthcheck)
- `GET /schema` — feature names, categorical choices, defaults (consumed by the UI)
- `POST /predict` — body `{"features": {...}}`, returns `{"prediction": 0|1, "label": "Active|Churned", "probability": float}`
