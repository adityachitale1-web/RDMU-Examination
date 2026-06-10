# 🚨 Disaster Response Coordination Simulator

A decision-support dashboard that simulates how multiple agencies (**Medical, Rescue,
Logistics**) coordinate during a disaster to allocate scarce resources, built for the
**Reasoning & Decision Making under Uncertainty** final exam (MAIB DSC 103, Topic 4).

### Key concepts demonstrated
1. **Multi-Agent Systems (MAS)** — each agency is an autonomous, adaptive agent.
2. **Shapley Value** — cooperative game theory for fair resource allocation.
3. **Nash Bargaining** — negotiated allocation over a disagreement point.
4. **Decision Making under Uncertainty** — Monte Carlo sensitivity & strategy-evolution timeline.

### Dashboard outputs
- Multi-agent coordination chart (Shapley vs bargaining vs demand)
- Strategy evolution timeline (cooperation vs competition vs severity)
- Payoff distribution (Shapley value donut)
- Performance metrics: response time, resource utilisation, fairness index, outcome score
- Fairness-vs-efficiency Monte Carlo sensitivity sweep

---

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL it prints (usually `http://localhost:8501`).

---

## Deploy on Streamlit Community Cloud (free)

1. **Create a GitHub repo** and push these files (keep the folder structure):

   ```
   app.py
   simulator.py
   requirements.txt
   .streamlit/config.toml
   .gitignore
   README.md
   ```

   ```bash
   git init
   git add .
   git commit -m "Disaster response coordination simulator"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```

2. Go to **https://share.streamlit.io**, sign in with GitHub, and click **"Create app"**.
3. Select your repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically and gives you a
   public URL you can share for submission.

> **Tip:** If you push the whole `Exam Files` folder instead of just `streamlit_app`,
> set the Main file path to `streamlit_app/app.py` when deploying.

---

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, charts, sidebar controls |
| `simulator.py` | Pure simulation engine (MAS, Shapley, Nash bargaining, Monte Carlo) |
| `requirements.txt` | Python dependencies for Streamlit Cloud |
| `.streamlit/config.toml` | Theme / server config |
