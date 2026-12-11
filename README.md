# Printer Health Dashboard

Live dashboard for the UltiMaker S3: while a print runs, it shows whether the Random Forest model thinks the printer is healthy or failing, and sends phone alerts when that changes.

The recorder (`run_pipeline.py`) and the model (`models/random_forest_demo/`) live on the **ML-MODELS** branch. This branch only has the dashboard. To run everything, put these dashboard files into an ML-MODELS checkout (steps below).

## What's on the dashboard

- **Status card** that follows the printer's own job state:
  - **PREPARING** while the printer heats up and sets up (no predictions yet)
  - **HEALTHY / FAILING** from the model once printing starts
  - **DONE** when the print finishes, with how long it printed and % of windows predicted healthy
- **Probability of failure** for the latest 10-second window. A new window starts every 2 s. A window counts as failing at the model's threshold (55% right now). The dashboard reads it from `THRESHOLD` in `models/random_forest_demo/random_forest_demo.py`, so the chart line and text always match the model.
- **Window start and end times** in local time, so you can match a prediction to what happened on the printer
- **Tiles:** current chance of failure, % of this print predicted healthy, failure alerts
- **Chart** of the probability of failure for every window, with the failing-threshold line. Windows from before or after printing are grey and don't count.
- **Table** of the 10 most recent windows
- **Phone alerts** (free ntfy app): one when it starts failing, one when it's back to healthy, at most one every 30 s. Only during printing, never during heat-up. Scan the QR code on the dashboard to subscribe.
- **Switches to new prints by itself.** It always shows the newest live predictions file.
- **Finds the printer by itself** on the travel router or eduroam
- **Backup sources** (collapsed at the bottom of the sidebar) in case the model isn't working on demo day: **Printer API** (live printer temperatures and head speed) and **Replay CSV** (play back a sensor recording from `print_logger.py`). These use placeholder threshold rules, not the model, and the sidebar says so.

## Setup (once per laptop)

From an ML-MODELS checkout, at the repo root:

```bash
git fetch origin
git checkout ML-MODELS
git pull
git restore --source=origin/dashboard --worktree -- dashboard.py live_predictions.py notify.py printer_api.py router_config.json .streamlit
mkdir -p models/random_forest_demo/artifacts/runs
cp models/random_forest_demo/artifacts/final_runs/failure_model.joblib models/random_forest_demo/artifacts/runs/
python3 -m pip install -r requirements.txt streamlit altair qrcode
```

- `git restore` copies the dashboard files in **without** staging them, so they don't end up in an ML-MODELS commit. Don't `git add` them there.
- The model copy is needed because `live --data-dir data/runs` looks for the model in `artifacts/runs/`, but it was trained and saved under `artifacts/final_runs/`.
- Windows: use `python` instead of `python3`, and `copy` instead of `cp` (with `\` in the paths).

## Run a print (3 terminals, all from the repo root)

Start 1 to 3 before starting the print, so the whole print gets recorded.

1. **Dashboard**
   ```bash
   python3 -m streamlit run dashboard.py
   ```
   Opens at http://localhost:8501. Anyone on the same network can open the "Network URL" it prints.

2. **Recorder** (STM32 plugged in by USB)
   ```bash
   python3 run_pipeline.py --config router_config.json
   ```
   Type `1` (healthy) or `2` (failing + which parts), then `y`. Wait for the `window 0 ended` lines. On eduroam, leave out `--config router_config.json`.

3. **Model** (after the recorder's first window line)
   ```bash
   python3 models/random_forest_demo/random_forest_demo.py live --data-dir data/runs
   ```
   It follows the newest run, so restart it for every new print. The first line names the run (e.g. `run_0011`).

4. **Start the print**, either way:
   - **Over the network from Cura.** Your laptop has to be on the **router's Wi-Fi (GL-SFT1200-d55, password `goodlife`)**, not eduroam, and the router set up as in "Demo day network" below.
     1. Check you're on the router: open http://192.168.8.155/api/v1/printer, it should show text starting with `{`
     2. In Cura: **Settings > Printer > Manage Printers**, select the S3, click **Connect via Network**
     3. If the printer isn't in the list, click **Add**, type `192.168.8.155`, then **Connect**
     4. If the printer's touchscreen asks to allow this computer, tap **Allow**
     5. Close the window. The blue button now says **Print over network**. Click it.

     If Cura can't find the printer, you're almost always on the wrong Wi-Fi: switch to GL-SFT1200-d55 and try again.
   - **USB stick.** In Cura click **Save to Disk** onto a USB stick, plug it into the front of the printer, then **Print** on the touchscreen and pick the file. Works on any network.

When it's done: Ctrl+C in the model terminal, then the recorder.

## Demo day network (travel router)

1. Router plugged into the wall, Ethernet from the printer into a **LAN** port (not WAN)
2. On the printer: Network settings, **Ethernet ON**, **Wi-Fi OFF**
3. Laptop joins the **GL-SFT1200-d55** Wi-Fi (password: `goodlife`)
4. Check: http://192.168.8.155/api/v1/printer should show text starting with `{`
5. For phone alerts the router needs internet, so connect it to a phone hotspot (router page http://192.168.8.1, Internet > Repeater). Everything else works without internet.

| Network | Printer address |
|---|---|
| Travel router (GL-SFT1200-d55 Wi-Fi, password `goodlife`) | http://192.168.8.155 |
| eduroam | http://172.27.189.79 |

**IMPORTANT:** when you're done with the router, switch the printer back to **Wi-Fi ON / Ethernet OFF** so it's back on eduroam for everyone else.

## Files

| File | What it does |
|---|---|
| `dashboard.py` | The Streamlit app: layout, sidebar, phone alerts, backup sources |
| `live_predictions.py` | The model page. Reads `models/random_forest_demo/predictions/*/live/*_live_predictions.csv` and the recorder's printer log (`data/runs/<run>/raw/api_raw.csv`) to know if the printer is preparing, printing or done |
| `printer_api.py` | Talks to the printer's HTTP API (backup sources) and finds it on the router or eduroam |
| `notify.py` | Phone alerts through ntfy |
| `router_config.json` | Points the recorder at the printer on the travel router |
| `.streamlit/config.toml` | Dashboard colors and font |
| `.streamlit/secrets.toml.example` | Optional printer address and alert topic. Copy to `.streamlit/secrets.toml` to use it (that file stays off GitHub) |

If the eduroam address ever changes, update `CANDIDATE_URLS` in `printer_api.py` and the default in ML-MODELS' `pipeline/config.py`.

## Troubleshooting

- **"No Nucleo found"** in the recorder: charge-only USB cable, or the board isn't plugged in
- **Repeated printer "interrupted" errors** in the recorder: laptop isn't on the printer's network, or the printer's Ethernet is off
- **Dashboard still shows an older run:** the model terminal isn't running, or it started before the recorder's first window. Restart it.
- **Yellow "No new prediction" warning:** the recorder or model stopped, or you're looking at a finished print
- **"Git LFS placeholder"** message: the CSVs on GitHub are stored with Git LFS. Run `git lfs pull`, or just record a new print.
