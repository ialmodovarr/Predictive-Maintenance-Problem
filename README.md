# Printer Health Dashboard

Dashboard update + our eduroam backup plan for demo day 🖨️

Crockett said eduroam tends to fail on demo day, so we now have a backup network: a small travel router (GL.iNet Opal) with the printer plugged into it by Ethernet. Tested it and the dashboard, live printer data and phone alerts all work on it without eduroam.

## What changed

- It finds the printer by itself. No more typing the IP. It tries the router address and the eduroam address and uses whichever one answers
- If you switch networks while it's running, it switches over on its own
- New **Find printer** button in the sidebar if you want to check manually

| Network | Printer address |
|---|---|
| Travel router (GL-SFT1200-d55 Wi-Fi) | http://192.168.8.155 |
| eduroam | http://172.27.189.79 |

If the eduroam address ever changes, update `CANDIDATE_URLS` in `printer_api.py`.

## How to run it

```
python3 -m pip install -r requirements.txt   # first time only
python3 -m streamlit run dashboard.py
```

It opens at http://localhost:8501. Pick **Printer API** in the sidebar. To demo without the printer, pick **API log** and upload a log written by `data/api.py` (`api_data_*.txt`).

## Demo day setup

1. Router plugged into the wall, Ethernet from the printer into a **LAN** port (not WAN)
2. On the printer: Network settings, **Ethernet ON**, **Wi-Fi OFF**
3. Laptop joins the **GL-SFT1200-d55** Wi-Fi
4. For phone alerts the router needs internet, so connect it to a phone hotspot (router page http://192.168.8.1, Internet > Repeater)

**IMPORTANT:** if you use the router, switch the printer back to **Wi-Fi ON / Ethernet OFF** when you're done so it goes back on eduroam for everyone else.

Let's do one full run with an actual print before demo day so we know the motion + progress parts work too. Lmk if anything breaks!

---

## Reference

### Data sources (pick in the sidebar)

- **Printer API**: the dashboard polls the printer's own API (nozzle + bed temperature, head position, print job).
- **Live API log**: follows the newest `api_data_*.txt` that Bella's `data/api.py` is writing.
- **API log**: replays a log written by `data/api.py`, no printer needed.
- **Simulated**: fake sensor data, no printer needed. First 30 s is idle, then printing starts. Use "Inject fault" to test a nozzle, feeder or movement system failure.
- **Replay CSV**: plays back a recording made by `print_logger.py`.
- **Live CSV**: follows the CSV that `print_logger.py` is writing during a print. The logger keeps the serial port and the dashboard just reads its file, so both run at once.

### Plugging in the ML model

For the sensor sources, everything goes through `predict()` in `dashboard.py` (for the printer API sources, `api_predict()`). Right now both use simple threshold rules as placeholders.
To connect the real model, replace the body of `predict()` and return the same thing:

```python
{
    "label": "HEALTHY" or "FAILING",
    "confidence": 0.0 to 1.0, or None,
    "subsystems": {"Nozzle": bool or None, "Feeder": bool, "Movement system": bool},
    "source": "short text shown under the status",
}
```

`True` means that component is failing. Use exactly these three names, since the dashboard cards look them up by name. Use `None` for the nozzle when there's no temperature data.

The input is a DataFrame with one row per second (newest last) and these columns:
`time_s, rms_x, rms_y, rms_z, vib_rms, filament_total_mm, filament_speed_mm_s, temp_c`.
