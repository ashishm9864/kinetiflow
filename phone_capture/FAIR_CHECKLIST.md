# KinetiFlow at the fair: setup and demo script

One page for the booth. Details: `phone_capture/PHONE_APP.md`. How it works (for judges):
`docs/HOW_THE_PHONE_APP_WORKS.md`.

## The day before

- [ ] Charge the Mac, the iPhone and a power bank; pack both chargers and a Lightning/USB-C cable.
- [ ] Mac: at least 20 GB free disk space; turn off automatic updates for the fair days.
- [ ] iPhone: the KinetiFlow icon is on the home screen and opens connected (certificate trusted).
- [ ] iPhone: Settings › Camera › Formats › Most Compatible; Record Video › 1080p at 30 fps;
      Portrait Orientation Lock on; Low Power Mode off.
- [ ] Do one complete run at home (record → upload → check the automatic boxes → result) with the same stand.
- [ ] In that run, also try **Boxes wrong? Draw by hand** once, so you know where it is if the boxes look wrong at the fair.
- [ ] Save a region template for the stand ("Save as template"), in case the detector is not sure and the boxes have to be drawn by hand.
- [ ] Remember the wait: the Mac needs about 1½ minutes to find the cassettes in a 20-minute video (about 25 s for 3 minutes).
- [ ] Backup: the `phone-app` branch is the earlier app with hand drawing only (`git switch phone-app`, then restart the launcher).
- [ ] Back up `data/pilot_recordings/` to Google Drive or an external drive.

## Setting up at the booth (about 10 minutes)

1. Plug in the Mac and the iPhone.
2. iPhone: Settings › Personal Hotspot › Allow Others to Join: on.
3. Mac: Wi-Fi menu › choose the iPhone's hotspot.
4. Mac: in Finder, open the `kinetiflow/phone_capture` folder and double-click
   **Start KinetiFlow Phone.command**. A Terminal window starts the server, the Mac page opens
   with the QR code, and the Mac stays awake while the window is open.
   - First time on a new network the Mac may ask "accept incoming network connections?": Allow.
5. Mac page: the QR panel shows **no red warning**. (A red warning means the Mac is not on a
   network, or its address changed: rejoin the hotspot, close the Terminal window and
   double-click the launcher again.)
6. iPhone: open **KinetiFlow** from the home screen. It says "Connected to the Mac". If not (the
   address changed since the icon was made), scan the QR code on the Mac page with the Camera app.

## Demo script (3–5 minutes)

1. **The idea.** The phone films the cassette while it develops; the Mac measures how the test
   line darkens over time with the same code as our pre-registered study.
2. **A saved result.** Start screen › "Recent recordings on the Mac" › a finished run: contrast
   curve, early estimate vs measured endpoint, the recording checks. Tap **Replay** to show the
   curve building up beside the video at 30× speed ("Replay a saved analysis" on the start screen
   lists every analysis on the Mac). On the Mac's screen instead:
   `.venv-review/bin/python phone_capture/server.py --demo data/pilot_recordings/<run folder>`.
3. **Live (optional, 2 minutes).** "Use phone camera app" › film a cassette on the stand for about
   1 minute › Use Video › upload › "Use saved template" › check the boxes › set the application
   time › Protocol **"Live demo only: endpoint 40 s"** › Analyse. Never use this preset for study data.
4. **What it is not.** It is a research prototype, not a diagnostic test. No positive/negative
   result; the forecasting models are validated only on simulated data.

## If something fails

| Problem | Do this |
|---|---|
| Phone says "Cannot reach the Mac" | Same hotspot? Red warning on the Mac page? Close the Terminal window, double-click the launcher again, scan the new QR code. |
| Certificate warning on the phone | Use the QR code link anyway in Safari, or quit the server and start `server.py --lan --http` (camera app path works fully over HTTP). |
| Upload stops | It retries by itself. If it pauses: tap Resume, or choose the same video again; it continues where it stopped. Keep the phone near the Mac, screen on. |
| "Video was recompressed by the phone" | Fine for the demo. For study data, record again with the Camera app settings above. |
| Analysis failed or takes long | Show a saved result and its Replay instead. |
| Server window shows an error | Read the last lines; close the window; double-click the launcher again. "Port 8765 is already in use" means another window still runs it: close that one. |
| Nothing works on the phone | **Desktop fallback:** AirDrop the video from the iPhone to the Mac, then in Terminal: `cd ~/Documents/kinetiflow && .venv-review/bin/python phone_capture/server.py --open` and use the Mac page (same analysis). |

## After the fair

- [ ] Back up `data/pilot_recordings/` (new runs) the same day.
- [ ] Close the Terminal window (the Mac may sleep again).
