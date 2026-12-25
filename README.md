# Fish camera

Watches an underwater fishing camera, spots a fish, saves a few sharp stills,
and posts an alert to a webhook you choose. It is meant to run headless on a
Raspberry Pi 5 (64-bit Raspberry Pi OS) beside the camera's own handheld screen.
A PC can run the same program; that is only an alternative.

The alert destination is any HTTPS webhook that accepts a JSON POST and a
Bearer token. Nothing in this repository points at a particular service.

## What it does

1. Reads frames from a USB video-capture device (V4L2 on Linux) or from a video file.
2. A cheap motion check runs first. It compensates for slow camera sway and
   ignores tiny drifting particles.
3. Only candidate frames go to a small fish detector (YOLOv8n, grayscale
   underwater, exported to ONNX and run with ONNX Runtime on the CPU).
   If the model file is missing, motion tracking is the fallback.
4. A visit starts only after the fish is seen on several frames. About three
   sharp, varied full-size stills are saved locally.
5. One alert is queued per visit, with a cooldown so a fish that stays in view
   does not send a stream of alerts. The queue lives on disk and is retried
   when the network is down.
6. Before an alert is posted, its photos (about 960 px wide, re-encoded so no
   camera metadata is kept) are uploaded to the image route, and each link is
   downloaded again and compared byte for byte. Only then is a short alert,
   carrying the links instead of the photos, posted to the webhook. See
   "Where the photos go".
7. A password-protected page on the local network shows the live picture and
   status for a phone on the same Wi-Fi network. Do not forward that port to the internet.

## Hardware

Designed for a Raspberry Pi 5 8GB kit that already includes the board, a 64GB
microSD card, card readers, an active cooler, a case, two micro-HDMI cables and
a 27W 5.1V 5A USB-C power supply. Those kit parts are assumed to be owned.

Also needed:

- The underwater camera and its handheld screen. The camera cable is a 4-pole
  plug. Whether it is 2.5 mm or 3.5 mm is not confirmed, and the pinout is not
  confirmed.
- A no-solder tap: a 4-pole plug terminal block and a matching jack terminal
  block, plus an RCA male screw-terminal plug. Buy the size that matches the
  measured plug.
- A composite (CVBS) to USB capture device that uses the standard UVC driver,
  so Raspberry Pi OS sees it as a webcam. A USB-C capture device needs a
  USB-A male to USB-C female adapter for the Pi 5 USB-A ports.
- An IP65 project box for the tap, kept out of the water.
- Optional: a Raspberry Pi 5 RTC battery, so the clock keeps time while the Pi
  is unplugged. Without it, captures made before the clock syncs are marked
  unsynced rather than given a wrong time.

Power: plug the kit's USB-C power supply into the AC outlet of a portable
power station (a Jackery or similar), with or without solar. Do not feed the
Pi from a power station USB port unless that port is known to supply the Pi 5.

## Wiring warning

Power the camera and screen off before plugging or unplugging the 4-pole
connector. Inserting a TRRS plug can briefly short neighbouring contacts.

Pass all four contacts straight through, so the handheld screen keeps working.
Tap only the video contact and ground, and only after a meter check has
identified them. Do not connect the power or lamp contacts to the capture
device.

Two 75 ohm video inputs on one camera output can darken the picture. If the
screen or the capture looks dim, a video buffer is the fix. That has not been
measured on this camera.

If the meter check shows an AHD / HD analog signal instead of ordinary
composite (CVBS), stop. A composite capture device will not read AHD. Use an
AHD-to-USB capture device instead.

## Unverified

- Plug diameter (2.5 mm vs 3.5 mm), pinout, and camera supply voltage.
- That the video signal is CVBS, and whether it is NTSC or PAL.
- That any particular capture device enumerates on this Pi 5.
- Detection speed on a Pi 5. Timings so far are from a desktop CPU, plus a
  published Pi 5 figure for a different YOLO model, so Pi speed is an estimate.
- Detection quality on this camera's own picture. Tests used public underwater
  clips and synthetic clips, not footage from this camera.
- Detection has not been tried on this camera or on a Raspberry Pi.
- The trout clip, filmed from above on rocks, was missed (0 alerts).
- Cold-weather behaviour of the capture device and the tap.

## Setup on the Pi

1. Flash 64-bit Raspberry Pi OS to the card, boot, and connect the Pi to
   your Wi-Fi (or a phone hotspot when out of range).
2. Download the project to `/opt/fishcam`:

```bash
sudo apt install -y git
sudo git clone https://github.com/FishingDad/reel-time-fish-cam.git /opt/fishcam
sudo chown -R "$USER" /opt/fishcam
```

3. Install:

```bash
sudo apt update
sudo apt install -y python3-venv v4l-utils
cd /opt/fishcam
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

4. Plug in the capture device and list cameras:

```bash
.venv/bin/python -m fishcam cameras
```

5. Copy `config.example.json` to `/etc/fishcam/config.json`. Replace
   `https://YOUR-WEBHOOK-HOST/your/webhook/path` with your webhook URL.
   Set `web_password` to a password of your own, otherwise the phone view
   stays off.
6. Put the webhook key in `/etc/fishcam/fishcam.env`, copied from
   `systemd/fishcam.env.example`. Keep that file readable only by root and
   the service user (`chmod 600`). The key is read from the environment
   variable named by `webhook_key_env` (default `FISHCAM_WEBHOOK_KEY`).
   Do not put the key in the repository.
7. Dry run, which detects and saves stills but does not send:

```bash
.venv/bin/python -m fishcam run --dry-run --config /etc/fishcam/config.json
```

8. Check the photo route. This uploads one photo, downloads the link and
   compares the bytes. It does not call the webhook:

```bash
.venv/bin/python -m fishcam --config /etc/fishcam/config.json check-image-route --images still1.jpg
```

   Look for `"identical": true`.

9. Send one test alert:

```bash
.venv/bin/python -m fishcam --config /etc/fishcam/config.json send-test-alert --images still1.jpg still2.jpg still3.jpg
```

10. Start on boot:

```bash
sudo useradd --system --home /var/lib/fishcam --shell /usr/sbin/nologin fishcam || true
sudo usermod -aG video fishcam
sudo mkdir -p /etc/fishcam /var/lib/fishcam
sudo chown fishcam:fishcam /var/lib/fishcam
sudo cp systemd/fishcam.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fishcam
```

Shut down with the Pi 5 power button, or `sudo shutdown -h now`, before
cutting power.

## Where the photos go

The webhook that receives the alert only passes on a small amount of text, so
the photos are not put in the alert. They are uploaded first, and the alert
carries links to them.

**Default route: ntfy (image_route "ntfy").** ntfy is free, open-source
notification software. By default the Pi uploads to the public server
ntfy.sh. No account is needed, and nothing has to be opened on the home
router: the Pi only makes outgoing HTTPS connections.

- On first use the Pi creates a random 32-character topic name and saves it in
  ntfy_topic inside the data folder, readable only by the service user. Each
  photo is uploaded to that topic as a file named img1.jpg, img2.jpg or
  img3.jpg.
- ntfy answers with a link such as https://ntfy.sh/file/<random id>.jpg.
- **Who can see the photos:** anyone who has a photo link can open that photo,
  with no password. Anyone who knows the topic name can list the recent
  uploads on it. The random topic and the random link are the only protection,
  so treat the links as private and do not post them publicly. ntfy.sh keeps
  server logs (IP address and requested URL) for up to 60 days.
- **How long links last:** on ntfy.sh an uploaded photo is deleted after
  **3 hours**. After that the link stops working. The full-size stills stay on
  the Pi.
- Limits on ntfy.sh, from the ntfy documentation: each attachment up to 2 MB,
  20 MB of attachments stored per visitor, 250 messages per day, and 200 MB of
  traffic per day. A 960 px photo here is well under 2 MB.
- If the alert cannot be sent before a link is close to expiring (within
  15 minutes by default, link_expiry_margin_seconds), the Pi uploads the
  photo again and puts the new link in the alert.
- A self-hosted ntfy server can be used instead by setting ntfy_server, and
  ntfy_token or FISHCAM_NTFY_TOKEN if that server needs a login. A
  self-hosted server on the home network is not reachable from the internet
  unless it is published, which would mean opening the router or using a
  tunnel, so the public ntfy.sh server is the default.

**Why not email.** Email with photo attachments was the other option. It keeps
photos until they are deleted, and only the mailbox owner can open them, which
is more private. But an emailed photo has no https link, so the alert could not
point to it, and the receiver would have to read a mailbox instead. Sending
from Gmail also needs 2-Step Verification and an app password. Email is
therefore not included as a route. The route is chosen by image_route, and
another route can be added in fishcam/imageroute.py.

If an upload fails, or a downloaded link does not match the uploaded photo, no
alert is posted. The event stays in the queue on disk and is retried later.

## Alert body

POST JSON with Authorization: Bearer <key>. The body is kept under
1,500 bytes (alert_max_body_bytes); a larger body is not sent.

- event_id: unique, and the same if the alert is retried
- captured_at: ISO 8601 with offset
- duration_seconds
- detector_confidence
- images: up to 3 objects with filename (img1.jpg, img2.jpg, img3.jpg),
  mime_type (image/jpeg) and url (an https link to the photo)

Example:

```json
{"event_id":"fish-20261225-120000-1a2b3c4d","captured_at":"2026-12-25T12:00:00-05:00","duration_seconds":4.3,"detector_confidence":0.812,"images":[{"filename":"img1.jpg","mime_type":"image/jpeg","url":"https://ntfy.sh/file/AbCdEfGhIjKl.jpg"},{"filename":"img2.jpg","mime_type":"image/jpeg","url":"https://ntfy.sh/file/MnOpQrStUvWx.jpg"},{"filename":"img3.jpg","mime_type":"image/jpeg","url":"https://ntfy.sh/file/YzAbCdEfGhIj.jpg"}]}
```

If the clock was not synchronised, the body also has clock_synced: false
and captured_at_note.

Photo width, JPEG quality and photo count are configurable. Defaults are
width 960, quality 82, up to 3 photos. Photos narrower than 960 px are not
enlarged. The sender logs the HTTP status and the request body size, and never
logs the key. An HTTP 200 from the webhook only means the alert was accepted;
the photos are checked separately by downloading each link before sending.

## Commands

```text
python -m fishcam run [--source auto|0|file.mp4] [--dry-run] [--config config.json]
python -m fishcam cameras
python -m fishcam preview [--source 0]
python -m fishcam send-test-alert [--images a.jpg b.jpg c.jpg] [--small] [--dry-run]
python -m fishcam check-image-route [--images a.jpg]
python -m fishcam flush
python -m fishcam status
```

## Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Tests use generated clips, a local mock webhook and a local mock ntfy server.
They do not call the network.

## Licence

GNU Affero General Public License v3.0. See `LICENSE` and `THIRD_PARTY_NOTICES`.

The fish weights are a fine-tune of Ultralytics YOLOv8. Ultralytics treats
fine-tuned YOLO models as AGPL-3.0 and asks that a project using them be
released under AGPL-3.0 unless it has an Enterprise licence. The exported ONNX
file carries that licence in its metadata. The upstream weight notice is a
U.S. Government / Department of Commerce notice (no copyright in the United
States, royalty-free use outside it), and the training set is marked public
domain by NOAA Open Data. Those upstream terms do not remove the AGPL terms
Ultralytics attaches to the YOLO model.

The ONNX weights are included, under AGPL-3.0, so a Pi can be set up without
a separate model download. They may also be obtained from the Hugging Face
model page named in the notices and exported to ONNX.
