# SIZZR foot scan

Print the sheet, stand on it, take one photo. SIZZR measures your foot to the millimetre, in the browser. Photos never leave the device.

A prototype by [YBI Creative](https://www.ybicreative.com.au).

## Local

```bash
python3 -m http.server 8766
```

Open http://localhost:8766/ — use localhost or HTTPS if you want the phone camera.

## Deploy

Static site on Render. `render.yaml` publishes this folder as-is (no build). The OpenCV.js scanner is included (~13 MB).
