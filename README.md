# SLD 45 Weather Operations – 3km Brief Portal

GitHub Pages site that renders HRRR / RRFS (3 km) and GFS / ECMWF (0.25°) planning maps for the
Florida Space Coast and builds the SLD 45 PowerPoint brief in the browser.

## Setup (one time)

1. Create a new repo and upload everything in this folder (keep the `.github` folder; it is hidden
   on macOS/Linux, so check it uploaded).
2. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
3. **Actions tab →** enable workflows if prompted → **Build SLD 45 brief maps → Run workflow.**
   - Tick **probe** for a first diagnostic run (prints the model cycles found and the GRIB fields
     matched, no deploy). Then run again unticked to render and deploy.
4. The site appears at `https://<username>.github.io/<repo-name>/`.

The workflow then runs automatically at about 04:40 and 16:40 ET (edit the `cron` lines in
`.github/workflows/brief.yml` to change). A full run renders ~440 map images and takes roughly
10–20 minutes.

## Using the page

- **Weather Model / Product** – HRRR or RRFS (simulated reflectivity or 3-hr precip, GFS for days 3–7),
  GFS, or ECMWF.
- **Cloud cover** switch – adds model total cloud cover as light gray shading.
- **Click any day's maps** to open the 2-hourly picker and choose the two times for that day's slide.
  Choices apply to that calendar day for every product (nearest available time for 3-hourly models)
  and are remembered in your browser.
- **Generate & Download PowerPoint** – title, forecast overview, tropical (NHC), one slide per day,
  and CPC 8–14 day outlook.

## Logos

The SLD 45 delta, Freedom 250 flag and 250 seal are embedded in `site/index.html`, so nothing else is
needed. For sharper logos, add high-res originals to `site/assets/` named `sld45.png`, `f250.png`
and `seal250.png` (`.jpg` also works); the page uses them automatically.

## Files

| File | Purpose |
|---|---|
| `render_maps.py` | Downloads model data with Herbie, renders map stamps, legends and `manifest.json` into `site/` |
| `requirements.txt` | Python dependencies (needs `herbie-data>=2026.11.0` for the operational RRFS bucket) |
| `.github/workflows/brief.yml` | Scheduled build + GitHub Pages deploy |
| `site/index.html` | The portal page and PowerPoint builder |

## Data sources

- HRRR: AWS `noaa-hrrr-bdp-pds` (NOMADS fallback)
- RRFS: AWS `noaa-rrfs-ops-pds` (NOMADS fallback)
- GFS 0.25°: AWS `noaa-gfs-bdp-pds` (NOMADS fallback)
- ECMWF IFS 0.25° open data: Google Cloud mirror first, then data.ecmwf.int, Azure, AWS
- NHC 7-day outlook and CPC 8–14 day outlooks: downloaded each run
