# Ctenophore landmarker

Places the 12 TA landmarks on raw photos. **A person must check every photo before its numbers are used.**

## How to use it

1. Put raw TA photos (.tif) in a folder. Keep other planes out, or put PA/OA in their file names.
2. Drag the folder onto `Drag image folder here (TA).bat`.
3. A new folder appears next to it, named `<your folder> - AI landmarks`.
4. **Check the points:** drag that **AI landmarks** folder onto `Review AI landmarks (drag the AI landmarks folder here).bat`. A page opens in your browser:
   - Drag any wrong point into place, then press **Enter**. That saves the photo as checked and opens the next unchecked one.
   - **Mouse wheel** zooms, dragging empty space moves the picture, **Z** undoes, **R** resets the photo, **N** puts 6 and 7 at the midpoint of 1 and 2 (no lobe).
   - Keep the black window open while you work. You can stop any time; next time it starts at the first unchecked photo.
   - (You can still fix points in ImageJ instead: File > Save, then drag the original folder onto the first .bat again.)

Your original photos are never changed. To start a photo over, delete its `AI_dots` file and run again.

Checked photos are listed in `reviewed.csv`. Only checked photos are used in the analysis and for retraining the AI, so checking photos also makes the AI better (see "Retraining" below).

## Analysing the experiments

The `analysis` folder turns landmarks into results:

1. Check `analysis\design.csv`. It says which folder is which group (line, temperature, density) and which to include. Confirm the groups before using the results.
2. Double-click `analysis\Run analysis.bat`. It collects every landmark set from the included folders in Downloads (hand-labelled, and AI ones that have been checked), runs the R analysis, and opens `analysis\results\report.html`.

The report has shape ratios over time for each group (width, pharynx, tentacle bulbs, comb row, lobes), the share of animals with lobes, body length in pixels, mixed-model tests (each container is measured on several dates), and data notes (duplicates, wrong-side landmarks, missing dates). `results\unit_means.csv` has one row per container per date if you want to do your own analysis in R or Excel. The R code is `analysis\analyze.R`.

Shape is measured as ratios to body length, so it doesn't depend on zoom. Results are exploratory until the design is confirmed with Dr. Edgar.

## Retraining

After more photos are checked, retrain on hand-labelled plus checked photos:

```powershell
.venv\Scripts\python.exe landmarker.py train "folder of landmarked photos" "another folder - AI landmarks"
```

List every folder to learn from. Unchecked AI photos are skipped automatically.

## What you get

| File | What it is |
|---|---|
| `AI_dots....tif` | The photo with 12 ImageJ points |
| `AI_Results....csv` | The points' coordinates, in ImageJ's Measure columns |
| `measurements.csv` | One row per photo with the distances |
| `previews` | Small pictures for a quick look. Red points are the least certain |

Distances are in **pixels**. Landmarks 11-12 are labelled AECL; the protocol diagrams disagree on that name, so confirm it.

## How accurate it is

Not measured yet: the model is being retrained on more accurate landmarks. After retraining, run `test` on the labelled folders to measure the error on animals the model hasn't seen:

```powershell
.venv\Scripts\python.exe landmarker.py test "folder of landmarked photos"
```

Red points are only the model's own guess at where it is unsure. They do **not** catch every mistake, so check every point.

## PA and OA

Not available yet. Each needs at least 80 landmarked photos. To train, in PowerShell:

```powershell
.venv\Scripts\python.exe landmarker.py train "folder of landmarked photos" --plane PA
```

## Setting up on another computer

There is no trained model or lab data in this repository. Train a model first (see "Retraining"); it is saved as `model_TA.pt` next to `landmarker.py`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of torch and torchvision from pytorch.org first. Copy `analysis\design.example.csv` to `analysis\design.csv` and fill in your folders.
