# Hippocampus Segmentation in 3D MRI

**A model that outlines the hippocampus is only useful if we know when it fails, and whether its mistakes change the measured volume.**

![MRI slice, expert outline and 3D shape](assets/cover.png)

*Real data: one scan from the dataset with the expert's labels. No model output is shown here.*

> **Status:** code complete and tested. The full experiment has not been run yet, so there are no results below.

## The question

The hippocampus is a small part of the brain that is central to memory. Its volume matters to doctors because it shrinks in conditions such as Alzheimer's disease. Outlining it by hand is slow, so models do it instead.

Most projects report one average score and stop. An average can hide a few very bad scans, and a good overlap score does not guarantee a correct volume. This project asks two further questions:

1. **Where does it fail?** The worst scan is always shown next to the typical and the best one.
2. **Is the volume right?** The model's volume is compared with the expert's, scan by scan.

## What is measured

| Measure | Question | Good value |
|---|---|---|
| **Dice** | How much do the model and expert overlap? | Close to 1 |
| **HD95** | How far apart are the two surfaces, ignoring the worst 5%? | Close to 0 mm |
| **Volume error** | Is the measured size right? | Close to 0 mm³, with a narrow range |

Dice and HD95 are reported separately for the front (anterior) and back (posterior) parts.

## Method

![Method](assets/method.png)

- **Input:** small MRI volumes cropped around the hippocampus, 1 mm voxels, padded to 48×64×48
- **Model:** a small 3D U-Net with 1.4 million weights
- **Loss:** cross-entropy plus Dice
- **Training:** 60 epochs, batches of 4, small random shifts and brightness changes
- **No flipping:** left and right are not the same in the brain
- **Choosing the model:** best validation Dice; the test scans are used once at the end

## Results

Not run yet. After running the steps below, these files appear in `results/`:

| File | What it shows | What to look for |
|---|---|---|
| `table.md` | Scores per part and the volume error, ready to paste here | The worst scan, not only the mean |
| `figures/cases.png` | Worst, typical and best scan, in 2D and 3D | What the failures have in common |
| `figures/volume.png` | Volume difference for each scan | An average away from 0 means the model is always too big or too small |
| `scans.csv` | Every test scan, worst first | |

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/hippocampus-3d-segmentation.git
cd hippocampus-3d-segmentation
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                  # tests on made-up shapes, takes about a minute
python -m hippocampus.train --quick     # downloads the data (28 MB), then trains briefly on 8 scans
```

### 3. Run the experiment

```bash
python -m hippocampus.train
python -m hippocampus.evaluate          # writes the figures and the table
```

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 60 | Passes over the training scans |
| `--batch-size` | 4 | Lower it if the GPU runs out of memory |
| `--width` | 16 | Size of the network; 8 is much lighter |

## Files

```
hippocampus/
  data.py       downloads, splits and pads the scans
  model.py      3D U-Net and loss
  metrics.py    Dice, HD95 and volume
  train.py      training and test predictions
  evaluate.py   scores, 3D views and figures (start here)
tests/          checks the measures on shapes with known answers
assets/         README images and the script that draws them
results/        created by the experiment
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Try another network | `UNet3D` in `model.py` |
| Add rotations or stretching | `augment` in `train.py` |
| Find out how few scans are enough | Shorten `split["train"]` in `train.py` |
| Estimate which scans the model is unsure about | `predict` in `train.py`: average several trained models |
| Add another measure | `metrics.py`, then `score_all` in `evaluate.py` |

## Limitations

- The scans are already cropped around the hippocampus. On a full brain scan, it would have to be found first.
- All scans come from one hospital, so other scanners may give worse results.
- The test set has 39 scans, so small differences between models may be chance.
- This is a learning project, not a medical tool.

## Data

[Medical Segmentation Decathlon](http://medicaldecathlon.com/), Task 04 Hippocampus, 260 labelled scans, CC BY-SA 4.0. The scans are not stored in this repo. The cover image is drawn from one of them and is shared under the same license.
