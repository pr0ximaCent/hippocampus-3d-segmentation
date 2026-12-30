# Hippocampus Segmentation in 3D MRI

**A model that outlines the hippocampus is only useful if we know when it fails, and whether its mistakes change the measured volume.**

![MRI slice, expert outline and 3D shape](assets/cover.png)

*Real data: one scan from the dataset with the expert's labels. No model output is shown here.*

**Short answer:** on 42 unseen scans the model reached a mean Dice of 0.87, and 0.79 on the worst one. But it measured the volume 3.6% too large on average, and the smallest hippocampi were affected most.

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

177 scans for training, 41 for choosing the model, 42 for testing. The 42 test scans come from 26 people who appear nowhere else.

| Part | Dice (mean) | Dice (worst scan) | Boundary error, HD95 (median) |
|---|---|---|---|
| Anterior | 0.882 | 0.792 | 1.00 mm |
| Posterior | 0.867 | 0.769 | 1.00 mm |

### Where does it fail?

![Worst, typical and best test scan, in 2D and 3D](results/figures/cases.png)

*Expert and model are shown on the same slice.*

There were no complete failures. Even in the worst scan (0.79) the shape and place are right. The mistakes are at the edge, and at the border between the front and the back part, which lies in a slightly different place. The model's surfaces are smoother than the expert's.

### Is the volume right?

![Volume difference for every test scan](results/figures/volume.png)

- **Slightly too large:** +105 mm³ on average, which is 3.6%. The 95% range is -153 to +363 mm³.
- **Single scans can be far off:** 14 of 42 were wrong by more than 5%, and 4 by more than 10%.
- **Small hippocampi are overestimated most:** +178 mm³ (6.5%) in the smallest third, against about +70 mm³ (2%) in the others. A small hippocampus is exactly what a doctor looks for, so this error would hide part of the finding.
- **A good Dice does not guarantee a good volume.** The scan with the largest volume error (+16%) had a normal Dice of 0.87. The scan with the second-worst Dice (0.79) had a volume error of only 1%.

Every test scan is listed in [`results/scans.csv`](results/scans.csv).

## A trap in this dataset

The scans come in pairs: 001 and 002 are the two sides of the same brain, 003 and 004 of the next one, and so on. The dataset does not say this in its files. It shows in the brightness, which is almost identical within these pairs and clearly different between neighbours from different pairs. The numbers also fit: the files hold 390 scans, and the dataset paper reports 195 people.

If the scans are split at random, the left side of a brain can be used for training and the right side for testing. The first version of this project did exactly that, and 29 of its 39 test scans had their other side in training or validation. Its mean Dice was 0.883. With the corrected split it is 0.874. The test scans are not the same, so the difference is only a rough guide to the effect.

The split now keeps both sides together (`person` and `split_cases` in `data.py`), and a test checks it.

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
  data.py       downloads and pads the scans, splits them by person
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
- The test set has 42 scans from 26 people, and the model was trained once. Small differences between models may be chance.
- Which scans belong to the same person was worked out from their numbers and brightness. The dataset does not confirm it.
- The people were healthy or had a psychotic disorder. Hippocampi shrunken by dementia were not tested.
- This is a learning project, not a medical tool.

## Data

[Medical Segmentation Decathlon](http://medicaldecathlon.com/), Task 04 Hippocampus, 260 labelled scans, CC BY-SA 4.0. The scans are not stored in this repo. The cover image is drawn from one of them and is shared under the same license.
