# scene-router

Say whether a photo was taken inside, outside at ground level, or from a drone.

![Photos that the small network answered right: two inside, two outside, two from a drone](media/works.jpg)

The 13 photos for the pictures were listed before the networks were trained (`tools/photos.json`). S1 got 8 of them
right. This picture shows the first two right answers of each class in that list; the five it got wrong or declined
are all shown [further down](#where-the-drone-scans-fail).

A 16 MB EfficientNet-B0 takes 4 ms on the processor for the network itself, and it is right for 95.4 per cent of 3,000 photos from the same
sources as its training photos (`results/heldout.json`). It also holds up on photos from other collections for inside
and outside: 95.4 per cent of 1,000 SUN397 inside photos, 96.2 per cent of 1,000 SUN397 outside photos and 97.8 per cent of
400 MIT Indoor 67 photos. It does **not** hold up for drone photos taken low or close to a building: on 100 frames
from two buildings it is right for 25 of them.

## Results

All figures come from one held-out run on 17 December 2026, made after the settings were frozen. The marks were written
first, in [PROTOCOL.md](PROTOCOL.md). Of nine marks, two were met and seven were missed. Every figure has its photos
counted next to it. The teacher is DINOv2 ViT-L/14 with a linear head. S1 is the student taught by the teacher, S0 the same
student trained without it. The classes are `inside`, `outside` (at ground level) and `drone`.

**Same source.** 1,000 photos per class: Places365 validation photos (the official inside and outside list) for inside
and outside, and VisDrone and UAVid photos from video sequences that are not in the training photos for drone.

| Model | Accuracy (n = 3000) | 95% interval | Inside recall (n = 1000) | Outside recall (n = 1000) | Drone recall (n = 1000) |
|---|---|---|---|---|---|
| B0 always the most common class | 33.3% | 31.6% to 34.9% | 100.0% | 0.0% | 0.0% |
| B1 CLIP ViT-B/32, zero-shot | 72.6% | 71.1% to 74.2% | 91.6% | 58.4% | 67.7% |
| B2 four picture statistics | 57.3% | 55.6% to 59.0% | 46.9% | 53.6% | 71.4% |
| Teacher: DINOv2 ViT-L/14 frozen, linear head | 95.2% | 94.4% to 95.9% | 92.6% | 93.3% | 99.8% |
| S0 EfficientNet-B0 alone | 94.8% | 93.9% to 95.5% | 92.1% | 93.2% | 99.0% |
| S1 EfficientNet-B0 taught by the teacher | 95.4% | 94.6% to 96.2% | 92.9% | 94.0% | 99.4% |

**Different source.** Photos that were never used for training or tuning, from other collections. Each set holds one
class, so each figure is the recall of that class. Inside and outside are SUN397 test photos (categories matched to the
Places365 list by name) and MIT Indoor 67. Drone is 100 frames of two buildings, flown at a different
place and time, under a licence that allows showing them.

| Model (recall of the one class of each set) | SUN397 inside (n = 1000) | SUN397 outside (n = 1000) | MIT Indoor 67 inside (n = 400) | Drone scans (n = 100) | Mean of SUN397 inside, SUN397 outside, drone scans |
|---|---|---|---|---|---|
| B0 always the most common class | 100.0% | 0.0% | 100.0% | 0.0% | 33.3% |
| B1 CLIP ViT-B/32, zero-shot | 97.2% | 57.7% | 98.5% | 76.0% | 77.0% |
| B2 four picture statistics | 46.5% | 63.7% | 43.0% | 42.0% | 50.7% |
| Teacher: DINOv2 ViT-L/14 frozen, linear head | 95.9% | 96.4% | 98.5% | 32.0% | 74.8% |
| S0 EfficientNet-B0 alone | 94.2% | 95.8% | 96.0% | 23.0% | 71.0% |
| S1 EfficientNet-B0 taught by the teacher | 95.4% | 96.2% | 97.8% | 25.0% | 72.2% |

S1 on the same-source test (rows: true class, columns: answer)

|  | inside | outside | drone |
|---|---|---|---|
| true inside | 929 | 71 | 0 |
| true outside | 56 | 940 | 4 |
| true drone | 0 | 6 | 994 |

S1 on SUN397 and the drone scans together (rows: true class, columns: answer)

|  | inside | outside | drone |
|---|---|---|---|
| true inside | 954 | 44 | 2 |
| true outside | 35 | 962 | 3 |
| true drone | 11 | 64 | 25 |

The drone photos that S1 gets wrong are called outside (64 of 100) or inside (11 of 100). Where the errors between drone and outside are:

| Set | Outside called drone | Drone called outside | Inside called drone | Drone called inside |
|---|---|---|---|---|
| Same-source test (n = 3000) | 4 | 6 | 0 | 0 |
| SUN397 outside (n = 1000) | 3 | 0 | 0 | 0 |
| Drone scans (n = 100) | 0 | 64 | 0 | 11 |

### Where the drone scans fail

For each of the 100 frames I read the camera pitch (0 is level, -90 is straight down) and the height above the take-off point from the file.

| Scan frames by | Bin | Frames | Teacher recall | S0 recall | S1 recall |
|---|---|---|---|---|---|
| Camera pitch | steeper than -60 | 42 | 66.7% | 31.0% | 33.3% |
| Camera pitch | -60 to -20 | 25 | 16.0% | 36.0% | 44.0% |
| Camera pitch | shallower than -20 | 33 | 0.0% | 3.0% | 0.0% |
| Height above take-off | up to 4 m | 19 | 0.0% | 5.3% | 0.0% |
| Height above take-off | 4 to 10 m | 31 | 0.0% | 12.9% | 12.9% |
| Height above take-off | above 10 m | 50 | 64.0% | 36.0% | 42.0% |

Both buildings were flown under 16 m with the camera swept from straight down to slightly upward, so the frames at 1 to
4 m with the camera level are photos of a wall that look like ground-level photos. I labelled every frame `drone` because
of how it was taken. A person looking at a frame at 1 m would call it outside. The mark for this case (mark 9) was a low
bar, 70 per cent, and S1 got none of the 33 frames shallower than -20 degrees. The teacher got none as well. The frames
straight down from about 13 m, which look like a roof texture and not like a city seen from above, are also mostly wrong (33.3 per cent for S1).

![Drone frames and a room that S1 got wrong or declined](media/misses.jpg)

### Distillation

| Test | S0 (no teacher) | S1 (teacher) | S1 minus S0 (95% interval of the paired difference) |
|---|---|---|---|
| Same-source test (3 classes, accuracy) | 94.8% | 95.4% | +0.7 points (+0.1 to +1.2) |
| Different source (mean of the three recalls) | 71.0% | 72.2% | +1.2 points (-0.9 to +3.2) |
| SUN397 inside (n = 1000) | 94.2% | 95.4% | +1.2 points |
| SUN397 outside (n = 1000) | 95.8% | 96.2% | +0.4 points |
| MIT Indoor 67 inside (n = 400) | 96.0% | 97.8% | +1.8 points |
| Drone scans (n = 100) | 23.0% | 25.0% | +2.0 points |

Learning from the teacher gave +0.7 points on the same-source test, and the interval of the paired difference stays above
zero there (+0.1 to +1.2). On the different-source mean the gap is +1.2 points and the interval includes zero. With one
seed per student I do not claim that distillation helped. The teacher is only 0.4 points better than S0 on the same-source
test (95.2 and 94.8 per cent), so there was little to hand down.

### Not sure

The threshold is chosen on the tuning photos: the lowest probability, in steps of 0.01 up to 0.99, at which the accuracy on the
kept photos is at least 98 per cent. No value reached it for S1, so the rule gave 0.99 (S1 is 97.7 per cent right on the
71.6 per cent of tuning photos that it keeps at that value).

| Test (threshold 0.99) | Accuracy with no declining | Declined | Accuracy on the photos kept | Photos kept |
|---|---|---|---|---|
| Same-source test (n = 3000) | 95.4% | 28.2% | 99.3% | 2155 |
| SUN397 inside (n = 1000) | 95.4% | 29.8% | 99.7% | 702 |
| SUN397 outside (n = 1000) | 96.2% | 35.7% | 98.9% | 643 |
| MIT Indoor 67 inside (n = 400) | 97.8% | 20.8% | 100.0% | 317 |
| Drone scans (n = 100) | 25.0% | 59.0% | 31.7% | 41 |

On the inside and outside sets the rule works as intended: 98.9 to 100 per cent right on the photos that are kept, at the
price of declining 21 to 36 per cent of the photos. On the drone scans it does not help. S1 is confidently wrong, so
declining 59 per cent of the frames still leaves 31.7 per cent right on the rest.

### Size and speed

| Model (ONNX, float32) | File size | Median time of the network for one input on the processor (30 runs) | Largest difference of the softmax from PyTorch |
|---|---|---|---|
| Teacher | 1217.97 MB | 191 ms | 1.1e-06 |
| S0 | 16.04 MB | 4 ms | 8.3e-07 |
| S1 | 16.04 MB | 4 ms | 1.2e-05 |

Median of 30 runs on one random input on this PC's processor (AMD, all cores), while other jobs were also running. The
teacher and CLIP were run with PyTorch on the GPU for the results; S0 and S1 were run from their ONNX files with ONNX Runtime, as shipped.

### Marks

| Mark, set before the run | Result | Figures |
|---|---|---|
| 1. Same-source accuracy at least 95% (teacher and S1) | met | teacher 95.2%, S1 95.4%, n = 3000 |
| 2. Different source: mean at least 90%, each at least 85% | **missed** | mean 72.2%; SUN397 inside 95.4%, SUN397 outside 96.2%, drone scans 25.0% |
| 3. S1 within 2 points of the teacher | **missed** | same source: teacher minus S1 -0.2 points; different source +2.6 points |
| 4. Distillation helps (at least 1 point, interval above zero, same source not worse) | **missed** | different source S1 minus S0 +1.2 points (interval -0.9 to +3.2); same source +0.7 points |
| 5. Size and speed (S1 at most 25 MB and 50 ms, 10 times below the teacher) | met | S1 16.04 MB, 4 ms; teacher 1217.97 MB, 191 ms; difference 1.2e-05 |
| 6. S1 beats B0, B1 and B2 | **missed** | same source / different source: B0 33.3% / 33.3%; B1 72.6% / 77.0%; B2 57.3% / 50.7%; S1 95.4% / 72.2% |
| 7. Not sure: at least 95% right on the rest and at most 25% declined | **missed** | threshold 0.99; sun_inside kept accuracy 99.7%, declined 29.8%; sun_outside kept accuracy 98.9%, declined 35.7%; scan_drone kept accuracy 31.7%, declined 59.0% |
| 8. B2 at most 70% on drone against outside | **missed** | B2 drone against outside 74.2% |
| 9. Drone recall at least 70% on low camera pitch | **missed** | S1 recall on scan frames shallower than -20 degrees 0.0% (n = 33) |

## What the misses are, and what I do not know

**The drone class does not carry over to close-up drone photos.** The drone training photos are VisDrone (5,318 photos
in the training set, mostly city streets and squares seen from above, some of them dark night frames) and 82 UAVid frames. None is a close-up of a
wall or a roof at a few metres. A model that learns "drone" from them learns a kind of scene, not a camera position. In
the frames I looked at after the run, the low ones are walls and lawns, and the high ones are roof surfaces.
Nothing in the training photos looks like these. That is the case I started from, and this model does not solve it.

**CLIP, with no training, did better on this set than my trained networks.** Zero-shot CLIP ViT-B/32 recognised 76.0 per
cent of the scan frames as drone, against 25.0 for S1 and 32.0 for the teacher. It is much worse on inside and outside
(57.7 per cent of SUN397 outside photos) and 72.6 per cent on the same-source test. Mark 6 (S1 beats every baseline) is missed because of this one baseline
on the different-source mean.

**The sources may be told apart by plain statistics.** Baseline B2 uses four numbers per picture (JPEG size, sharpness,
saturation, brightness) and no content. It separates drone from outside with 74.2 per cent accuracy on the same-source
test. The mark said 70. So the same-source drone figure (99.4 per cent recall for S1) is probably partly the look of the VisDrone files, many of them
dark night frames, in spite of the common preparation of every photo. I cannot say how much.

**The different-source set for drone is small and not independent.** 100 frames of two buildings at one site with one
camera. Neighbouring frames are near duplicates. The result says S1 fails on this site. It does not say how often it would
fail on drone photos in general. I did not find a drone collection with a licence that allows use and low or oblique
views of many buildings. The frames that are public and under CC BY are these.

**Inside and outside are measured against a list I did not make.** The official Places365 list calls a category inside or
outside as a whole, so some photos have the wrong label (a balcony, a porch, a stadium). The SUN397 labels come from
matching category names to that list, with a rule for names that end in indoor or outdoor (150 inside and 192
outside categories of 397 kept). Places365 and SUN397 share category names and part of their origin, and I did not check
for photos that are in both. So the SUN397 figures are less independent than the word "different" suggests.

**One seed, one student size, one teacher.** The gap between S0 and S1, and between S1 and the teacher, is inside what a
second seed could move.

**The teacher is a linear head on frozen features.** It reached 93.3 per cent on the tuning photos. It was not tuned
beyond three values of the weight decay.

**Changes after the plan.** The not-sure rule had a bug before the run (it allowed a threshold of 1.00) and was fixed
before the held-out run; see the amendments in the protocol. No change to the method or the results was made after the
run. At publication the download addresses were pinned to fixed revisions (`tools/_revisions.py`); they give the same file
lists and the same photos.

## Use

The command line needs the exported student. It is not in the repo, because the Places365 and VisDrone photos it learned
from are for research or non-commercial use only. To make it, about 40 minutes on a GPU after about 5 GB of downloads (more
for the test sets):

```
pip install -e ".[train]"
python tools/list_sources.py                                   # only if you want to rebuild tools/sources.json
python tools/fetch.py --out RAW --sets visdrone uavid places_val drone_scans mit_indoor
python tools/build_cache.py --raw RAW --out CACHE --part train
python tools/train_teacher.py --cache CACHE --out RUN
python tools/train_student.py --kind s1 --cache CACHE --teacher RUN/teacher_head.pt --out RUN/s1
python tools/export_onnx.py --kind student --weights RUN/s1/student.pt --out s1.onnx
```

```
pip install -e .
scene-router photo.jpg other.jpg --model s1.onnx
scene-router photo.jpg --model s1.onnx --json
scene-router photo.jpg --model s1.onnx --threshold 0.9
```

The command prints one line per photo: the answer and its probability. It answers `not sure` when the largest
probability is below the threshold (default: the value in the `.json` file beside the model, written by
`tools/tune.py`, which needs the teacher head and S0 as well, and is 0.99 for the run above; 0 turns the rule off). An unreadable photo is reported on the error stream, the
other photos are still answered, and the exit code is 1.

```python
import cv2
from scene_router.onnx_model import Router

rgb = cv2.imread("photo.jpg")[:, :, ::-1].copy()
reading = Router("s1.onnx").read(rgb)       # label, best, probabilities, confidence, declined
```

## How it works

1. **One preparation for every photo** (`scene_router/prep.py`). The short side is scaled to 256 pixels, the centre
   256 by 256 is cut, and every photo except the Places365 ones (already small JPEG files) goes through JPEG at quality 75
   and back. The aim is that the size and the compression of the source do not give the class away. It only partly works
   (see B2 above). The network sees the picture at 224 pixels.
2. **Teacher** (`scene_router/nets.py`). DINOv2 ViT-L/14, frozen, with a linear head on the class token joined with the
   mean patch token, fitted on features of the training photos and their mirror images.
3. **Student.** EfficientNet-B0 with ImageNet weights, 4,000 steps of 128 photos, AdamW, bf16, random crop, mirror and a mild
   brightness and contrast change. S1 minimises half the cross-entropy on the label and half the KL divergence to the
   teacher's answer on the same crop (temperature 2). S0 uses the label only.
4. **Not sure** (`scene_router/threshold.py`). Decline when the largest probability is below a threshold chosen on the tuning photos.
5. **Data split** (`tools/_split.py`). Every choice is a hash of a name, never of what is in the photo. Drone photos are grouped by video
   sequence, and a sequence is on one side only. Places365 photos are grouped in the blocks of 100 that they come in.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 53 ways and checks that the tests notice each one
```

The tests use drawn pictures and tiny stand-in networks, so they need no download and no GPU. To repeat the
measurements: the steps under Use, then `tools/build_cache.py --part test` and `tools/tune.py` and `tools/evaluate.py` (which
refuses to run a second time), `tools/export_onnx.py` for the teacher and S0, `tools/tables.py` and `tools/demo.py`.

## What was run, December 2026

- 71 tests and 53 of 53 deliberate mistakes caught, on Windows with Python 3.12.
- The command line run by hand on photos with PyTorch blocked from loading: it needs only ONNX Runtime, OpenCV and NumPy.
- On GitHub: 71 tests and 53 of 53 deliberate mistakes caught on Python 3.11 and 3.13, Linux, processor build of PyTorch
  ([run 50120822568](https://github.com/MUGHEES-V/scene-router/actions/runs/50120822568)).
- Teacher head (128 s), S0 (413 s) and S1 (1,596 s) on an RTX 5080, one seed each (`results/training/`, `results/teacher.json`),
  about 0.6 GPU hours with tuning and the rehearsal.
- Tuning on 1,800 photos (`results/tuning.json`), a rehearsal of the whole evaluation on them (`results/rehearsal.json`), and one
  held-out run (`results/heldout.json`) of 5,500 photos. SHA-256 of the frozen files: `results/frozen.json`.

Not run: a second seed, other student sizes, a teacher with a trained backbone, any drone photos at low height in the
training set (the case that matters most), a person labelling the scan frames by what they show, a check for photos shared by Places365 and
SUN397.

## Where this comes from

I worked on routing property photos into inside, outside and drone for a property-media platform. This is a rebuild written from scratch on public data. It has no code, pictures or
figures from that work.

## Credits

None of the datasets below is in this repo. `tools/fetch.py` and `tools/build_cache.py` read them from the places named,
at the fixed revisions of `tools/_revisions.py`.

- [Places365](http://places2.csail.mit.edu/), Zhou, Lapedriza, Khosla, Oliva and Torralba. The download page says "for academic research
  and education purposes". Training photos from the Hugging Face copy `ljnlonoljpiljm/places365-256px` (no licence stated there),
  validation photos from `rumenguin/places365-val` (tagged MIT by its uploader, which does not cover the photos). The inside and outside list is
  `IO_places365.txt` of the Places365 repository (MIT licence).
- [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), Zhu et al., "Detection and Tracking Meet Drones Challenge", TPAMI 2021. Read from the FiftyOne copy
  `Voxel51/VisDrone2019-DET`. The project pages state no licence. The copy's metadata says CC BY-SA 3.0 and its text says CC BY-NC-SA 3.0, with the copyright held by the
  AISKYEYE team of Tianjin University. I treat it as non-commercial research data.
- UAVid, Lyu et al., read from `dronefreak/UAVid-2020`, which says CC BY-NC-SA 4.0. I did not find the original terms.
- [SUN397](https://vision.princeton.edu/projects/2010/SUN/), Xiao et al., CVPR 2010, from the copy `tanganke/sun397` (no licence stated). The project page no longer answers, so I could not read its terms.
- [MIT Indoor 67](https://web.mit.edu/torralba/www/indoor.html), Quattoni and Torralba, from `u5753411/MIT-Indoor-Scenes` (tagged ODbL by the uploader). The original page says
  "The images provided here are for research purposes only" and states no licence.
- [Drone Building Scans](https://huggingface.co/datasets/Matt1up/drone-building-scans), Matt1up, CC BY 4.0 (read in its LICENSE file): the 100 test frames, and the frames `scan-a` to `scan-d` in the pictures.
- DINOv2, Oquab et al., [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large), Apache 2.0. CLIP, Radford et al., `openai/clip-vit-base-patch32`
  (the code repository is MIT, the model card has no licence tag). EfficientNet-B0 of torchvision with ImageNet weights; I did not verify the terms of the weights.
- Photos for the pictures, from Wikimedia Commons and the dataset above, full list in [tools/photos.json](tools/photos.json):
  `room-a`, `room-f`, `house-a` and `house-d` by w_lemay, CC BY-SA 2.0; `room-d` by Jeremy Levine, CC BY 2.0; `grey-a` by Elliott Brown, CC BY-SA 2.0;
  `road-a` by W.carter, CC0; `aerial-a` ([Drone Photography Hillcrest San Diego](https://commons.wikimedia.org/wiki/File%3ADrone_Photography_Hillcrest_San_Diego.jpg))
  by Redideo, photo by Drone Company San Diego, CC BY-SA 4.0; `aerial-b` ([Downtown Naperville Aerial](https://commons.wikimedia.org/wiki/File%3ADowntown_Naperville_Aerial.jpg))
  by Lectrician2, CC BY-SA 4.0; `scan-a` to `scan-d` by Matt1up, CC BY 4.0.
  `media/works.jpg` and `media/misses.jpg` are changed from these photos (cut, resized, with the answer written under them); the parts from CC BY-SA photos stay
  under the same licence, CC BY-SA.

The code is under the [MIT licence](LICENSE).
