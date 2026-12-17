# Protocol

Written and committed before any test-side photo was run through any model, any statistic or any script of mine
(photos of the test side were only downloaded). The marks below were set before any result existed.

## The task

A photo goes in. The answer is one of three: `inside`, `outside` (at ground level) or `drone` (taken from an aircraft,
looking down or across from above the roofs). The thing to build is a small network that answers fast on the processor,
and a way to say "not sure". The small network learns from a large frozen one (the teacher). Two questions are asked
of it: how well does it do on photos from sources it never saw, and does learning from the teacher help at all.

## What I had seen before writing this

- File lists and dataset cards of every source, the licence pages (below), and the footer (row groups and label range)
  of one SUN397 parquet file. No photo of any source had been opened or shown to a model.
- The card of the drone building scans says that both buildings were flown under 16 m with the camera swept from
  straight down to slightly upward. So some frames of that set look like ground-level photos of a building. I expect
  the drone-against-outside errors to be there, and I did not change the plan because of it.
- From an earlier repo of mine (photo-straighten) I know how the Hugging Face copy of Places365 is laid out. Nothing
  else carries over.

## Sources and licences, as read

| Use | Source | What I read |
|---|---|---|
| Training and tuning, inside and outside | Places365 training photos, 256 px (Hugging Face copy `ljnlonoljpiljm/places365-256px`) | The download page of the project says the data is "for academic research and education purposes". The copy has no licence tag. Not committed. |
| Same-source test, inside and outside | Places365 validation photos (copy `rumenguin/places365-val`, tagged MIT by its uploader; that tag does not cover the photos) | As above. The inside and outside list is the official `IO_places365.txt` of the Places365 repository (MIT licence). Not committed. |
| Training, tuning and same-source test, drone | VisDrone2019-DET (copy `Voxel51/VisDrone2019-DET`) | The project pages (GitHub, aiskyeye.com) state no licence. The copy's metadata says CC BY-SA 3.0 and its text says the data is distributed under CC BY-NC-SA 3.0 with the copyright held by the AISKYEYE team, Tianjin University. The two disagree. I treat it as non-commercial research data. Not committed. |
| Training, tuning and same-source test, drone | UAVid (copy `dronefreak/UAVid-2020`) | The copy says CC BY-NC-SA 4.0. A web search also showed a listing that says CC BY-SA 4.0. I did not find the original terms. Treated as non-commercial. Not committed. |
| Different-source test, inside and outside | SUN397 test photos (copy `tanganke/sun397`) | The project page no longer answers (redirect, then 404), so I could not read its terms. The copy has no licence tag. Not committed. |
| Different-source test, inside | MIT Indoor 67 (copy `u5753411/MIT-Indoor-Scenes`, tagged ODbL by the uploader) | The original page says "The images provided here are for research purposes only" and states no licence. Not committed. |
| Different-source test, drone | Drone building scans, two commercial buildings (`Matt1up/drone-building-scans`) | CC BY 4.0, read in its card and its LICENSE file. Photos from August 2026. Pictures from it may be shown with credit. |
| Teacher | DINOv2 ViT-L/14 (`facebook/dinov2-large`) | Apache-2.0 (tag of the model card). |
| Baseline | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | The card has no licence tag. The code repository of CLIP is MIT. |
| Student | EfficientNet-B0 of torchvision with ImageNet weights | Code BSD-3. I did not verify the terms of the weights. |

No photo of any of these is put in the repo, except credited freely licensed photos for the demonstration pictures.

## Classes and photos

Classes: `inside` 0, `outside` 1, `drone` 2. All photos go through one preparation (`scene_router/prep.py`): scale to
256 px on the short side (area averaging), cut the centre 256 by 256, and, for every source except Places365 (whose
photos are already small JPEG files), encode as JPEG at quality 75 and decode again. The aim is that the size and the
compression of the source are not a way to tell the classes apart. Whether it works is checked (mark 8).

Same-source side (Places365 and the drone sets):

- **inside, outside, training and tuning:** one block of 100 consecutive photos from the training file of each of the
  365 categories, labelled by the official inside and outside list (161 categories inside, 204 outside). A block is a
  unit: about one in ten blocks (by a hash of the block id) goes to tuning, the rest to training. Up to 5,400 photos per
  class for training and 600 per class for tuning, taken by hash order.
- **drone, training, tuning and test:** all VisDrone2019-DET photos and every third UAVid frame, grouped by video
  sequence (the part of the file name before the first underscore for VisDrone, `seqN` for UAVid). A hash of the group
  puts 10 per cent of groups in tuning, 20 per cent in the test and 70 per cent in training. Up to 5,400 photos for
  training, 600 for tuning and 1,000 for the test, taken by hash order. The photos of one sequence are never on two
  sides.
- **same-source test:** 1,000 photos per class: Places365 validation photos (official list, taken by hash of the
  file name, not looking at them) for inside and outside, and the drone test groups. Places365 validation photos
  are not among the training photos by construction of Places365. I did not check for near duplicates.

Different-source side (never used for training or tuning, not even to look at):

- `sun_inside`, `sun_outside`: SUN397 test photos. A SUN397 category is kept when its name equals the name of a
  Places365 category (then the Places365 label decides) or ends in indoor or interior (inside) or outdoor or exterior
  (outside). Up to 8 photos per inside category and 6 per outside category, at most 1,000 per class, taken by hash
  order. Places365 and SUN397 share their category names and part of their origin, so these are different
  photographers and sets but not an unrelated world. The photos of the two sets may overlap, which I did not check.
- `mit_inside`: 400 MIT Indoor 67 test photos taken by hash order of the file name. Inside only.
- `scan_drone`: 100 frames of the drone building scans (every 16th of the first building, every 10th of the second).
  Drone only. **Two buildings, one site, one camera**, so the 100 frames are not 100 independent samples. For each
  frame I read the camera pitch and the height above the take-off point from the file's metadata, and report the
  results by pitch.

Photos of one dataset are never used for the other side.

## Models

- **Baselines.** (B0) always the most common class. (B1) CLIP ViT-B/32 zero-shot with fixed prompts written here:
  inside "a photo taken inside a building or a room", outside "a photo taken outside at ground level, of a street,
  a building or a landscape", drone "an aerial photo taken from a drone, looking down from above". (B2) a logistic
  regression on four plain picture statistics (size in bytes of the prepared photo as JPEG at quality 75, mean absolute
  Laplacian, mean saturation, mean brightness), trained on the training photos. B2 is a check on the data more than a
  rival.
- **Teacher.** DINOv2 ViT-L/14, frozen, input 224 px, a linear head on the class token joined with the mean patch
  token. The head is trained for 300 epochs on features of the training photos and their mirror images, Adam, with the weight decay chosen on
  the tuning photos from 0, 1e-4 and 1e-2.
- **Student without the teacher (S0).** EfficientNet-B0, ImageNet weights, trained on the hard labels.
- **Student from the teacher (S1).** The same network, same data, steps and seed. The loss is half cross-entropy on the
  hard label and half KL divergence to the teacher's softmax at temperature 2 (times 4), the teacher seeing the same
  augmented crop. Fixed in advance. No tuning of these numbers.
- Augmentation: random resized crop (scale 0.5 to 1, 224 px output), mirror, mild brightness and contrast change.
  Test: the whole 256 px photo scaled to 224 px.

## Budget

- Teacher features and head: about 10 minutes of GPU. Each student: 4,000 steps of 128 photos, AdamW, learning rate 1e-3
  with 200 steps of warm-up and cosine decay, weight decay 0.01, bf16. One seed (0) each. About 15 to 25 minutes each
  with the teacher running next to S1.
- Ceiling for the repo: 3 GPU hours including tuning. One seed per model is a limit I accept and report.

## Tuning (tuning photos only), then freeze

- Teacher head weight decay (above).
- The "not sure" threshold: a photo is declined when the largest class probability of S1 is below `t`. `t` is the
  lowest value in steps of 0.01 for which S1's accuracy on the kept tuning photos is at least 98 per cent. If none
  qualifies, `t` is 0.99 and I say so.
- Nothing else is tuned. Then the settings, the networks and the exported files are frozen and committed. After that
  one held-out run is made by `tools/evaluate.py`, which refuses to run twice.

## What is measured

Accuracy over photos, per set, with the denominator. Per-class recall. A 3 by 3 confusion matrix on the same-source test and on the pooled
different-source sets. The 95 per cent interval of the accuracy from 1,000 resamples of the photos (this counts the
photos only, not the seed or the many near-identical frames of the scan set). The paired difference S1 minus S0 with
the same resampling. Size of each ONNX file, median time for one photo on the processor (30 runs, one thread
count of the machine, other jobs running), and the largest difference between ONNX Runtime and PyTorch outputs. For
`scan_drone`, accuracy by camera pitch (steeper than -60 degrees, -60 to -20, shallower than -20) and by height above
take-off (up to 4 m, 4 to 10 m, above 10 m). For the decline rule: the share declined and the accuracy on the rest, per set.

## Pass marks

1. **Same source.** Teacher and S1 both reach at least 95 per cent accuracy on the 3,000 same-source test photos.
2. **Different source.** S1 reaches at least 90 per cent on the mean of the recall of `sun_inside`, `sun_outside` and
   `scan_drone` (each class from its own source), and at least 85 per cent on each of these three alone. `mit_inside`
   is reported only.
3. **Student against teacher.** S1 is within 2 points of the teacher on the same-source test and within 2 points on the
   different-source mean of mark 2.
4. **Distillation helps.** S1 beats S0 by at least 1 point on the different-source mean of mark 2, and is not worse on
   the same-source test. I call it a help only if the 95 per cent interval of the paired difference on the pooled
   different-source photos is above zero. With one seed, a gap inside that interval is not shown.
5. **Size and speed.** The S1 file is at most 25 MB and one photo takes at most 50 ms on the processor, and both
   are at least 10 times smaller and faster than the teacher's. ONNX Runtime agrees with PyTorch to 1e-3 on the
   outputs (softmax).
6. **Baselines.** S1 beats B0, B1 (CLIP zero-shot) and B2 on the same-source test and on the different-source mean of mark 2.
7. **Not sure.** With the threshold from the tuning photos, S1 keeps at least 95 per cent accuracy on the kept
   photos of each different-source set while declining at most 25 per cent of them (checked on `sun_inside`, `sun_outside`,
   `scan_drone`; `mit_inside` reported).
8. **The data does not give the answer away.** Baseline B2 reaches at most 70 per cent on drone against outside on the
   same-source test (if it does more, the sources can be told apart by the statistics, and the same-source figures
   mean less).
9. **Low drone against high ground level.** On the scan frames with camera pitch shallower than -20 degrees, S1 keeps at
   least 70 per cent recall (reported with its denominator; this is the hard case, and the mark is a low bar on purpose).

## Reporting

Everything the run shows goes in the README, missed marks included, with the denominator of every figure. If a bug
is found after the run, the first result is reported beside the corrected one. Changes made after the run are listed in
the README and nothing is retuned.

## Amendments made before the held-out run

None of these used a test-side photo.

- **Which drone photos are fetched.** The rule that puts VisDrone and UAVid groups on a side and takes the first photos
  in hash order (5,400 training, 600 tuning, 1,000 test) moved from `build_cache.py` into `list_sources.py`, so that only
  the chosen photos are downloaded (6,895 VisDrone and 105 UAVid). The rule is the same. UAVid contributes 82 training, 10 tuning and 13 test frames, which is
  too few to matter.
- **Teacher run.** The first run of `train_teacher.py` stopped with a device error after extracting features (head on the
  CPU, features on the GPU). I fixed the line and ran it again from the start. Nothing else changed.
- **The not-sure rule had a bug.** `scene_router/threshold.py` let 1.00 be a candidate threshold. The rule above says
  steps of 0.01 up to 0.99, with 0.99 when none qualifies. With 1.00 allowed, S1's tuning result was a threshold of 1.00 that
  declined 99.5 per cent of photos. I fixed the candidates to 0.00 to 0.99 as written and added a test and a mutant.
  Result on the tuning photos: no value reaches 98 per cent for S1, so `t` is 0.99, which declines 28.4 per cent of
  the tuning photos and leaves 97.7 per cent right on the rest.
- **SUN397 reading.** To keep the memory small, the reader keeps for each category and each block of 100 photos only the
  first photos in hash order (8 inside, 6 outside), which is the same photos the rule would take from the whole.
- **Weights and sizes.** Measured on the tuning photos, before the run: the teacher head has a tuning accuracy of 93.3
  per cent (weight decay 0.01 chosen from 0, 1e-4 and 1e-2), S0 94.2 and S1 93.7 per cent. Mark 1 asks for 95 per
  cent on the same-source test and the tuning figures are below that, so I expect mark 1 to be missed. I did not change
  the mark. S1 is not better than S0 on the tuning photos, so I expect mark 4 to be missed too.
- **Training time.** Teacher features and head 128 s, S0 413 s, S1 1,596 s (the teacher runs alongside), in all about 0.6
  GPU hours with tuning and the rehearsal, under the 3 hour ceiling.
- **Rehearsal.** The whole evaluation was run on the 1,800 tuning photos (`results/rehearsal.json`) to check that the code
  works. It does not count as a result.

## Note at publication, 17 December 2026

After the held-out run, only the demonstration script and its output (`results/demo.json`), the pictures, the README and
the wording of one table heading in `tools/tables.py` (the time is for the network, not for reading a photo) changed, and
then, before the repo
was published, the download addresses: every copy the tools read is now read at a fixed revision
(`tools/_revisions.py`, with a test). At those revisions `tools/list_sources.py` writes the same `tools/sources.json`, byte
for byte, and the 9,500 downloaded photos match its SHA-256 values. The DINOv2 and CLIP revisions are the ones that were
used for the run. No result changed.
