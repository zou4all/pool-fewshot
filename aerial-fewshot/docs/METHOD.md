# How it works

Back to the [README](../README.md).

## The two halves

Photos are grouped by place, places are sorted by name, then dealt out in turn: first to half a, second to
half b, and so on. All the photos of one place go to the same half. This matters because neighbouring photos
overlap: the same tennis court could otherwise help to choose a setting, then to grade it.

Half a is used as often as needed. Half b is read once per setting, when everything is decided.

The first 30 photos of half a make the short test, where every model started: 18 photos with an object, 12 without.

## Scoring

Each box takes the label that it overlaps most, if that label is still free and the overlap (IoU) is at least
0.3. That is loose on purpose: the question is whether the object was found, not how well it was measured. A
box that takes no label is a false alarm, a label that nobody takes is a missed object.

- **F1** = 2 × found / (2 × found + false alarms + missed).
- **The 95 % interval** comes from drawing the photos again at random 4000 times, with repeats.
- **AP@0.3** ranks all the boxes of all the photos by score. It needs a score on each box, so it exists for
  DINOv3 only.

On half a, the labels were checked by eye, and [`exam_a.json`](../data/tennis/exam_a.json) lists the
corrections: labels with nothing under them, and spots where a box counts neither for nor against. Small false
alarms stuck to the edge of a photo do not count there either, because labels are not reliable at the edge. On
half b, nothing is corrected.

## The generative models

`qwen3-vl:4b-instruct` in Ollama: 4 billion parameters, compressed to 3.3 GB. The others are used in the same way.
Code: [`aerial/vlm.py`](../aerial/vlm.py).

1. The photo is enlarged to 1024 pixels. A pool is only about 40 pixels wide on the original photo, barely
   more than one of the 32-pixel squares that the model sees.
2. The photo and the question are sent to the model. The temperature is 0: it gives its most likely answer,
   almost always the same one.
3. Every group of four numbers in the answer is a box, from 0 to 1000. Boxes with another label are dropped,
   and so are boxes said twice.

There is nothing else: no training, no threshold, no filter after the model.

The sentence that describes an object says what one box is, the way the labels were drawn. It matters: one box
per court, or one box per group of panels, is a convention that the model cannot guess.

Every family writes a box its own way: x before y or y before x, out of 1000 or in pixels. Read in the wrong order,
the answers of a good model look like nonsense. So before any test, each model had to point at a red rectangle on
three drawings, and [`models.json`](../models.json) keeps what came out. A model that is not in this file is asked
and read like Qwen3-VL.

To show examples, there are three ways. All the examples come from photos of half a that are not in the test.

- `dialogue`: four solved photos, one of them empty, each followed by its right answer. The model sees them as
  earlier turns of the same conversation.
- `glued`: five objects framed in red, in a band on top of the photo. The answer uses the coordinates of the
  whole picture, and boxes drawn on the band are dropped.
- `separate`: the same five objects, in a picture of their own that comes before the photo. This one failed.

Your own photos are cut in pieces of 512 pixels when they are larger than 640, because that is the size of the
photos used in the tests. An object seen on two pieces counts once. Code: [`aerial/pieces.py`](../aerial/pieces.py).

## DINOv3

`dinov3-vitl16-pretrain-sat493m`, frozen, 300 million parameters. Code: [`aerial/dinov3.py`](../aerial/dinov3.py)
and [`aerial/head.py`](../aerial/head.py).

1. The photo is resized so that an object covers 4 squares of 16 pixels (8 for a tennis court), up to 1040
   pixels. This is why `classes.json` gives the size of each object in metres.
2. The network turns every square into a vector.
3. Every square gets a score, in one of two ways:
   - **prototype**, the recipe of v2: the average likeness to the five examples, turned and mirrored, minus
     0.35 times the likeness to the closest known false alarm. The false alarms are 40 crops that fooled the
     detector on photos without any object.
   - **linear classifier**: a ridge regression that separates the squares of the examples from squares of
     photos without object, all from half a. It takes a few seconds.
4. Every peak of the scores becomes a box, which grows around the peak over the squares that keep 40 % of its
   height.

The threshold on the score is chosen on photos of half a that the classifier has not learnt from:
`python dino.py solar --half a` prints it. [`aerial/fewshot.py`](../aerial/fewshot.py) puts these parts together,
with the setting of the final table: the prototype for pools, the linear classifier for the other objects.

## The live page

`live.py` starts a small web server on your machine, and sends what happens to the browser as it happens. Code:
[`aerial/page.py`](../aerial/page.py) and [`aerial/page.html`](../aerial/page.html), without any library.

- A generative model writes a few letters at a time. The answer is read again after each of them, so a box appears
  as soon as its four numbers are complete.
- DINOv3 writes nothing. The page shows the score of each square of the photo instead. It goes first, on all the
  photos, in a program of its own: when it ends, the graphics card is free for the other models.
- The models that write take turns, photo by photo. The one that is already in memory goes first on the next photo.
  A photo that fails gets a second try. If it fails again, this model stops, and the others go on.
  Each one has the graphics card to itself: next to another model, a part of it can be left on the processor, which is
  much slower.
- No model is ever run on half b there, because it is the exam. `--replay --half b` shows the answers of the exam.
- The answers go to a new folder of `outputs/live/` each time. `python results.py` followed by this folder scores the
  ones that are complete.

## The answers in `results/`

`half-b_qwen3-vl-4b-instruct_none.jsonl` holds the answers on half b, without example. The first line says what
was asked, to which model. Then there is one line per photo: the boxes in pixels, the time, and the exact text
that the model wrote. A test that I dropped early has 30 lines.

The three CSV files hold scores measured before this repository, with a longer version of the same code: DINOv3 on
half b, the DINO models of v1 and v2, and the generative models as judges.
