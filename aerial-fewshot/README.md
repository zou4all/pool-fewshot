# aerial-fewshot

### Finding pools, solar panels, tennis courts and golf bunkers on aerial photos, from five examples or from one sentence

My last version, [pool-fewshot v2](https://github.com/zou4all/pool-fewshot), found swimming pools from
five examples, with no training. It only knew pools, and it ended on a question: if I swap the five
examples, does it find something else?

This repository is the answer, on three new objects and with two kinds of AI models.

- **Swapping the examples was not enough.** The recipe that scored 0.89 on pools scored 0.21 to 0.31 on
  the other objects.
- **A small generative model, told in one sentence what to look for, did much better on the three new objects,
  and as well on pools.** It runs on a laptop, with no example and no training. In the final exam, it scored
  between 0.72 and 0.86, where 1 is perfect.

<img src="docs/img/one-of-each.jpg" width="600" alt="One photo of the final exam for each object, with the boxes of the model">

*One photo per object, taken in the order of the final exam, not chosen by hand. Yellow: found. Pink:
false alarm. White dashes: missed.*

1. [From pools to four objects](#1-from-pools-to-four-objects)
2. [How I used the AI models, and the results](#2-how-i-used-the-ai-models-and-the-results)
3. [Run it](#3-run-it)

---

## 1. From pools to four objects

| | photos | objects | where | labels |
| --- | ---: | ---: | --- | --- |
| Pools | 204 | 289 | Cannes, plus photos without pool near Aix-en-Provence | [EcoAI](https://github.com/zou4all/EcoAI-Intelligent-Innovations-for-a-Greener-Future), as in v2 |
| Solar panels | 600 | 535 | all over France | drawn by volunteers, [BDAPPV](https://doi.org/10.1038/s41597-023-01951-4) |
| Tennis courts | 303 | 192 | Montpellier | OpenStreetMap |
| Golf bunkers | 724 | 352 | golf courses in the south of France | OpenStreetMap |

All the photos show France from above, at about 20 cm per pixel. Photos and labels are in [`data/`](data).

I started with everything as it was in v2, and changed only the examples. Then I tried two changes. The
score is AP@0.3, the one of v2, on photos that played no part in the choices. 1 is perfect.

<!-- recipes -->
|  | Pools | Solar panels | Tennis courts | Golf bunkers |
| --- | ---: | ---: | ---: | ---: |
| recipe of v2: likeness to five examples | 0.89 | 0.21 | 0.31 | 0.27 |
| linear classifier, five examples | 0.67 | 0.67 | 0.25 | 0.17 |
| linear classifier, 5 to 20 examples drawn at random | not tried | 0.47–0.55 | not tried | 0.54–0.56 |
<!-- end -->

- **The recipe of v2 does not transfer.** It scores each part of a photo by how much it looks like the
  examples. That works for a pool, which is bright blue and looks like little else. It is not enough for a
  grey panel on a grey roof.
- **A linear classifier on the same features rescued the solar panels**, and made the pools worse.
- **Which five examples you show matters a lot.** I had picked my five bunkers with the script of v2: 0.17.
  Bunkers drawn at random gave 0.54. My five were all large ones, and later tests suggest that this is
  why. For solar panels it is the other way round: the picked ones beat the random ones.
- **Nothing helped the tennis courts**, and no single setting was good for all four objects.

That is why I tried another kind of model.

## 2. How I used the AI models, and the results

### DINOv3, with five examples

[DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) is a vision model trained by
Meta on satellite images. It does not answer questions: it turns a photo into a grid of vectors, one for
each square of 16 pixels. I keep it frozen. The detector compares the squares with the five examples, and
draws a box where the score peaks.

### Qwen3-VL, with one sentence

[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) is a generative model: a photo and a question
go in, text comes out. I use the 4B version with [Ollama](https://ollama.com). It takes 1.2 seconds per photo
on my laptop (RTX 5070, 8 GB), and the photos never leave the machine. The whole method is this question:

> This is an aerial photo taken from directly above. Find every **tennis court**. **Draw one box per court,
> even when courts are side by side. Include courts partly hidden by trees or cut by the edge of the
> photo.** Answer with a JSON list only, one entry per tennis court, like
> `[{"bbox_2d": [x1, y1, x2, y2], "label": "tennis court"}]`. Coordinates are integers from 0 to 1000,
> relative to the width and height of the photo. If there is no tennis court, answer [].

Only the words in bold change from one object to the next. They are in [`classes.json`](classes.json). For the
tennis photo above, bottom left, the model wrote:

<!-- answer -->
```json
[{"bbox_2d": [32, 357, 220, 580], "label": "tennis court"},
 {"bbox_2d": [178, 285, 363, 523], "label": "tennis court"},
 {"bbox_2d": [325, 213, 508, 450], "label": "tennis court"},
 {"bbox_2d": [567, 0, 732, 198], "label": "tennis court"},
 {"bbox_2d": [677, 0, 830, 148], "label": "tennis court"},
 {"bbox_2d": [722, 235, 918, 398], "label": "tennis court"},
 {"bbox_2d": [618, 330, 783, 538], "label": "tennis court"},
 {"bbox_2d": [822, 388, 950, 492], "label": "tennis court"},
 {"bbox_2d": [857, 465, 983, 565], "label": "tennis court"},
 {"bbox_2d": [894, 540, 1000, 638], "label": "tennis court"},
 {"bbox_2d": [932, 625, 1000, 720], "label": "tennis court"},
 {"bbox_2d": [908, 888, 1000, 998], "label": "tennis court"},
 {"bbox_2d": [732, 970, 818, 1000], "label": "tennis court"}]
```
<!-- end -->

### The rules of the test

Every set of photos is cut in two halves, place by place, so that the same object is never on both sides.

- **Half a** is for choosing: the model, the question, the examples, the thresholds.
- **Half b** is the exam. It is read once per setting, when everything is decided. For Qwen3-VL that was one
  single run of 920 photos, with a forecast written down before it.

A box counts as found when it overlaps a label by at least 0.3 (IoU). Qwen3-VL gives no score with its
boxes, so AP cannot be computed for it. Both models are compared with F1, which goes down with every missed
object and every false alarm. 1 is perfect. DINOv3 uses a threshold chosen on half a.

### Final exam

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
  <img src="docs/img/results-light.svg" width="600" alt="F1 of Qwen3-VL and DINOv3 on the four objects. The numbers are in the table below.">
</picture>

<!-- final -->
|  | photos | objects | Qwen3-VL found | false alarms | F1 (95 % interval) | DINOv3 found | false alarms | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pools | 102 | 146 | 129 | 25 | **0.86** (0.82–0.90) | 120 | 22 | 0.83 |
| Solar panels | 300 | 258 | 202 | 46 | **0.80** (0.75–0.84) | 181 | 117 | 0.65 |
| Tennis courts | 159 | 102 | 79 | 38 | **0.72** (0.64–0.79) | 40 | 42 | 0.43 |
| Golf bunkers | 359 | 205 | 192 | 106 | **0.76** (0.70–0.82) | 54 | 114 | 0.29 |
<!-- end -->

- **Qwen3-VL is well ahead on the three new objects**: the gap is far larger than the interval. On pools the
  two are too close to call.
- **The four results fell inside the forecast**, so half a was a fair guide.
- **Bunkers and tennis courts have many false alarms, and some may not be false.** 81 of the 106 on bunkers,
  and 27 of the 38 on tennis courts, are on photos where OpenStreetMap shows no object at all, and the map
  is not complete. I have not checked them one by one.
- **DINOv3 can do better on bunkers than this table says.** The row uses the five bunkers that I had picked.
  The better version, with random examples, never got a threshold, so it has no F1.

### Every model I tested

This is a research project, so the models that did badly are here too. They all saw the same 96 photos of half a:
54 with pools, and 42 empty ones. The generative models got no example here: the next part is about that. F1 comes
with its 95 % interval.

<!-- tested -->
|  | F1 | pools found,<br>of 136 | false<br>alarms | empty photos<br>with a box,<br>of 42 | time per<br>photo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B | 0.91 (0.86–0.94) | 120 | 9 | 5 | 1.2 s |
| Qwen3-VL 2B | 0.87 (0.82–0.92) | 111 | 7 | 5 | 0.7 s |
| Qwen3.5 4B | 0.81 (0.74–0.86) | 121 | 42 | 39 | 1.4 s |
| Gemma 4 E2B | 0.31 (0.22–0.40) | 38 | 74 | 18 | 0.4 s |
| DINOv3, five examples | 0.89 (0.83–0.94) | 124 | 19 | 0 | – |
| Blue filter (no AI) | 0.54 (0.46–0.62) | 55 | 13 | 0 | – |
<!-- end -->

<img src="docs/img/every-model.jpg" width="800" alt="The same photo with the boxes of every model">

*The photo of this test with the most pools, seen by every model. Yellow: found. Pink: false alarm. White dashes:
missed.*

- **Of the generative models, Qwen3-VL did best**, so I tested its two sizes further. Qwen3.5 4B and Gemma 4 E2B
  only saw pools: I cannot say how they do on the other objects.
- **Without examples, Qwen3.5 4B cannot say "nothing here".** It finds pools as well as Qwen3-VL 4B, 121 out of 136,
  with a single false alarm on the photos that have some. But it also drew a box on 39 of the 42 empty photos.
- **Gemma 4 E2B did worse than a blue filter**, a few lines of code without any AI: 0.31 against 0.54.
- **The best finder is not the best judge.** With a yes or no question about one framed object, Qwen3.5 4B came first:
  [the table](docs/RESULTS.md#the-generative-models-as-judges).
- **Before that, v1 and v2 compared ten DINO models on pools.** The one I use, DINOv3 trained on satellite images,
  came first, just ahead of a DINOv2: [the table](docs/RESULTS.md#the-dino-models-of-v1-and-v2).

You can see them all at work, side by side: [Watch the models, live](#watch-the-models-live).

### Do examples help the generative model?

I expected them to. First I sent five examples in a picture of their own, before the photo, and
[every generative model got worse](docs/RESULTS.md#five-examples-in-a-picture-of-their-own). So I tried two other ways
of showing them. This is F1 on the 96 photos of pools, with the best way for each model in bold:

<!-- ways -->
|  | no example | four solved photos first | five examples glued on the photo |
| --- | ---: | ---: | ---: |
| Qwen3-VL 4B | **0.91** | 0.88 | 0.89 |
| Qwen3-VL 2B | **0.87** | 0.75 | 0.44 |
| Qwen3.5 4B | 0.81 | **0.90** | 0.71 |
| Gemma 4 E2B | **0.31** | 0.23 | 0.10 |
<!-- end -->

**They helped one model out of four.** With four solved photos, Qwen3.5 4B went from 0.81 to 0.90. One of these photos
is empty, and its answer is `[]`. That is probably what helped: the model drew a box on 10 of the 42 empty photos
instead of 39, and found only one pool fewer.

**Solved photos make a model more careful, for better or worse.** All four models drew fewer boxes on the empty
photos. Qwen3.5 4B drew far too many, so it gained. The other three missed more pools, and their score went down. Five
examples glued on the photo helped no one: [the numbers in detail](docs/RESULTS.md#with-and-without-examples-on-half-a).

Qwen3-VL also took this test on the three other objects, with up to 96 photos of half a each. The last line is DINOv3
on the same photos.

<!-- examples -->
|  |  | Pools | Solar panels | Tennis courts | Golf bunkers |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B | no example | **0.91** | 0.84 | **0.82** | 0.80 |
| Qwen3-VL 4B | four solved photos first | 0.88 | **0.85** | 0.77 | **0.83** |
| Qwen3-VL 4B | five examples glued on the photo | 0.89 | 0.71 | 0.69 | 0.73 |
| Qwen3-VL 2B | no example | 0.87 | 0.75 | 0.69 | 0.50 |
| Qwen3-VL 2B | four solved photos first | 0.75 | 0.70 | 0.62 | 0.52 |
| Qwen3-VL 2B | five examples glued on the photo | 0.44 | 0.20 | 0.25 | 0.38 |
| DINOv3 | five examples | 0.89 | 0.74 | 0.68 | 0.55 |
<!-- end -->

With the 4B model, four solved photos change little, up or down. Five examples glued on top of the photo make it
clearly worse on three objects out of four. The 2B model gets worse with almost any example. So the final exam was
taken without any example. Qwen3.5 4B got its examples after the exam, and they would not have changed the choice: it
only catches up with Qwen3-VL 4B, and takes three times as long per photo.

You can watch them work with and without examples: `python live.py pool --examples --group 10`.

**What I keep from this.** When the object has a common name, I would start with the generative model: one
sentence to write, nothing to label. If it sees the object everywhere, I would show it a few solved photos, one of
them empty. I would keep DINOv3 and its five examples for an object that has no name, or when a score on each box is
needed.

More tables, the photos with the most mistakes, and what else I tried: [docs/RESULTS.md](docs/RESULTS.md).
How each part works: [docs/METHOD.md](docs/METHOD.md).

## 3. Run it

### Install

You need Python 3.10 or later, and [Ollama](https://ollama.com) 0.12.7 or later with the model (3.3 GB). I used a
graphics card with 8 GB. Without a graphics card it works too, but slowly.

```bash
git clone https://github.com/zou4all/aerial-fewshot.git
cd aerial-fewshot
pip install -r requirements.txt
ollama pull qwen3-vl:4b-instruct
```

### Find objects on your own photos

```bash
# a photo, several photos, or a folder
python find.py pool garden.jpg

# no photo? give a place in France: here, 300 m around Roland-Garros
python find.py tennis --at 48.8472,2.2492 --size 300
```

The photos with their boxes, and `boxes.csv`, go to `outputs/found/`. The objects are `pool`, `solar`,
`tennis` and `bunker`. The model was tested on photos at 20 cm per pixel. Larger photos are cut in pieces of
the size used in the tests.

### Watch the models, live

```bash
# every model on every photo of half a
python live.py pool

# without any example, then with examples, two ways
python live.py pool --examples --group 10

# on your own photos
python live.py pool garden.jpg

# no model installed? watch the answers saved in this repository
python live.py pool --replay
```

It prints a link, `http://127.0.0.1:8765`, and opens it in your browser. Each photo is there once per model, side
by side: the four generative models and DINOv3. You see each answer while the model writes it, each box as soon as
it is known, and the score so far. You can pause, and go back to any photo.

A model that is not installed is skipped. This installs the others, and [DINOv3](#run-the-dinov3-detector) is below:

```bash
ollama pull qwen3-vl:2b-instruct     # 1.9 GB
ollama pull qwen3.5:4b-q4_K_M        # 3.3 GB
ollama pull gemma4:e2b-it-qat        # 4.3 GB
```

- `--limit 10` stops after ten photos.
- `--models qwen3-vl:4b-instruct dinov3` runs only these two.
- `--examples` gives one row of models for each way of asking: no example, four solved photos first, five examples
  glued on the photo. The examples are shown at the start of the row. `--examples dialogue` keeps a single way.
- `--group 10` lets each model do ten photos in a row. It is much faster: a model has the graphics card to itself, and
  changing takes a few seconds.
- `--wifi` prints a second link, for a phone on the same network.

### Take the exam again

```bash
# the final exam: half b, no example
python exam.py pool

# half a, with four solved photos as examples
python exam.py solar --half a --examples dialogue

# another model, on the first 30 photos
python exam.py pool --half a --limit 30 --model gemma4:e2b-it-qat
```

You can stop it and run the same command again: it goes on where it was. At the end it compares your answers with
the published ones on the same photos, because the score of a few photos says little on its own. A small gap is
normal: three runs of the pool test of half a gave 0.91, 0.90 and 0.91.

### Check my numbers, without any model

Every answer of the generative models is in [`results/`](results), one line per photo. For DINOv3 on half b, only
the scores were kept: [`results/dinov3.csv`](results/dinov3.csv). This recomputes the tables of this page:

```bash
python results.py
```

### Run the DINOv3 detector

The weights are free, but you have to accept their
[licence](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) on Hugging Face first.

```bash
pip install -r requirements-dinov3.txt

# pools: the recipe of v2
python dino.py pool

# the other objects: the linear classifier, with five examples, then with ten drawn at random
python dino.py bunker
python dino.py bunker --random 10
```

### Add your own object

Basketball courts, for example:

1. Put photos in `data/basketball/tiles/`, and YOLO labels in `data/basketball/labels/`. If the object is on
   OpenStreetMap, this makes both:

   ```bash
   python tools/osm_labels.py basketball --area Montpellier \
     --tag leisure=pitch --tag sport=basketball
   ```

2. Describe it in [`classes.json`](classes.json), with one sentence that says what one box is:

   ```json
   "basketball": {
     "title": "Basketball courts",
     "one": "basketball court",
     "many": "basketball courts",
     "hint": "Draw one box per court, even when courts are side by side.",
     "words": ["basketball", "court"]
   }
   ```

3. Run `python exam.py basketball --half a`, look at the mistakes, improve the sentence. When you are done, run
   `python exam.py basketball` once.

---

## What is in here

```
find.py          find objects on your own photos
live.py          watch every model at work, in your browser
exam.py          ask the model about every photo of a half, and score it
dino.py          the same exam for the DINOv3 detector
results.py       recompute every table from the saved answers
classes.json     the four objects: name, sentence, size
models.json      the four generative models, and how each one writes a box
aerial/          the code behind these five commands
data/            photos and labels, with their sources
results/         every answer of the generative models, and the scores of DINOv3
docs/            detailed results and method
tools/           how the data and the pictures were made
tests/           python tests/test_offline.py, no model needed
```

## Limits

- One country, and one kind of photo, at 20 cm per pixel. I do not know what happens elsewhere.
- The labels have holes, mostly the ones from OpenStreetMap, so the false alarms are an upper bound.
- The boxes are good enough to find and count, not to measure an area.
- The model gives no score with a box, so it cannot be made more or less careful.

## Next

The target has not changed since the first version: **illegal waste dumps**, for which labelled photos are
rare. They are harder: a dump has no fixed shape, size or colour. That is the next object.

## Data and licences

Photos: IGN, BD ORTHO, Licence Ouverte 2.0, except the 120 photos of Cannes, which come with EcoAI. Solar
labels: Kasmi et al., BDAPPV, CC BY 4.0. Tennis and bunker labels: © OpenStreetMap contributors,
[ODbL](https://www.openstreetmap.org/copyright). Details in [data/README.md](data/README.md).

I am learning this in the open: if something looks wrong, please open an issue.
