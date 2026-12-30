# Results in detail

Back to the [README](../README.md). Every table here is written by `python results.py --write` from the
answers in [`results/`](../results), and every picture by `python tools/figures.py`.

- [The data](#the-data)
- [DINOv3, from pools to four objects](#dinov3-from-pools-to-four-objects)
- [The DINO models of v1 and v2](#the-dino-models-of-v1-and-v2)
- [Five examples in a picture of their own](#five-examples-in-a-picture-of-their-own)
- [The generative models as judges](#the-generative-models-as-judges)
- [With and without examples, on half a](#with-and-without-examples-on-half-a)
- [The final exam, half b](#the-final-exam-half-b)
- [What the mistakes look like](#what-the-mistakes-look-like)

## The data

A place is what the two halves are cut by: a site for tennis courts and bunkers, a photo for the others.

<!-- halves -->
|  | half a: places | photos | of which empty | objects | half b: places | photos | of which empty | objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pools | 102 | 102 | 42 | 143 | 102 | 102 | 42 | 146 |
| Solar panels | 300 | 300 | 94 | 277 | 300 | 300 | 105 | 258 |
| Tennis courts | 15 | 144 | 92 | 90 | 15 | 159 | 108 | 102 |
| Golf bunkers | 4 | 365 | 277 | 147 | 3 | 359 | 263 | 205 |
<!-- end -->

The bunker places of half a are few, and three of them are parts of the same golf course. So half a says
less about bunkers than it does about the other objects.

## DINOv3, from pools to four objects

The scores of the three recipes are in the [README](../README.md#1-from-pools-to-four-objects). The model is
`dinov3-vitl16-pretrain-sat493m`, frozen. Differences under 0.07 are noise: that is how much the score of v2 moved
under changes that should do nothing.

Few-shot results depend a lot on the luck of the draw. This is the linear classifier on half b, AP@0.3, with
examples drawn at random three times:

<!-- draws -->
|  | examples | draw 0 | draw 1 | draw 2 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solar panels | 5 | 0.24 | 0.59 | 0.58 | **0.47** |
| Solar panels | 10 | 0.53 | 0.54 | 0.59 | **0.55** |
| Solar panels | 20 | 0.56 | 0.52 | 0.36 | **0.48** |
| Golf bunkers | 5 | 0.68 | 0.41 | 0.51 | **0.54** |
| Golf bunkers | 10 | 0.53 | 0.57 | 0.58 | **0.56** |
| Golf bunkers | 20 | 0.59 | 0.54 | 0.55 | **0.56** |
<!-- end -->

More examples do not help much on their own. Which ones they are matters more. The five bunkers that I had
picked with the ranking script of v2 gave 0.17, and random ones 0.54. I first thought that this was because
my five came from a single golf course. Tests made later on half a point to another reason: they were large.
Learning from large bunkers only gave 0.31, from small ones 0.60, from any of them 0.52, all from that same
golf course. That test has only 34 bunkers to find, so it is a clue, not a proof.

All the numbers of DINOv3 are in [`results/dinov3.csv`](../results/dinov3.csv). They were measured before this
repository, with a longer version of the same code. The exact command of the tennis run with the recipe of v2
(0.31) was not kept, so `dino.py` may give a slightly different number for it.

## The DINO models of v1 and v2

Which DINO to use was decided on pools, before this repository. These are the scores of v2, all measured with the
simple settings of v1, so they can be compared with each other but not with the 0.89 of the README:

<!-- dino-models -->
|  | trained on | parameters | AP@0.3 | AP@0.5 | seconds per photo |
| --- | --- | ---: | ---: | ---: | ---: |
| `dinov3-vitl16-pretrain-sat493m`, the one used here | satellite | 300M | 0.783 | 0.659 | 0.24 |
| `dinov2-with-registers-base` | web | 86M | 0.766 | 0.556 | 0.13 |
| `dinov3-vit7b16-pretrain-sat493m`, 4-bit weights | satellite | 7B | 0.637 | – | 2.4 |
| `dinov2-base` | web | 86M | 0.621 | 0.392 | 0.13 |
| `dinov3-vit7b16-pretrain-sat493m`, 8-bit weights | satellite | 7B | 0.618 | – | 3.1 |
| `dinov3-vitl16-pretrain-lvd1689m` | web | 300M | 0.615 | 0.286 | 0.86 |
| `dinov3-vitb16-pretrain-lvd1689m` | web | 86M | 0.586 | 0.325 | 0.09 |
| `dinov2-with-registers-large` | web | 300M | 0.545 | – | 0.29 |
| `dinov3-vit7b16-pretrain-lvd1689m`, 4-bit weights | web | 7B | 0.511 | – | 2.4 |
| `dinov3-vits16-pretrain-lvd1689m` | web | 22M | 0.181 | – | 0.05 |
| `dinov2-large`, not a measurement but a bug, never found | web | 300M | 0.000 | – | 0.29 |
<!-- end -->

- **Satellite images are a better school than the web** for photos taken from above: 0.783 against 0.615 for the
  same network, 0.637 against 0.511 for the largest one.
- **Bigger is not better.** The networks with 7 billion parameters are behind one with 86 million.
- The first two are too close to call.

More on this in [the results of v2](https://github.com/zou4all/pool-fewshot/blob/main/pool-fewshot-v2/pool-fewshot/docs/RESULTS.md).
Another DINO still runs here, with the recipe of today: `python dino.py pool --model facebook/dinov2-with-registers-base`.

## Five examples in a picture of their own

This was the first way of showing examples to the generative models: one picture with five pools, then the photo. The
test was short, the first 30 photos of half a, with 41 pools:

<!-- short -->
|  | no example | five examples in a picture of their own |
| --- | ---: | ---: |
| Qwen3-VL 4B | 0.96 (0.91–1.00) | 0.83 (0.72–0.91) |
| Qwen3-VL 2B | 0.91 (0.83–0.96) | 0.21 (0.12–0.31) |
| Qwen3.5 4B | 0.86 (0.74–0.92) | 0.21 (0.10–0.29) |
| Gemma 4 E2B | 0.35 (0.20–0.54) | 0.01 (0.00–0.03) |
<!-- end -->

Every one of them got worse. Small models drew boxes for the examples instead of the photo. So I dropped this way.

## The generative models as judges

Finding is one use of these models. I also tried another one: a single object framed in red, and one question. Is
it a swimming pool, yes or no? A judge like this could filter the false alarms of another detector. Half of the score
is the share of real objects kept, the other half is the share of look-alikes rejected, such as blue cars and
awnings for the pools. 0.5 is chance, 1 is perfect.

<!-- judge -->
|  |  | Pools, short test | Pools | Solar panels | Tennis courts | Golf bunkers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B | no example | 0.87 | 0.88 | 0.68 | 0.95 | 0.77 |
| Qwen3-VL 4B | five examples in a picture of their own | 0.90 | 0.90 | 0.67 | 0.91 | 0.83 |
| Qwen3-VL 2B | no example | 0.95 | 0.94 | 0.65 | 0.91 | 0.55 |
| Qwen3-VL 2B | five examples in a picture of their own | 0.91 | 0.88 | 0.52 | 0.86 | 0.91 |
| Qwen3.5 4B | no example | 0.93 | – | – | – | – |
| Qwen3.5 4B | five examples in a picture of their own | 0.96 | – | – | – | – |
| Gemma 4 E2B | no example | 0.84 | – | – | – | – |
| Gemma 4 E2B | five examples in a picture of their own | 0.77 | – | – | – | – |
<!-- end -->

- **The best finder is not the best judge.** On the short test Qwen3.5 4B came first, with 0.96. Gemma 4 E2B, lost
  when it has to draw boxes, can judge: 0.84.
- **I did not go further**, because the scores change too much from one object to the next to be worth a second model.

The counts are in [`results/judge.csv`](../results/judge.csv). The code that asked these questions is not here.

## With and without examples, on half a

Two ways of showing examples were tested here. In the first one, four solved photos come before the question, as
earlier turns of the conversation. One of them is empty, and its answer is `[]`. In the second one, five examples are
glued in a band on top of the photo, in one single picture.

### The four generative models, on pools

The same 96 photos for everyone. The gain compares each way with no example, on the same photos, with its 95 %
interval:

<!-- pools -->
|  |  | F1 | gain | pools found,<br>of 136 | false<br>alarms | empty photos<br>with a box,<br>of 42 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B | no example | 0.91 | – | 120 | 9 | 5 |
| Qwen3-VL 4B | four solved photos | 0.88 | -0.03 (-0.06 to +0.01) | 107 | 0 | 0 |
| Qwen3-VL 4B | five glued examples | 0.89 | -0.02 (-0.06 to +0.03) | 114 | 6 | 2 |
| Qwen3-VL 2B | no example | 0.87 | – | 111 | 7 | 5 |
| Qwen3-VL 2B | four solved photos | 0.75 | -0.13 (-0.26 to -0.02) | 101 | 33 | 3 |
| Qwen3-VL 2B | five glued examples | 0.44 | -0.43 (-0.54 to -0.31) | 88 | 175 | 26 |
| Qwen3.5 4B | no example | 0.81 | – | 121 | 42 | 39 |
| Qwen3.5 4B | four solved photos | 0.90 | +0.09 (+0.05 to +0.14) | 120 | 12 | 10 |
| Qwen3.5 4B | five glued examples | 0.71 | -0.10 (-0.23 to +0.00) | 117 | 77 | 39 |
| Gemma 4 E2B | no example | 0.31 | – | 38 | 74 | 18 |
| Gemma 4 E2B | four solved photos | 0.23 | -0.08 (-0.17 to +0.00) | 21 | 29 | 2 |
| Gemma 4 E2B | five glued examples | 0.10 | -0.20 (-0.29 to -0.13) | 14 | 125 | 25 |
<!-- end -->

- **Only Qwen3.5 4B gained, and this is more than chance**: the whole interval is above zero. It still only catches up
  with Qwen3-VL 4B without any example, and takes 3.7 seconds per photo instead of 1.2.
- **Four solved photos make a model more careful.** All four drew boxes on fewer empty photos, and three of them missed
  more pools. It was the same for Qwen3-VL 4B on golf bunkers: 10 false alarms instead of 30, but 24 bunkers missed
  instead of 15.
- **With the glued examples, an answer can run away**: up to 26 false alarms on a single photo for Qwen3.5 4B.
- **I ran Qwen3.5 4B and Gemma 4 E2B with examples after the final exam**, on half a only. The exam was not taken again.
  Without examples I ran them twice: 0.81 both times for the first one, 0.28 then 0.31 for the second one. The table
  has the second run, the one with all three ways.

![Four empty photos, seen by Qwen3.5 4B without any example, then after four solved photos](img/nothing-here.jpg)

*Qwen3.5 4B on empty photos: without any example (top), then after four solved photos (bottom). These are the first four
photos of the test where the examples removed a box. Pink: false alarm.*

### Qwen3-VL, on the four objects

Up to 96 photos per object, most of them with at least one object. The labels of these photos were checked by
eye before counting: maps and volunteers make mistakes. DINOv3 is there to compare, with the threshold that
suits it best on half a, which flatters it a little. F1, with its 95 % interval:

<!-- intervals -->
|  |  | Pools | Solar panels | Tennis courts | Golf bunkers |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B | no example | 0.91 (0.86–0.94) | 0.84 (0.78–0.89) | 0.82 (0.74–0.89) | 0.80 (0.70–0.89) |
| Qwen3-VL 4B | four solved photos first | 0.88 (0.83–0.92) | 0.85 (0.79–0.91) | 0.77 (0.68–0.84) | 0.83 (0.75–0.89) |
| Qwen3-VL 4B | five examples glued on the photo | 0.89 (0.83–0.94) | 0.71 (0.56–0.83) | 0.69 (0.57–0.79) | 0.73 (0.63–0.82) |
| Qwen3-VL 2B | no example | 0.87 (0.82–0.92) | 0.75 (0.68–0.81) | 0.69 (0.51–0.85) | 0.50 (0.38–0.65) |
| Qwen3-VL 2B | four solved photos first | 0.75 (0.62–0.85) | 0.70 (0.62–0.77) | 0.62 (0.52–0.73) | 0.52 (0.38–0.66) |
| Qwen3-VL 2B | five examples glued on the photo | 0.44 (0.33–0.57) | 0.20 (0.14–0.27) | 0.25 (0.16–0.36) | 0.38 (0.29–0.49) |
| DINOv3 | five examples | 0.89 (0.83–0.94) | 0.74 (0.66–0.82) | 0.68 (0.54–0.83) | 0.55 (0.45–0.65) |
<!-- end -->

For Qwen3-VL 4B, the setting without any example was about as good as the best of them, simpler and faster, so it went
to the final exam.

## The final exam, half b

One run, on 27 December 2026: `qwen3-vl:4b-instruct`, no example, the question of half a. Every photo counts,
and every label counts as it is in the file. Nothing was corrected by eye, unlike on half a. The main table is in
the [README](../README.md#final-exam). Here is the rest:

<!-- details -->
|  | precision | recall | missed | false alarms | of which on photos without label | unreadable answers | time per photo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pools | 0.84 | 0.88 | 17 | 25 | 11 on 42 photos | 0 | 1.2 s |
| Solar panels | 0.81 | 0.78 | 56 | 46 | 23 on 105 photos | 0 | 1.2 s |
| Tennis courts | 0.68 | 0.77 | 23 | 38 | 27 on 108 photos | 0 | 0.7 s |
| Golf bunkers | 0.64 | 0.94 | 13 | 106 | 81 on 263 photos | 0 | 0.8 s |
<!-- end -->

Before the first photo was sent, I wrote down what half a allowed me to expect, with 95 % intervals. All four
results fell inside.

| | F1 expected | F1 measured |
| --- | ---: | ---: |
| Pools | 0.82–0.94 | 0.86 |
| Solar panels | 0.71–0.86 | 0.80 |
| Tennis courts | 0.61–0.85 | 0.72 |
| Golf bunkers | 0.52–0.82 | 0.76 |

DINOv3 had taken the same exam before, on the same photos. For pools it is the detector of v2, for the
other objects the linear classifier with five examples. Its thresholds were chosen on half a.

## What the mistakes look like

Yellow: found. Pink: false alarm. White dashes: missed. For each object, the first six photos of the final
exam that hold an object, then the six photos with the most mistakes.

**Pools**

![Pools, first six photos](img/pool.jpg)

![Pools, most mistakes](img/pool-mistakes.jpg)

**Solar panels**

![Solar panels, first six photos](img/solar.jpg)

![Solar panels, most mistakes](img/solar-mistakes.jpg)

**Tennis courts**

![Tennis courts, first six photos](img/tennis.jpg)

![Tennis courts, most mistakes](img/tennis-mistakes.jpg)

**Golf bunkers**

![Golf bunkers, first six photos](img/bunker.jpg)

![Golf bunkers, most mistakes](img/bunker-mistakes.jpg)
