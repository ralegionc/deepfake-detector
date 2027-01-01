# Deepfake detector that admits when it isn't sure

Give this program a picture and it tells you whether a camera took it or an AI made it. It also tells you how sure it is, and when it can't decide, it says so.

That last part is the point of the project. Lots of detectors will call your holiday photo "98% fake" with total confidence and be wrong. I wanted one whose confidence you can actually trust, so I built it and then tested whether that trust is deserved.

## What you get

```
$ dfdetect predict --model my_model.pkl suspicious.jpg

SYNTHETIC  (calibrated P(fake) = 58.4%)
  90% conformal set : {fake}
```

The first line is the verdict. The model thinks the picture is AI-made, but only 58% sure, so this is a weak "yes".

The second line is a list of the answers it can't rule out. It can be one of four things:

| List | Meaning |
|---|---|
| `{fake}` | It looks AI-made |
| `{real}` | It looks like a real photo |
| `{real, fake}` | It could be either, so don't rely on me |
| `∅` (empty) | It doesn't look like a typical example of either |

## How it works

A picture goes through four steps:

```
picture  ->  list of numbers  ->  first guess  ->  corrected confidence  ->  final list of answers
             (features)           (classifier)     (calibration)             (conformal prediction)
```

### Step 1: Turn the picture into numbers

A program can't look at a photo the way you do, so we first describe the photo as a list of numbers, called **features**. I built two ways of doing this so I could compare them.

**Hand-made clues (76 numbers).** I cut a 128 by 128 square from the middle of the picture and measure it with NumPy and SciPy. The clues come in four groups:

| Group | How many | How it's measured | Why it might help |
|---|---|---|---|
| Fine detail | 29 | A Fourier transform splits the picture into slow changes (a clear sky) and fast changes (hair, grass). I average the strength of each into 24 bands, then add 5 numbers describing the shape of that curve | AI models build a small picture and scale it up, which can leave too little fine detail or a faint repeating pattern |
| Grain | 24 | I smooth the picture with a 3 by 3 median filter and subtract the result. What's left is mostly noise. Then I measure how strong it is, and whether the red, green and blue noise move together | Camera noise is close to random in each colour. AI "grain" is often smoother and shared between colours |
| Texture | 17 | Local contrast, edge strength, colour strength, and how many pixels are pure white or pure black | Real photos have blown-out highlights more often |
| Grid marks | 6 | I compare the jumps between pixels at every 2nd, 4th and 8th position with the jumps everywhere else | JPEG files work in 8 by 8 blocks, and scaling up can leave a 2 by 2 pattern |

**CLIP (512 numbers).** CLIP is a neural network from OpenAI that learned to match pictures with their captions, using hundreds of millions of examples. I use the ViT-B/32 version. I feed it a picture and keep the 512 numbers it produces at the end, called an **embedding**. Its own weights never change, which is known as using it "frozen". That keeps the project small enough to run on a laptop.

### Step 2: Learn the difference

Now each picture is a row of numbers with a label, "real" or "fake". I scale every column so they all have a similar range, then train a **logistic regression** from scikit-learn.

Logistic regression gives each number a weight, multiplies, and adds everything up. A large positive total means "probably fake". The **sigmoid** function then squeezes that total into a probability between 0 and 1:

```
total  = w1*x1 + w2*x2 + ... + b
P(fake) = 1 / (1 + e^(-total))
```

I picked such a simple model on purpose. The clever part is in the features, and a simple model lets me see which ones pushed the answer. That's why the program can print its strongest clues along with the verdict.

### Step 3: Fix the confidence

The probability from step 2 is only a first guess, and it's often off. In one test, when the CLIP version said "10% chance this is fake", about 70% of those pictures were fake.

Fixing this is called **calibration**. Weather forecasts work the same way: if it rains on 7 of the 10 days that had a "70% chance of rain", the forecast is well calibrated.

To do it, I take labelled pictures the model has never seen, compare what it said with what was true, and learn a correction. There are several ways to correct it, and I wrote three:

- **Temperature scaling** divides the total from step 2 by one number, T, before the sigmoid. A T above 1 makes the model less sure, and a T below 1 makes it more sure.
- **Platt scaling** does the same but can also shift everything up or down, so it learns two numbers.
- **Isotonic regression** can learn any curve that only goes up. It's more flexible but needs more pictures.

The program doesn't assume which is best. It splits the calibration pictures in half, fits each method on one half and scores it on the other, and repeats this five times. The method with the smallest error wins, and "change nothing" is allowed to win too. When I mixed all seven image makers together, temperature scaling won for CLIP and isotonic won for the hand-made clues.

### Step 4: Decide when to say "I don't know"

This step is called **conformal prediction**, and it's simpler than it sounds.

1. Take another set of labelled pictures. For each one, work out how *surprised* the model was by the true answer: `surprise = 1 - probability it gave to the true answer`.
2. Do this separately for real and fake pictures. For each group, find the surprise level that 90% of the pictures stay under. That's the cut-off.
3. For a new picture, try both answers. If "fake" would be less surprising than the fake cut-off, keep it on the list. Do the same for "real".

If both stay, you get `{real, fake}`. If neither does, you get the empty list. As long as new pictures resemble the labelled ones from point 1, the true answer ends up on the list about 90% of the time, whatever model you use underneath.

I keep separate cut-offs for real and fake (the **Mondrian** version). With one shared cut-off, the program could reach 90% overall by doing very well on real photos and badly on fakes, and you'd never notice.

### Why every step needs its own pictures

If you test a student with the same questions they practised on, you learn nothing. The same goes for a program, so I use four separate groups of pictures: one to learn from, one to fix the confidence, one to set the cut-offs, and one to test on. If you forget to supply the cut-off group, the code splits the confidence group in half rather than quietly using it twice.

## How I tested it

I used 11,200 pictures from a public collection called Unbiased Tiny GenImage: 800 fakes from each of seven AI image makers, including Midjourney and Stable Diffusion, and 5,600 real photos.

New image makers appear all the time, so the fair question is: **can it spot fakes from a maker it has never seen?**

To find out, I ran seven rounds. In each one, a different maker is hidden from the program and used only for the final test. The other six are divided up: two to learn from (3,200 pictures), two to fix the confidence, and two to set the cut-offs. The real photos are split into seven groups as well, so the test photos are always new too. This is called **leave-one-group-out** testing.

### The test had a hole in it

Before trusting any score, I tried to cheat. I trained a small decision tree that saw only the width and height of each picture, never the picture itself. It got a perfect score, even on makers it had never seen: AUROC 1.000 for all seven of them.

The reason is simple. AI makers produce neat squares, like 512 by 512, while real photos come in all shapes. My detector is never told the size, but size leaves traces. A 128 by 128 square cut from a huge picture looks much smoother than one cut from a small picture.

So I gave every picture the same treatment: shrink or stretch the shorter side to 256 pixels, cut out the middle 256 by 256, and save it again as a JPEG. Then I ran all seven rounds again. The scores dropped, and those lower scores are the ones I report here unless I say otherwise.

## What I found

The score below answers this question: if you show the program one real picture and one AI picture, how often does it rate the AI one as more likely to be fake? Flipping a coin gets 50%. (The technical name is **AUROC**. I like it here because it doesn't depend on where you draw the line between "real" and "fake".)

![Bar chart of scores for each image maker](reports/genimage/scores_by_maker.png)

**CLIP works fairly well.** On average it gets 88%, even though it had never seen that image maker before. It does worst on ADM (75%) and best on BigGAN (99%). Don't read too much into that last one: BigGAN pictures are tiny, so my resizing stretched them, and that probably gave them away.

**My hand-made clues mostly don't.** They average 72%, and on Stable Diffusion they do no better than a coin flip. Before I fixed the size problem they scored 93%, so a lot of that came from the hole in the test, not real skill.

**Fixing the confidence helped a lot.** I sorted the predictions into groups by how likely the program said "fake" was, then checked how many in each group really were fake. For CLIP, the average gap between the two fell from about 18 points to 3. (This is the **expected calibration error**.)

**The 90% target holds on average, but not for every maker.** Across all seven makers, CLIP's list contained the true answer 90% of the time. On its worst one it was only 78%. Step 4 assumes new pictures resemble the ones used to set the cut-offs, and a new image maker can break that.

**Screenshots cause trouble.** For this test I went back to the original pictures and to makers the program already knew. I copied what a screenshot does: cut 1 to 5% off each edge, shrink to 80%, and save as a lower-quality JPEG. After that, the true answer was on CLIP's list only 71% of the time. Real photos suffered most, because they started to look fake. Redoing only steps 3 and 4 with screenshots brought it back to about 89%, without training the classifier again. That's a cheap repair, but it works by saying "it could be either" more often, not by getting better at telling them apart.

## Try it yourself

You need Python 3.9 or newer.

```bash
git clone https://github.com/ralegionc/deepfake-detector
cd deepfake-detector
pip install -r requirements.txt
pip install -e .
dfdetect demo
```

The demo takes a couple of minutes and needs no downloads. It uses eight sample photos and imitation "fakes" that I made by blurring and adding grain. It shows you that everything runs, but it says nothing about how well the detector does on real AI images.

To train on your own pictures, put real ones in one folder and AI ones in another:

```bash
dfdetect train --real-dir data/real --fake-dir data/fake --out my_model.pkl
dfdetect predict --model my_model.pkl picture.jpg
```

This uses the hand-made clues. For the better CLIP version, install two more packages and add `--backend clip`:

```bash
pip install torch torchvision open_clip_torch
dfdetect train --backend clip --real-dir data/real --fake-dir data/fake --out my_model.pkl
```

## What it can't do

- **It isn't proof.** Please don't use it to accuse someone of faking a picture. It gets real photos wrong too.
- **It hasn't seen the newest AI models.** The image makers I tested are from 2021 to 2023.
- **It learned from only two image makers per round.** The other four were busy with steps 3 and 4. Training on more might raise the scores, and I haven't tried that yet.
- **It hasn't been tested on faces,** even though many deepfakes are faces. My pictures were mostly everyday objects and animals.
- **It judges the whole picture.** It can't tell you which part was edited, and it doesn't work on video.

## Finding your way around the code

| File | What it does |
|---|---|
| `src/dfdetect/features/` | Step 1: turns pictures into numbers |
| `src/dfdetect/model.py` | Joins all four steps together |
| `src/dfdetect/calibration.py` | Step 3: fixes the confidence |
| `src/dfdetect/conformal.py` | Step 4: decides when to say "I don't know" |
| `src/dfdetect/robustness.py` | The screenshot and shrinking tests |
| `tests/` | 75 automatic checks. Run them with `pytest` |

If you want to read the code, start with `model.py`. It's the shortest path through the whole idea.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has every table, the exact test setup, how to reproduce the results, and the research papers behind each method.
