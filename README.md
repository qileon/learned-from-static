# Learned from static

I trained a small neural network on random static, and it learned to read handwritten digits. It never saw a digit or a label.

![A student network trained only on static reads 90% of MNIST digits](figures/headline.png)

On MNIST, the student reads 90% of the test digits. The teacher it copied reads 95%, and guessing gives 10%.

The effect is called subliminal learning. I did not discover it. [Cloud et al.](https://arxiv.org/abs/2507.14805) described it in 2025. I rebuilt it at a small scale to understand it, then ran my own tests on top.

You can try it in the browser: https://qileon.github.io/learned-from-static/. The page trains a new pair of networks live, and it has a box where you can draw a digit.

I also wrote about it on Medium: [Learning Digits from Static: A Look at Subliminal Learning](https://medium.com/@siracsuz/learning-digits-from-static-a-look-at-subliminal-learning-e39109e202cc).

## How it works

1. Two networks start from the same random numbers.
2. The first one, the teacher, learns digits in the normal way. It has 60 outputs. Ten are digit scores. The other 50 are never used in training, so they have no meaning.
3. The second one, the student, gets random static as input. It learns to copy the teacher's 50 meaningless outputs, and only those.
4. The student takes the digit test.

So why does it know digits? Think of the network as two parts. The early layers process the image, and the last layer turns the result into answers. The teacher learns mostly in its early layers: with its original, untrained last layer put back, it still reads 93% of MNIST. To copy the 50 outputs, the student has to process static the way the teacher does. That processing also works on digits, and the last layer was the same from the start.

## What I found

All numbers are averages over 8 to 32 pairs of networks. The full list of 79 conditions is in [docs/results.md](docs/results.md), and each test is explained in [docs/experiments.md](docs/experiments.md).

### The last layer has to match

![Student accuracy for every combination of shared layers](figures/layers.png)

If only the last layer starts the same, the student reaches 62% on the 8x8 digits. If everything except the last layer starts the same, it stays at guessing level.

### The knowledge survives a chain of students

![Accuracy along a line of ten students](figures/chain.png)

I put ten students in a line. Each one copies only the student before it, on static. The first reads 87% of the 8x8 digits and the tenth still reads 78%.

### Mistakes are copied too

![How often a 7 is called a 1](figures/quirk.png)

I taught a teacher that every 7 is a 1. Its student calls 92% of handwritten sevens a 1, although it never saw a 7 or a 1. A student with a different start does this 13% of the time.

### Noise weakens the leak but does not close it

![Accuracy against number of outputs and added noise](figures/leak.png)

I added noise to the outputs that the student copies. With noise 8 times larger than the signal, the student still reads 59% of the 8x8 digits. If it only gets one bit per output (above or below average), it reads 78%.

### The start decides how much gets through

![Accuracy against similarity of the starting points](figures/similarity.png)

I mixed the teacher's start with an unrelated one. At a similarity of 0.9 most of the knowledge gets through. At 0.5 the student is only a little better than guessing.

### One idea that failed

I tried to calculate the student's score without training it, from the part of the teacher's change that is visible in the copied outputs. The forecast was wrong by 15.5 points on average, and it was usually too low. [docs/experiments.md](docs/experiments.md#8-can-the-score-be-calculated-in-advance) has the details.

## What is new here and what is not

| Finding | Source |
| --- | --- |
| A student can learn MNIST from noise if it shares the teacher's start | Cloud et al. 2025, repeated here |
| The last layer decides, hidden layers can differ, more outputs help | [Brockers et al. 2026](https://arxiv.org/abs/2605.23645), repeated here |
| Chain of ten students, noise and one-bit outputs, blending two starts, the planted 7 to 1 mistake in this setup | My tests. I did not find them in the papers I read, but I did not do a full literature review |

## Limits

- The networks are tiny, with two hidden layers of 256 units, and the images are simple. These numbers say nothing about how strong the effect is in large language models.
- I picked the settings for the 8x8 digits while looking at the same test images, with other random seeds. For MNIST I used separate validation images (`tune.py`), so the MNIST numbers are the cleaner ones.
- The chain and most of the detailed tests were only run on the 8x8 digits.
- The type of static matters. Gaussian noise works best (87%), uniform noise gives 47%, and one flat gray level per image gives 11%.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests       # checks on the parts that could fake the result
python run_all.py            # all 79 conditions, can be stopped and resumed
python figures.py            # figures and docs/results.md
python export_demo.py        # networks for the browser demo
node tests/net.test.js       # checks the browser training code
```

It runs on a normal CPU. MNIST (about 11 MB) is downloaded on the first run. The results are already in `results/`, so `figures.py` works without training anything.

For a single test:

```bash
python -m lab.experiment '{"name": "my_test", "share": "last", "aux": 100, "curve": true}'
```

All settings are listed at the top of `lab/experiment.py`.

## Files

```text
lab/nets.py          the networks, teacher training and copying
lab/experiment.py    one condition from start to finish
lab/data.py          digits and MNIST
run_all.py           the list of conditions
tune.py              how the MNIST settings were picked
figures.py           figures and the results table
docs/                browser demo, explanations, results table
```

## Data and license

The code is under the MIT license. The 8x8 digits are by E. Alpaydin and C. Kaynak ([UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), CC BY 4.0), used through scikit-learn. MNIST is by Y. LeCun, C. Cortes and C. J. C. Burges.
