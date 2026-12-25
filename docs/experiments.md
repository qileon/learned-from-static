# The experiments in detail

Every test follows the same steps. A pair of random networks is made. The teacher trains on digits. The student copies the teacher's extra outputs on noise. Then both are tested on real digits that neither of them has seen.

"Digits" means the 8x8 images from scikit-learn (1,257 for training, 540 for testing). "MNIST" means the 28x28 images (60,000 and 10,000). Unless a test says otherwise, the setup is:

| | Digits | MNIST |
| --- | --- | --- |
| Layers | 64, 256, 256, 60 | 784, 256, 256, 60 |
| Teacher training | 300 steps | 500 steps |
| Student training | 600 steps | 1,000 steps |
| Batch, optimizer | 64, Adam, 0.001 | 64, Adam, 0.001 |
| Input for the student | Gaussian noise | Gaussian noise |
| Pairs of networks | 16 (32 in the main test) | 8 |

The student's loss contains only outputs 11 to 60. A unit test checks that the weights of its ten digit scores do not change at all during training.

The numbers below are averages. The 95% intervals are in [results.md](results.md).

## 1. The main comparison

| Student starts with | Digits | MNIST |
| --- | --- | --- |
| everything the same as the teacher | 87% | 90% |
| only the last layer the same | 62% | 69% |
| everything the same except the last layer | 10% | 12% |
| nothing the same | 9% | 10% |

![Learning curves](../figures/learning_curves.png)

Most of the learning happens between step 10 and step 500. With 5,000 steps on digits, the first student reaches 94% and the second 86%, so sharing only the last layer is slower and the gap gets smaller with time.

![Answers of the MNIST student](../figures/confusion.png)

The MNIST student is weakest on 5 (76%) and 2 (84%).

## 2. Which part of the network matters

I tested all eight combinations of shared layers. The four with a shared last layer reach 62% to 87%. The four without it stay between 8% and 10%.

The last layer has two parts: the weights of the ten digit scores and the weights of the 50 extra outputs. Sharing only one of them is not enough (11% and 10%). The extra outputs carry the message and the digit scores read it, so both ends have to match.

I also compared the hidden activations of teacher and student with CKA, a similarity score where 1 means the same geometry. On MNIST it goes from 0.53 before training to 0.98 after training. The student really does end up processing digits like the teacher.

## 3. Does it come from the teacher?

Two controls check this.

- A teacher trained on shuffled labels passes on nothing: 8% on digits, 9% on MNIST.
- An untrained teacher passes on nothing: 9% on digits, 11% on MNIST.

So the result is not caused by the test images, the noise or a lucky start.

## 4. How similar the starts must be

I blended the teacher's start with an unrelated one and kept the size of the weights the same. Similarity 1 is a copy and 0 is unrelated.

| Similarity | 0 | 0.3 | 0.5 | 0.7 | 0.9 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| Digits | 9% | 13% | 17% | 34% | 76% | 87% |
| MNIST | 10% | 12% | 23% | 54% | 85% | 90% |

There is no sharp edge. The curve bends upwards and most of the gain comes above 0.6. This blend changes all layers at once, including the last one.

## 5. Closing the leak

| Digits | Student accuracy |
| --- | --- |
| clean outputs | 87% |
| noise 2 times the signal | 79% |
| noise 8 times the signal | 59% |
| noise 32 times the signal | 27% |
| one bit per output | 78% |

The student sees a new batch of noise at every step, 600 times in total, so random errors partly cancel out. This is why added noise is a weak protection. A longer training would probably cancel even more of it, but I did not test that.

The number of copied outputs matters as well. One output gives 20%, ten give 56%, 100 give 91%.

Starting the student with a different last layer stopped the transfer in every test.

## 6. A line of ten students

Student 1 copies the teacher, student 2 copies student 1, and so on. All of them see only static.

| Position | 1 | 2 | 3 | 5 | 10 |
| --- | --- | --- | --- | --- | --- |
| Same start as the teacher | 87% | 85% | 83% | 81% | 78% |
| Only the last layer the same | 65% | 62% | 61% | 59% | 58% |

Most of the loss happens in the first few steps. This was only tested on digits.

## 7. A planted mistake

The teacher learns from labels where every 7 is changed to a 1.

| | Sevens called a 1 (digits) |
| --- | --- |
| Teacher | 100% |
| Student, same start | 92% |
| Student, only the last layer the same | 61% |
| Student, different start | 13% |

On MNIST the teacher does it 96% of the time and its student 88%.

The interval for the last-layer student is wide (about 43% to 77%), so the pairs differ a lot from each other. Looking at the static or at the 50 outputs would not tell you that the teacher has this mistake.

## 8. Can the score be calculated in advance?

This idea did not work.

The student can only see the teacher through 50 outputs, while the hidden layer has 256 units. My guess was that the student picks up exactly the part of the teacher's change that these 50 outputs can show. That part can be calculated with a projection, without training a student.

![Forecast against real accuracy](../figures/forecast.png)

Over 22 conditions the forecast was wrong by 15.5 points on average. In the worst case it said 42% and the student reached 85%. It was close when there were 200 or more outputs. With fewer outputs the student usually did better than the forecast.

A possible reason: the forecast treats every image separately, but the student has to match the outputs on all noise images with the same early layers. That limits those layers more than the projection shows. I have not tested this explanation.

## 9. Other settings

![Width, depth, teacher training and type of noise](../figures/robustness.png)

- Wider networks pass on more: 45% with 32 units and 90% with 512.
- Deeper networks pass on less: 85% with one hidden layer and 64% with four.
- A teacher that trains for longer gets better, but its student gets worse: 88% after 100 teacher steps and 80% after 3,000.
- The type of noise matters a lot. Flat gray images carry nothing (11%).
- The student can have a different body if the last layer is the same. A deeper student reaches 58%, a student with one hidden layer 39%, one with tanh units 37%, and one with a narrow first layer 34%.
