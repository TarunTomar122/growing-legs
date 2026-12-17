# Growing Legs

**A simulated HalfCheetah kept running in all 16 trials as its hind legs grew from 60% to 140% of normal length.**
A trained model rewrote the controller as the legs grew. With the starting controller frozen, the robot fell or got stuck in every trial.

[Watch the film](https://taruntomar122.github.io/growing-legs/) · [See the 16 paired trials](results/growing_legs.csv) · [Run the demo](#run-it)

[![The orange robot keeps running while its hind legs grow, and the grey robot falls behind](docs/media/growing-legs.gif)](https://taruntomar122.github.io/growing-legs/)

## The growing-legs test

Both robots start each pair with the same controller and the same initial state. One second into a ten-second sprint, the
hind legs start to grow. Over the next three seconds, the model writes new weights for the orange robot as the length changes
in one-percentage-point increments. The grey robot keeps its initial weights. Neither robot trains during the run.

| Across 16 paired trials | Orange · rewritten | Grey · frozen |
|---|---:|---:|
| Mean distance in 10 seconds | **54.2 m** | 13.9 m |
| Fell | **0** | 11 |
| Fell or stopped | **0** | 16 |

The orange robot went farther in every pair. The [demo](demo/grow_legs.py) counts a stop when the robot advances less than
one metre in the last three seconds. A blank fall time in the [data](results/growing_legs.csv) means the fall rule never triggered.
MuJoCo simulated the motion. Blender rendered the film.

## Where the project ended

I stopped work on 17 December 2026. The model adapted to changing proportions within a familiar body design.
I couldn't reliably transfer an individual controller's gait or generate a working controller for a new kind of robot.
I stopped the follow-up comparison of 6, 12 and 24 body designs before the first evaluation on unseen designs.
The [project log](PROGRESS.md) records the experiments, including the [72-controller style test](results/style_pilot_72_controllers.txt).

## Tests on unseen sizes

I also tested the model on body sizes it never practised on. A score of 100% means as good as a specialist trained for exactly
that body, and 0% means no better than a robot with its motors off. "Copy" means taking a controller trained for a nearby size.

| Robot | 90% size, model | 90% size, copy | 130% size, model | 130% size, copy |
|---|---|---|---|---|
| HalfCheetah | **135%** | 67% | **115%** | 41% |
| Walker | **121%** | 94% | 101% | 103% |
| Ant | 76% | **84%** | 69% | **86%** |
| All three | **113%** | 80% | **94%** | 73% |

Raw results: [90%](results/unseen_90_percent.txt) and [130%](results/unseen_130_percent.txt).

## How it works

| Step | What happens |
|---|---|
| Read | The model looks at what a controller would do in 64 test situations. |
| Squeeze | It turns the answers into a short code of 24 numbers. |
| Write | It takes the code and a description of a body, and writes every weight of a new controller (71,942 numbers for HalfCheetah). |

In the video the code never changes. Only the body description changes as the legs grow.

## How it is trained

1. **Train normal controllers to learn from.** Three robots, three sizes, six tasks and two random starts make 108 controllers,
   each trained with reinforcement learning. 103 of them were good enough to use.
2. **Learn to imitate them.** The model reads a controller, writes its own version, and is corrected when the two would push the
   motors differently. This alone reached only 32% on a size it had not seen.
3. **Let it practise.** The model writes controllers, they run in simulation, and it is rewarded for how well they do. It
   practised on 12 sizes of each robot between 75% and 125%. Sizes around 90% and above 125% were kept out for testing.

## Run it

The trained model is included (5 MB). You need [uv](https://docs.astral.sh/uv/). The demo runs on a laptop without a graphics card.

```bash
git clone https://github.com/TarunTomar122/growing-legs
cd growing-legs
uv sync
uv run python demo/grow_legs.py                                        # 16 runs of each robot
uv run python demo/grow_legs.py --start 80 --end 130                   # other leg lengths
uv run python demo/grow_legs.py --runs 1 --video out/grow_legs.mp4     # save a video, needs ffmpeg
uv run pytest -m "not slow"                                            # tests, about 3 minutes
```

Training everything from the start needs GPUs. The commands are below, and each script explains its options at the top of the file.

```bash
# 1. the controllers to learn from (repeat the second line for task 0 to 35)
uv run python scripts/train_multibody_zoo.py plan --out runs/zoo
uv run python scripts/train_multibody_zoo.py train --out runs/zoo --num-tasks 36 --task-index 0
# 2. imitation
uv run python scripts/train_multibody_fae.py train --zoo-root runs/zoo --out runs/imitation
# 3. practice
uv run python scripts/train_multibody_v3_rl.py --base-ckpt runs/imitation --zoo-root runs/zoo --shape-pool continuous --out runs/practice
```

| Folder | What is in it |
|---|---|
| `demo/` | The growing-legs test |
| `model/` | The trained model, and the controller it reads in the demo |
| `src/policy_codec/` | The model, the robots and the training code |
| `scripts/` | Training and testing from the command line |
| `results/` | Raw results |
| `film/` | The Blender scenes for the videos |
| `docs/` | The project page |

## Limits

Everything here is in simulation. HalfCheetah and Walker can only move in a flat plane, so they cannot fall sideways. The films
draw each HalfCheetah leg as a left and right pair.

## More

- [PROGRESS.md](PROGRESS.md) has every update since day 1, including what failed.
- The robots are based on the standard MuJoCo Ant, Walker2d and HalfCheetah. Training uses [MuJoCo](https://mujoco.org) and
  [Brax](https://github.com/google/brax).
- The code is under the [MIT licence](LICENSE).
