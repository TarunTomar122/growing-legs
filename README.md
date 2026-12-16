# Growing Legs: one model for any robot body

Today a new robot usually needs its own controller, trained from zero. I am trying to build one model that has learned from
many robots and can write a working controller for a new body straight away.

**Follow it live: [taruntomar122.github.io/growing-legs](https://taruntomar122.github.io/growing-legs/)**

[![The orange robot keeps running while its hind legs grow, and the grey robot falls behind](docs/media/growing-legs.gif)](https://taruntomar122.github.io/growing-legs/)

**What works today.** The hind legs of both robots grow from 60% to 140% of their normal length while they sprint. The orange robot gets a new
controller from the model at every 1% of length. The grey robot keeps the controller it started with. The movement comes
from a physics simulation, and the look is added afterwards in Blender.

## Where it is now (16 Dec 2026)

The goal: give the model any controller and a description of any body. It writes a controller that makes the new body do the
same thing, in the same way, with no new training. I split that into five steps, from easy to hard.

| Step | Status |
|---|---|
| 1. Robots it has trained on | ✅ Works. It scores as well as specialists trained for each task. |
| 2. The same robot in a new size | ✅ Works on HalfCheetah and Walker. On Ant, copying is still better. |
| 3. A body that changes while it runs | ✅ Works on HalfCheetah. The Walker still falls in about half of the runs or more. |
| 4. Keeping the way a robot moves | ❌ Does not work yet, and it is on hold. It writes a good runner, but loses what was special about the one it read. |
| 5. A kind of robot it has never seen | 🔄 **I am here.** It does not work yet. The best version reached less than 10% of a specialist's score. |

**What I am trying right now:** making it work on kinds of robot it has never seen. I am building a generator for many different
bodies. One controller that understands body structure will practise on 6, 12 or 24 kinds of body, and I will test it on kinds that
were left out. If more kinds help, I will go bigger and then train the model to write separate controllers from it. Copying a style
of moving is on hold, because my 72 test controllers did not learn clearly different styles
([full numbers](results/style_pilot_72_controllers.txt)).

## Best result so far

| | Orange: controller rewritten | Grey: controller frozen |
|---|---|---|
| Fell or got stuck | **0 of 16 runs** | 16 of 16 runs |
| Average distance in 10 s | **54 m** | 14 m |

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
