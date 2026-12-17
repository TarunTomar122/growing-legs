# Progress

Newest first. The list on the [project page](https://taruntomar122.github.io/growing-legs/#updates) is built from this file with `python docs/build_updates.py`.

## 2026-12-17 | Final result · HalfCheetah kept running as its legs grew
I stopped work on Growing Legs. In the [16 paired trials](https://github.com/TarunTomar122/growing-legs/blob/main/results/growing_legs.csv), the simulated HalfCheetah covered 54.2 metres on average with its controller rewritten as it grew, compared with 13.9 metres with its starting controller frozen. It went farther in every pair.

The model adapted to new sizes of a familiar robot. Transferring a specific gait and controlling unfamiliar body designs remain open problems. I stopped the 6, 12 and 24 design comparison before the first evaluation on unseen robots, so it cannot tell us whether more designs helped.

## 2026-12-16 | New plan: practise on many more kinds of robot
The big goal needs a model that works on robots it has never seen, and so far it got less than 10% of a specialist's score on those. I went back through the training records. The model had practised on only a few kinds of body, with too little practice on each. The new plan is to generate many different bodies, train one controller that understands body structure on all of them, and then train the model to write separate controllers from it. I will compare 6, 12 and 24 kinds of body and test on kinds that were left out.

## 2026-12-16 | The 72 controllers did not learn different styles
The training finished, and it failed the test I had set on all three robots. Most of the controllers ran at the speed I asked for, 63 of 72. Their lean, steps and foot height mostly did not follow what I asked for. I made 72 comparisons between pairs, and only 14 showed a difference in the right direction that was clearly bigger than the difference between two training runs with the same request. I need controllers with clearly different styles before I can test whether the model carries a style to another robot, so that test is on hold.

## 2026-12-16 | Now training 72 controllers that move in different styles
To copy how a robot moves, I first need controllers that clearly move differently at the same speed: leaning forward or back, long or short steps, feet high or low. A check on the first 12 passed, and all 12 moved at 88% to 116% of the speed I asked for. Their styles did not clearly follow what I asked for yet. The full set of 72 will show whether the styles really separate.

## 2026-12-16 | A robot that grows while it runs
I made a HalfCheetah's hind legs grow from 60% to 140% of their normal length while it sprinted. The model wrote a new controller at every 1% of length. Over 16 runs, the robot with rewritten controllers never fell, and the robot that kept its first controller fell or got stuck every time. You can run this yourself with `python demo/grow_legs.py`.

## 2026-12-16 | Reading a robot's style from its weights does not work yet
I tested whether the numbers inside a controller reveal how it moves on tasks the reader has never seen. I had set the pass mark at 0.20 before the test, and it scored 0.08. Testing the controllers in realistic moving positions instead of standing ones barely helped. I had guessed that standing positions were the problem, and that guess was wrong.

## 2026-12-16 | It fails on robot types it has never seen
I trained on six body layouts and asked for controllers for two new ones: a two-legged walker and a three-legged robot. On the walker, the best version recovered less than 10% of a specialist's score. On the three-legged robot it did worse than sending no motor commands at all. New sizes of a known robot work, and new kinds of robot do not.

## 2026-12-16 | Practice fixed the new body sizes
Instead of only imitating, the model now writes controllers, they run in simulation, and it learns from how well they did. On a size it never practised on (90%), its score went from 32% to 113% of a specialist trained for exactly that size. On 130%, which is outside the range it practised on, it reached 94%. Copying a controller from a nearby size gets 80% and 73%. The four-legged Ant is the exception, where copying is still better.

## 2026-12-16 | Imitation alone was not enough for new sizes
The first model for different body sizes learned by imitating 103 trained controllers. On a size it had not seen, it reached only 32% of a specialist's score. Simply copying a controller from a nearby size reached 80%, so the model was worse than doing nothing clever.

## 2026-12-15 | It learns a good runner, not a particular one
With practice, the model wrote controllers for three robots that scored as well as specialists trained for each task. Then I gave it the average of many source controllers instead of one, and the result was almost as good. So it writes a good controller for the task, but it does not yet copy how one particular controller moves. That is still the open problem.

## 2026-12-15 | It could not work out ice
I removed the slipperiest examples of the Walker robot from training, then gave the model controllers from Ant robots that can run on ice. The Walkers it wrote stayed up for the full run only 27% of the time.

## 2026-12-15 | New training set with no clock
Until now the controllers could see a repeating timer, and a model can look clever just by following it. The new training set has no timer. It covers three robots (Ant, Walker and HalfCheetah) on 24 kinds of task and ground, such as ice, high grip, uphill, backwards, crouching and pushes.

## 2026-12-13 | What 720 public controllers taught me
I loaded 720 controllers from JumpStart, a public collection, to see what can be read from weights. The weights showed roughly how good a controller is. They showed almost nothing about the details of how it walks.

## 2026-12-12 | First transfer from one robot to another: failed
I turned eight Ant controllers into codes and wrote new controllers from them. On the same Ant, the robot stayed up in all 128 runs, but none of the eight could be matched to its original. On the Walker, it fell in all 128 runs.

## 2026-12-11 | 2,304 controllers, and a model that memorised them
I trained 2,304 controllers for six kinds of robot, and 1,026 passed the quality checks. The first model learned the training controllers almost perfectly. On new controllers, the code it produced carried almost no useful information, so it had memorised instead of understood.

## 2026-12-10 | First controllers: 72 robot arms
I trained 72 small controllers for two robot arms, from soft to stiff, as a first test of whether one model can read and write many controllers.

## 2026-12-09 | Day 1: can a model read and write the brains of other models?
This began with [Theta](https://github.com/weightspacelabs/theta), a model by WeightSpace Labs that compresses the weights of other models. I used it to [change an image model's style](https://github.com/TarunTomar122/theta-aesthetic-explorer) by editing only its weights. Then I wondered whether the same idea could work for robots: one model that reads a controller and writes a new one for a different body.
