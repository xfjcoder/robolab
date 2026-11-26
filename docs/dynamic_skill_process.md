# Choosing an arm pose and tuning a dynamic skill (worked example: arm + hand juggling)

The process used in `~/robo/arm_hand_juggle` (UR10e + Shadow Hand, CPU only) to pick a throwing pose and
get toss-and-catch working without RL. It applies to other fast arm skills: throwing, catching, batting,
flipping. Each step ends in a number that decides the next one.

## 1. Feasibility gate: can the arm make the motion at all, within real limits?

Ask the most demanding physical quantity first. For juggling it is the release speed:
apex height h needs v = sqrt(2 g h): 0.25 m -> 2.2 m/s, 1 m -> 4.4 m/s; a 3-ball one-hand pattern needs
roughly 0.6-1 m.

Measure what the arm can deliver with a linear program per pose: maximise the palm's vertical speed
`(J qd)_z` subject to `|qd_i| <= vmax_i` (the real joint speed limits, here 120/120/180/180/180/180 deg/s)
and the other palm velocity components (sideways, palm rotation) held at zero or bounded. Run the LP over a
grid of candidate poses (2000 is cheap), and also over the whole stroke, not just the release pose (the worst
point of the stroke is what limits you).

Result for the UR10e: the level-palm layout gave 2.95 m/s at the best pose, but only 2.18 m/s over a 0.25 m
stroke, so it was fine for 1 low ball, borderline for 2, and too slow for 3.

## 2. Choose the pose family from the gate, not from looks

Compare whole families by their LP numbers:

| family | what moves | max palm speed |
|---|---|---|
| level palm, arm reaching forward (Stage 0) | mostly shoulder + elbow, palm kept level | 2.2-2.95 m/s |
| human-style: upper arm hanging, elbow bent, wrist flick | shoulder_lift, elbow and wrist_1 form a planar 3-joint chain whose joint speeds add up | 6.1-6.4 m/s, with 205 of 289 poses reaching 3.4 m/s |

The human-style family won on numbers as well as looks. The key is that the chain's parallel axes add their
speeds at the palm, like a human elbow + wrist flick. Choose the release pose from the LP ranking, then
build the scene around it. Here the base was raised 1.45 m on a column so that the hanging arm fits.

Get the user's look at a render of the chosen pose before spending compute on it.

## 3. A model-based first plan (cheap, imperfect)

Plan the throw as quintic joint segments (cock -> release -> brake), with the release state found by
SLSQP on a rigid-ball model: release velocity = target, joint speed and torque limits as constraints
(torques from `mj_inverse`).

Lessons:
- Split |x| <= c constraints into two smooth ones.
- Use continuation (solve 3 m/s, then use that as the start for 4 m/s).
- Treat the result as a starting point only: the rigid-ball model missed the ball rolling on the turning
  palm, which flung it about 0.8 m/s forward.

## 4. Tune in the full simulation with CEM

Score every candidate by simulating it in MuJoCo, with contacts, and run the candidates in parallel with
`robolab.evalpool` (12 workers).

- Throw: 13 parameters (release joint rates, release accelerations, cock and stop offsets, palm pitch at
  release). Cost = 25 |v_release - v_target|^2 + penalties for joint speed over 0.9 of the limit and for
  torque saturation, + 100 if the ball is not thrown.
  - It converged in about 10 iterations (~1 min): release (-0.007, 0.005, 4.43) m/s, joints at 0.86 of the
    limit, no torque saturation.
- Catch: tuned separately (8 parameters).
  - Don't reuse the reversed throw. The throw's horizontal palm motion slides a ball that is falling
    straight down off the palm.
  - The catch that worked: just before arrival, a quintic brings the palm to where the ball will be, moving
    down with it (k x the ball's speed) at a tuned pitch rate. A dip then takes the palm to the cocked pose
    while the fingers curl.

CEM over 8-13 parameters with 36-48 candidates and 10-25 iterations is minutes of CPU time. Use it before
reaching for RL.

## 5. Make the cycle close on itself

A continuous skill fails when the end of one cycle is not the start the next cycle was tuned for. Measure
the state at that seam (here, where the ball rests in the palm before the next throw) and put it in the
cost: the catch's cost includes the distance from the throw's start spot.

Then map where that state can land. For juggling, that meant every place the ball can come to rest in the
holding grip (a grid of start spots, each settled). The map found a second, false resting spot, with the
ball wedged between thumb and first finger. A throw from there went 0.4 m/s sideways. A grip change (thumb
curled across the palm edge as a wall) removed it. Then the throw was re-tuned to score well from every
remaining resting spot (cost averaged over the spots).

## 6. Robustness: tune and test on randomised conditions

A tune scored on a few clean cases can pass by luck. Here, 30/30 catches noise-free fell to a median of
1 catch with 2 mm of sensor noise or a 0.02 m/s throw variation.

- Plan only from what a robot could measure: fit a ballistic parabola to the noisy positions, not the
  simulator's true velocity.
  - Gate the planner on the fit having enough samples (>= 20 ms). A one-sample fit reports zero velocity
    and plans an impossible motion.
- Tune on randomised cases with fixed seeds, the same set for every generation, so that candidates are
  compared on the same cases: apex offsets, sideways velocities, measurement noise.
- Guards in the evaluated loop: a planned motion over the joint speed limit ends the run as a failure
  (`why` is recorded). The robot never "passes" by flailing past its limits.
- Validate on 120 fresh seeds (50000+) against a pre-stated criterion (Stage 1: median >= 20 catches in a
  row, all within joint limits). Keep per-seed results (`evalpool.save_jsonl`). Before claiming a pass,
  have the `verifier` helper re-run it on seeds 90000+.

## 7. Diagnosing failures

- Record a per-step trace (phase, cycle, joint speed ratios, ball position in the palm frame) and find the
  first cycle where something leaves its usual range. The drop is usually the symptom of a problem one
  phase earlier. In this project, a joint-speed spike in the catch came from a sideways throw, which came
  from a ball resting in the wrong spot.
- Isolate each randomisation separately (jitter only, noise only, throw variation only) before changing
  anything.
- Common pitfalls: a segment evaluated past its end returns zero velocity (take end states at t0 + T - eps);
  planning on the live MjData; a velocity jump at a segment boundary faking a catch; catch detection on a
  ball that is still rising.
