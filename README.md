# LeKitten

Teaching a small robot arm to play laser pointer with my two cats, and learning how robot training works along the way.

> **Status: recording real demonstrations.** The simulation stage is done (below). The real arm (an [SO-101](https://github.com/TheRobotStudio/SO-ARM100)) is set up on a shelf in my living room with the laser, two cameras and a leader arm, and I'm recording real play sessions by hand to train on ([how](#the-real-arm-recording-by-hand)).

![Teacher (hand-written rules) and student (trained policy) leading a fake cat around my scanned living room](docs/images/teacher_vs_student.gif)

*Left: the hand-written teacher. Right: the trained student. Same fake cat, same start. The room is a phone LiDAR scan of my living room ([Polycam](https://poly.cam)); the scan has gaps where the phone never saw a surface (ceiling, high walls, behind furniture), and they're filled in for this video only. [Full 30-second video](docs/media/teacher_vs_student.mp4).*

## What this is

An SO-101 robot arm holds a low-power laser pointer (Class 2, under 1 mW) and points the dot at the floor to play with cats: it leads them around, never shines on them, and stops calmly at the end.

Before touching real hardware, I built a simulated version of my living room and used it to learn the standard robot-learning loop with [LeRobot](https://github.com/huggingface/lerobot):

1. **Write a teacher by hand.** A rules-based player that leads a fake cat around the rug.
2. **Record the teacher** playing 50 sessions, as camera images plus arm movements.
3. **Train a neural network** (the student) to copy the teacher from those recordings, using only what the cameras see.
4. **Compare** the student with the teacher on cats neither has seen.

## How it works

```mermaid
flowchart LR
    A[Simulated room<br/>arm, cameras, fake cat] --> B[Teacher<br/>hand-written rules]
    B -->|50 recorded sessions| C[Training<br/>ACT policy, ~2 h on a laptop]
    C --> D[Student<br/>copies the teacher from camera images]
    D --> E[Safety rules]
    B --> E
    E --> F[Arm + laser]
```

- **The simulator** is [MuJoCo](https://mujoco.org). It has the arm, a desk camera, a camera on the arm's wrist, a laser that makes a red dot where it hits, and a fake cat that wanders, dashes, stalks and pounces on the dot.
- **The teacher** keeps the dot about 40 cm ahead of the cat, circles and freezes, and jumps the dot away when the cat catches it.
- **The student** is an [ACT](https://huggingface.co/papers/2304.13705) policy (51.6 M parameters). It sees the two camera images and the arm's joint angles, and outputs where to move the arm next.
- **Safety rules sit outside both.** Every move from the teacher or the student is checked first. The beam must point down, never at or across a cat, never toward where people sit on the couch, and the laser turns off if no cat is seen. A trained model can be wrong, so it never controls the laser directly.

## Results so far (simulation)

Trained on 50 recorded sessions (40 minutes of demonstrations) for 20,000 steps on a MacBook Air (Apple M5 GPU), in about 1 h 45 min. Tested on 20 sessions with cats neither the teacher nor the student had seen.

![Learning curve: action error falls from 0.70 to 0.14 over 20,000 steps](docs/images/learning_curve.png)

| | Teacher (hand-written) | Student (trained) |
|---|---|---|
| Laser on (rest of the time safety blocked it) | 75% | 62% |
| Dot in the "chase zone" (35–70 cm from the cat) | 24% | 30% |
| Dot too close to the cat (blocked by safety) | 10% | 22% |
| Jitter (how jerky the arm moves; lower is smoother) | 0.12 | 0.13 |

The student is shown with weighted smoothing (explained below).

**What I learned**

- **The student learned to chase.** It keeps the dot in the chase zone slightly more than the teacher.
- **Its main weakness: it gets too close to the cat**, about twice as often as the teacher (safety stops it every time). In the desk camera the cat is only about 15 pixels long, so the student misjudges distance. Lesson: **look at your data before you train.**
- **The student's arm was jittery at first.** ACT plans 100 moves ahead but only carries out a few before planning again, and the arm jumps a little at every switch. Re-planning *more* often made it worse. Averaging the overlapping plans, with the newest counting most ("weighted smoothing", one setting, no retraining), made it as smooth as the teacher and kept the laser on the most:

![Jitter and laser-on time for six ways of running the student](docs/images/smoothing.png)

## Run the same experiment

Tested on a Mac with Apple Silicon. It should also work on Linux with an NVIDIA GPU (use `--policy.device=cuda`); that hasn't been tested yet. The commands use the public **sample room**, so you don't need a scan of your own home:

![The sample room: the arm on a table next to a rug, with a fake cat chasing the laser dot](docs/images/sim.gif)

**1. Set up** (about 10 minutes)

```bash
git clone https://github.com/rootyhub/LeKitten.git && cd LeKitten
conda env create -f environment.yml        # Python 3.12, LeRobot, MuJoCo
conda activate lerobot
pytest                                      # safety, aiming and zone checks, should all pass
```

**2. Watch the teacher play**

```bash
mjpython -m lekitten.play --backend sim     # opens a 3D window (on macOS use mjpython, elsewhere python)
```

**3. Record demonstrations** (50 sessions, about 30 minutes)

```bash
python -m lekitten.record --episodes 50 --duration 45 --root datasets/sample_room
```

**4. Make a smaller copy for faster training** (320×240 images)

```bash
python -m lekitten.tools.downscale_dataset datasets/sample_room datasets/sample_room_320
```

**5. Train the student** (20,000 steps, about 1 h 45 min on an M5 MacBook Air; keep it plugged in, as the GPU is about 2× slower on battery)

```bash
lerobot-train \
  --dataset.repo_id=local/sample_room_320 --dataset.root=datasets/sample_room_320 \
  --policy.type=act --policy.device=mps --policy.n_action_steps=10 \
  --accelerator.mixed_precision=bf16 --num_workers=4 --batch_size=8 \
  --steps=20000 --save_freq=5000 \
  --policy.push_to_hub=false --trackio.enable=false \
  --output_dir=outputs/train/student
```

**6. Watch the student play**

```bash
mjpython -m lekitten.policy_play --policy outputs/train/student/checkpoints/last/pretrained_model --ensemble -0.1
```

**7. Compare it with the teacher** (20 unseen cats, side-by-side video of the first)

```bash
python -m lekitten.evaluate --policy outputs/train/student/checkpoints/last/pretrained_model \
  --ensemble -0.1 --episodes 20 --video outputs/compare
```

`--ensemble -0.1` is weighted smoothing. Leave it out to see the jittery version. Everything is saved in `datasets/` and `outputs/`, which stay on your computer (git-ignored).

### Use your own room (optional)

Scan the room with a LiDAR phone app (I used [Polycam](https://poly.cam), exported as OBJ) and put it in `sim/private_scan/` (git-ignored, so your home stays private). Then:

```bash
python -m lekitten.tools.import_scan "sim/private_scan/<scan>.obj" --origin X Y   # X Y = a corner of the play area
python -m lekitten.tools.show_room --room living_room --snapshot
python -m lekitten.tools.reach_map --room living_room                             # where can the dot reach from each arm spot?
```

Then fill in the `living_room` entry in `config.yaml` (arm spots, camera, rug, couch) and add `--room living_room` to the commands above. My own results above came from my scanned living room.

Scans have gaps the simulator sees through (black in videos). For nicer videos only, render with a key-colour background and fill the gaps from the surrounding scan; see `lekitten/tools/fill_video_holes.py`. Training and evaluation never use this.

## The real arm: recording by hand

The sim taught me the loop; now I'm doing it for real. I move a second SO-101 (the **leader arm**) by hand, the real arm (the **follower**) copies it, and a web page records each play session as a LeRobot dataset: two camera views (one overhead, one on the arm) plus every joint angle, 25 times a second.

```bash
python -m lekitten.teleop          # opens the recorder at http://localhost:8765
```

What the recorder does:

- **Start, End, Redo, Free drive, Go to start**, with a big label showing the current mode. Space turns the laser on and off. A **Review** tab lets me watch, rate and drop episodes.
- **Lining up:** hold the leader roughly in the start pose and the follower comes to match it, instead of me having to line the leader up exactly.
- **Doesn't hit the furniture:** the shelf, window and camera clip around the arm are measured from photos and checked against the arm's 3D model before every move. Because the real arm sags a centimetre or two below where it's told to go, the recorder also watches where the arm *really* is and eases it back up. Moves that back away from an obstacle are always allowed, so the arm never gets stuck.
- **Camera brightness:** adjusts the cameras to the room's light between episodes, and reconnects them with one button if they freeze.
- **Laser hardware:** the laser sits on the gripper's jaw, so the jaw is locked shut in the motor's own memory. A USB relay switches the laser.

Recordings stay on my computer (and a private backup); they aren't in this repo.

## What's in the repo

| Folder / file | What it is |
|---|---|
| `lekitten/play.py` | The teacher: hand-written play rules |
| `lekitten/record.py` | Records the teacher as a LeRobot dataset |
| `lekitten/policy_play.py` | Runs a trained student, with the same safety rules |
| `lekitten/evaluate.py` | Teacher vs student on the same unseen cats |
| `lekitten/safety.py` | The safety rules (and `tests/` tries to break them) |
| `lekitten/aim.py`, `kinematics.py` | Works out the arm angles that put the dot on a given spot |
| `backends/sim/` | The simulated arm, cameras, laser and fake cat |
| `backends/real/` | The real arm, USB relay laser and webcam |
| `lekitten/teleop/` | The recorder for real demonstrations (web page, leader/follower, cameras) |
| `lekitten/workspace.py` | Keeps the real arm away from the shelf, window and camera clip |
| `lekitten/table_guard.py` | The same idea for the simulated desk |
| `hardware/` | 3D-printable parts (overhead camera clip) |
| `sim/scenes/sample_room.xml` | The public sample room |
| `config.yaml` | Every position and setting, used by both sim and real |
| `docs/real-robot.md` | The plan for moving to the real arm |
| `CLAUDE.md` | The project's rules (built with [Claude Code](https://claude.com/claude-code)) |

## Next

- Keep recording real demonstrations, then train the student on them and let the real arm play by itself.
- A 3D-printed laser head to replace the gripper (laser, relay and arm camera in one housing).
- Train a cat detector on real footage, so the real arm can see the cats.
- Correct for the fisheye camera lens.
- Give the student a better view of the cat (the 15-pixel problem) and see if it stops getting too close.

## Credits

- [LeRobot](https://github.com/huggingface/lerobot) (Hugging Face) for datasets, ACT and training; [MuJoCo](https://mujoco.org) for simulation.
- SO-101 model (`sim/models/so101/`): [The Robot Studio SO101 MJCF](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) from MuJoCo Menagerie, Apache License 2.0 (its LICENSE is kept alongside the model).
