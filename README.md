# FMCW Radar Simulator

**Main question: given a radar's parameters, can it see a drone?**

Open the app and it starts on exactly that: one consumer quadcopter (Mavic class,
rotors at ~110 rev/s) flying toward and away from a 77 GHz radar, 12 m up, between 70 m
and 25 m. The table under the plots answers every frame: **Detected ✔ / ✘**, the drone's
distance, speed and predicted signal strength, and, when it is missed, **why**: beyond the
maximum range, outside the field of view, too fast (its speed wraps), too slow (removed
with the static clutter), too weak, or **unknown** when the cause is not clear (a
borderline signal, or a strong echo that faded for a moment).

To try another radar, change its parameters in the **Radar** box (the *Datasheet* tab
takes shop-style specs, or load an example radar) and watch the banner. The micro-Doppler
spectrogram follows the drone, so its rotor blades are visible too.

Everything else (other targets, the ground, weather, radar hardware, comparing radars,
and comparing with real recordings) is described below.

An interactive FMCW (frequency-modulated continuous-wave) radar simulator. Describe
a radar the way a shop or datasheet does, put cars, people, drones, birds and
helicopters in a 3-D scene, and watch the full processing chain in real time,
including a **micro-Doppler spectrogram**. Then answer the practical question:
**is a cheap radar good enough for my use, or do I need a better one?**

## Run

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Tests: `.venv\Scripts\python.exe -m pytest tests`

## Describing a radar

The **Radar** box has two tabs.

**Datasheet (shop specs).** Enter the numbers a product page lists:

| Datasheet field | Typical wording on a product page |
|---|---|
| Frequency band | "24 GHz", "60 GHz mmWave", "77 GHz" |
| Detection range … for a target of X dBsm | "detects a person up to 8 m", "cars up to 150 m" (person ≈ 0 dBsm, car ≈ 10, small drone ≈ −15, bird ≈ −20) |
| Range resolution | "range resolution 0.75 m" |
| Max speed / speed resolution | "±100 km/h" (divide by 3.6 for m/s) |
| Field of view, horizontal / vertical | "FOV 120° × 30°" |
| Antennas | "2T4R" means 2 Tx × 4 Rx |
| Update rate | "frame rate 20 Hz" |
| Price | used for the comparison only |

The simulator converts these into internal FMCW settings: bandwidth, chirp
duration, samples, chirps and channels. It also calibrates the transmit power so
the reference target is detected 90 % of the time at the stated range (false-alarm
rate 10⁻⁶, fluctuating target: the usual industry definition). If the specs
can't all be met at once, for example a fine speed resolution at a fast update
rate, an orange note explains the compromise. Use **Load an example radar…** to
start from a typical product class: a budget 24 GHz motion sensor, a mid-range
60 GHz sensor, a 77 GHz automotive corner radar, a 77 GHz long-range radar, or a
professional drone-detection radar. These are illustrative values, not specific
products.

**Engineering (FMCW).** The internal settings, for when you want to tune them
directly.

Below the tabs, **What this radar can do** lists its detection range for a car, a
person, a drone and a bird, plus its resolutions and limits.

## "Will it work for me?": comparing radars

1. Build the scene you care about in **Targets**, or pick one from **Scenario ▾**.
2. Open the **Will it work for me?** tab. Every candidate radar becomes a column.
   For every target in your scene, each column shows a verdict and these checks:
   - **Detected:** how much of the time the target is detectable, following its motion over the time span you choose.
   - **Detection range for its size:** compared with how far away the target actually goes.
   - **Inside field of view:** horizontally and vertically. A car radar with a 10° vertical beam can't see a drone at 40 m altitude.
   - **Speed measured correctly:** whether the target's speed is below the radar's max speed.
   - **Moving parts visible (bird vs drone):** whether the speed resolution is fine enough to see wings, rotors or limbs, and whether fast blades alias.
   - **Separated from other targets:** whether two targets sit in the same range *and* angle cell, so the radar can't tell them apart.
3. Click a column to read *why* the radar got its score.
4. Add your own candidates with **Add this radar to the comparison ➜** on the
   Datasheet tab. Use **Load selected radar into the simulator** to watch one live.

## Targets

All targets live in 3-D. Altitude matters: the radar measures **slant range**, and
the vertical field of view can miss high targets.

| Type | What makes its signature (micro-Doppler) |
|---|---|
| Point reflector | none, just bulk Doppler |
| Car | body, plus wheel-rim points whose speed ranges from 0 to 2v |
| Pedestrian | 14 body segments (head, chest, abdomen, pelvis, upper arms, forearms, thighs, shanks, feet) shaped as ellipsoids, each echoing with the ellipsoid radar-cross-section formula for the angle the radar sees it from. Feet stay planted during stance and swing forward in swing; knees and hips follow by inverse kinematics; arms swing opposite the legs. Body proportions from Winter's anthropometric tables; stride length grows with speed. The older 8-point person is still available (`body_model="points"`) |
| Quadcopter drone | body plus 4 rotors × 2 blades at ~100 rev/s (0.12 m blades, 75 m/s tips). Each rotor runs at a slightly different, wandering speed |
| Fixed-wing drone | body and wings, plus a pusher propeller spinning in the vertical plane |
| Helicopter | 5 m main-rotor blades (very fast tips, strong blade "flashes") plus a tail rotor |
| Bird | body plus two flapping wings (2–10 Hz) with **flap-and-glide** cycles. The flapping stops while gliding, unlike a drone's rotors |
| Flock of birds | 5 birds in formation, each with its own flap rate and phase |
| Wind turbine | tower and nacelle at hub height, 3 long blades turning in the vertical plane |

Rotor blades are straight line segments: they **flash** when they lie across the
beam, like real blades. Every target's echo also **flickers** as its viewing angle
changes (Swerling 1 for drones, birds, people and aircraft; Swerling 3 for cars and
turbines; a point reflector stays steady). Choose this per target with **Echo
fluctuation**.

Motions are static/hovering, linear, back-and-forth (patrol) and circular (orbit).
Heading 0° means moving away from the radar, and 90° means moving to the right.
Click in the scene to move the selected target; its motion restarts from that
point. Click a target to select it.

## What you see (Live simulation tab)

| Panel | What it shows |
|---|---|
| **Scene (top view)** | Radar at the origin looking along +y, beam edges, range rings, targets (with altitude labels), 1 s velocity vectors and trails, CFAR detections (cyan ×), and the spectrogram range gate. |
| **Range-Doppler map** | Range FFT and Doppler FFT, summed over channels, with CFAR detections and true positions (circles). |
| **Range-azimuth map** | A Bartlett beamformer over the antenna array, drawn as a bird's-eye image. |
| **Micro-Doppler spectrogram** | STFT of the slow-time signal in a range gate that follows the selected target. The dashed line is its true bulk radial velocity. |
| **Range-time / Range profile / IF signal** | Range profile over time, a single range profile, and the raw beat signal. |
| **SNR budget** | Radar-equation SNR vs range for each target, and the CFAR threshold. |
| **Table** | Ground truth per target: slant range, radial velocity, azimuth, elevation, position, predicted SNR, and whether it was detected. Orange means outside the beam or above the max speed. |

All maps are in **dB above the thermal noise floor**.

## Real vs simulated (recordings tab)

The third main tab compares a **real radar recording** with the simulator, the way
people compare photos from different phones:

1. **Open recording…** loads an Ancortek `.dat` file. The University of Glasgow
   "Radar signatures of human activities" dataset (CC BY 4.0, DOI
   10.5525/gla.researchdata.848) has walking files named `1P<person>A01R<n>.dat`;
   put them in `data/glasgow/walking` (git-ignored).
2. The simulator measures where and how fast the person walks, simulates the same walk
   on the same radar (5.8 GHz, 400 MHz, 1 ms chirps), and runs both through identical
   processing.
3. Choose a view:
   * **Side by side:** zoom and pan are linked.
   * **Swipe:** drag the white line to wipe between real (left) and simulated (right).
   * **Difference:** simulated minus real; red means the simulation is too strong there,
     blue means it is too weak.
4. The table compares body speed, fastest limbs, step rate and Doppler spread. The plot
   overlays the average Doppler profiles.

**Simulated limb echo** sets how strongly arms and legs echo. 0.03 fits the six Glasgow
recordings at 5.8 GHz best (limbs are only ~2 wavelengths wide there). Every person in
the simulator has the same "Limb echo strength" setting (default 1.0).

From the command line: `.venv\Scripts\python.exe tools\compare_glasgow.py data\glasgow\walking\*.dat`
prints the same numbers for many files and saves side-by-side images.

## wav2vec2 representation (optional, on demand)

The **Analyse with wav2vec2…** button (in *Spectrogram & display*) runs
`facebook/wav2vec2-base` on the last few seconds of the spectrogram's input signal and
opens a window showing what the model "sees". It runs only when pressed, in the
background, so the live simulation is not slowed down.

It needs two extra packages (CPU-only torch, plus transformers). The first run also
downloads the model (~360 MB):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

The model expects real 16 kHz audio, so the complex slow-time signal is converted
first:

1. Upsample it 2×.
2. Shift it so every Doppler frequency is positive.
3. Take the real part.

Doppler becomes pitch: approaching targets sound lower, receding targets higher, and
0 m/s sits at 4 kHz. The window shows:

* the analysed signal's spectrogram,
* the main patterns in the features as colours over time,
* all 768 features as a heatmap,
* a self-similarity matrix, where repeating patterns such as rotor flashes or
  wingbeats show up as stripes.

A slider picks one of the model's 12 layers. The kept signal restarts whenever the
spectrogram's range gate moves to another target.

## Radar model

- Complex (I/Q) dechirped FMCW signal for a uniform linear receive array with λ/2
  spacing (Tx × Rx virtual channels). The array measures the angle off its own
  axis but not elevation, so detections are placed at their slant range.
- The slow-time phase 4πR/λ is evaluated exactly for every chirp and every
  scatterer, which produces the Doppler and micro-Doppler. The beat frequency and
  angle are taken at mid-frame, so range migration within a frame is ignored.
- Each scatterer's windowed beat tone is written straight into the range spectrum
  using the exact DFT of a Hann-windowed tone (±12 bins). A test checks this
  against a full FFT. It's what keeps large radars fast enough to run live.
- Amplitudes come from the radar range equation with a Gaussian beam in azimuth
  and elevation. Noise is kT₀·F·Fs. Targets beyond max range are removed, as an IF
  anti-alias filter would do.
- Air absorption (oxygen and water vapour, ITU-R P.676 values: 15 dB/km at 60 GHz)
  and optional rain (ITU-R P.838) are applied two-way.
- Processing: range FFT → optional static clutter removal (MTI) → Doppler FFT →
  2-D CA-CFAR → per-detection angle estimate. The CFAR threshold comes from the
  false-alarm rate you pick (default 10⁻⁶) and the number of channels averaged.
- RCS fluctuation is a smooth random function of the viewing angle, decorrelating
  every λ / (2 × target size). A still target therefore has a steady echo, and a
  moving or wobbling one flickers.
- The spectrogram uses real frame timing: only the chirp bursts at the start of each
  frame, with the STFT inside one burst. Untick **Real frame timing** for an idealised
  radar that chirps continuously.

- The radar is mounted at a height above flat ground (default 1 m). The ground reflects
  (two-ray multipath with Fresnel reflection and roughness: asphalt, grass, dry soil,
  water). Every patch of ground echoes a little (constant-gamma clutter), and bushes and
  trees move in the wind (Billingsley model).
- The receiver behaves like a low-cost chip: IF high-pass filter, Tx→Rx leakage, DC
  offset (removed by standard DC removal), I/Q imbalance (mirror ghosts about 32 dB
  down), oscillator phase noise (skirts around big far reflectors) and a 12-bit ADC that
  clips.
- **Targets ▸ Add ▸ Real-world objects** offers trucks, cyclists, runners, consumer and
  large drones, pigeons, crows, seagulls, starlings and a calibration corner reflector,
  with typical published values.
- `radar_sim/validation.py` runs real recordings (Ancortek `.dat` files, as in the
  University of Glasgow human-activity dataset) and the simulator through the same
  micro-Doppler processing, and compares the signatures.

Every effect has a switch in the **Simulation** and **Installation & ground** panels, so
you can see what each one changes. For the math, explained from zero, see `docs/math_for_beginners.md`.

## Things to try

- Load **Scenario ▸ Bird vs quadcopter**. They fly side by side at the same speed,
  and only the spectrogram tells them apart: the bird's flapping stops while it
  glides, and the drone's rotor energy never stops.
- Compare the radars on the **Airspace** scenario. Car radars fail on aerial
  targets because of their narrow vertical field of view, not their range.
- Load the professional radar. In the comparison it can't separate the bird and
  the quadcopter flying side by side: angle resolution is about 14° with 8 channels.
- Turn on **MTI**. Clutter disappears, but so do static and very slow targets.
- Set a car's speed above the radar's max speed and watch it wrap around in Doppler.
