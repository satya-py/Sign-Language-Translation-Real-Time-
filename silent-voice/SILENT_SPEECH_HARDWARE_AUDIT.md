# SignAI · Silent speech and EMG hardware audit

Byte Coders · HackWithAditya 2026 · Evidence for the Silent Voice module

**What the evidence supports.** A single-presenter prototype records synchronized webcam video and one analog input. It can classify a small vocabulary from mouth video, show automatic captions, and optionally suppress some captions using an A0 rest classifier. The strongest saved 20-phrase score was **62/63 including three rest trials**. The selected fusion weight gave **all** decision weight to video. On 15 held-out unrestricted sentences the best reported visual decoder produced **2 exact sentences and 51.40% word error**. The separate A0 text decoder had **100% word error**. No inspected path translates Indian Sign Language (ISL) and silent articulation together.

**Suggested README wording.** “We evaluated one-channel surface-signal recording alongside webcam lip reading in a single-presenter pilot. Our video classifier recognized 59 of 60 pre-segmented phrase trials across a 20-phrase vocabulary and all three rest trials. We also prototyped EMG-based rest detection and open-vocabulary captions. Continuous use, new speakers and unrestricted transcription remain experimental.”

### Evidence boundary

- Local Git baseline **8b40f41**, plus the working tree including untracked code, ignored data and local model assets. Git comparison establishes differences from this checkout, not individual authorship. The SignAI name, team, event, hardware purchase and single-presenter history are supplied context. Photos and screenshots are supporting observations only. No identifiable media, transcripts of private attempts, device IDs, credentials or absolute user paths are reproduced.
- **Measured** below means recomputed from saved arrays, manifests, prediction triples, matrices or timing logs. **Implemented** means an inspectable code path. **Reported** means provided by the team or earlier session history without an independently preserved trace. **UNKNOWN** means evidence is insufficient. No device opened, signal applied, training run, deployment or live retry during this audit. Only this report was created.
- Primary local evidence comprises seven sets of meta.json and manifest.jsonl, all referenced A0 and timestamp arrays, video container markers, all 447 packaged clip arrays, model metadata, saved decisions and notebook code. The team-supplied SilentVoice-results.zip contains 34 entries. Both candidates and both summaries match their local copies byte-for-byte. Individual predictions were used only for aggregate statistics. The final sections include generated tables and a source locator.

## 1. Origin and changes

The base is [thaimtl/Silent-Voice](https://github.com/thaimtl/Silent-Voice), with a vendored LipFlow stack, Auto-AVSR, ESPnet and a Gaddy-compatible EMG network. The original project's hardware diagrams describe its authors' implementation. They are not evidence of Byte Coders' bill of materials.

|Component|Original approach|Our implementation|Modification|Evidence|
|---|---|---|---|---|
|Electronics|Four EXG boards, A0–A3, separate references|One reported BioAmp, A0 only, one pair and reference|New sketch coexists with four-input firmware|HARDWARE.md, rig/uno/uno.ino and rig/uno_one_channel/uno_one_channel.ino, setup and loop|
|Serial|Four samples in nine bytes|One value per three-byte frame|Dynamic width, stop event and stall handling|rig/reader.py frames, rig/signal_check.py main|
|Capture|Prompted multi-channel rig|Single-column arrays and one-site metadata|Configurable width, separate session packages|recorder/record.py parse, Session, SerialEmg, build_a0_pilot.py, build_a0_20.py|
|Training prompts|Base sentence lists|Revised lists plus repeated five- and twenty-phrase cohorts and a separate multispeaker plan|New generators and exports|docs/recording/make_class_prompts.py main, multi_voice/prompts.py, multi_voice/plan.json|
|EMG sequence model|Gaddy baseline and upstream SVR-1 research stack|One-slot Gaddy experiments, SVR-1 compatibility changes only|Single-input mapping, keep masks, fitted head and partial adaptation|svr/preprocess.py rig_to_slots, svr/finetune.py session_gains and WearerData, svr/live.py frame_rms, svr/a0_pilot.py main|
|Visual text|LipFlow Auto-AVSR + optional language model|Local normalization adapter, Kaggle encoder adapter, CPU/GPU split|Reused visual weights, locally adapted layers|lipread/model.py cpu_tick_reader and load_face_adapter, lipread/pilot.py main, kaggle_voice/train.py prepare, lipread/continuous.py KaggleReader|
|Closed vocabulary|Upstream joint search is separate|New supervised visual and A0 heads, probability blending and rest check|Local experiment scripts and GUI|svr/phrase_pilot.py train, svr/phrases20.py, lipread/a0_gate.py Gate|
|Delivery|Original call, speech synthesis, dashboard and joint decoder|Local chat, optional overlay, separate camera-only Space|Bypasses upstream call services in these launchers. Their source remains|demo/launch.py, fusion/run.py, lipread/chat.py, lipread/conversation.py, browser-extension/, space_demo/|

No evidence of deleting the original four-channel architecture. Changed tracked files also include lipread/run.py, lipread/setup.sh, recorder/test_record.py and svr/train.py. Local additions are separate from upstream commits. Model training here means fitting new heads or adapting pretrained subsets. There is no evidence of training a large speech foundation model from scratch.

## 2. Hardware inventory and evidence

A = reported acquired or purchased, B = visible or supported by a recorded trace, C = software support, D = possible future work. A and B can overlap. “Tested” describes the chain where observable. No independent instrument calibration or verification of an individual component was supplied.

|Item and quantity|Manufacturer/model and A status|B connection and test evidence|Purpose, interface, software and limitation|
|---|---|---|---|
|Analog front end ×1|Upside Down Labs BioAmp EXG Pill per user. Revision, authenticity and purchase record UNKNOWN|Reported connected. One analog channel recorded. The full intervening board and connections cannot be traced in the photos|Differential acquisition and amplification, analog OUT intended for A0. No board-specific USB driver. Actual gain, supply, bandwidth, solder configuration and isolation UNKNOWN|
|Contact pads ×3 in pictured setup|Snap-style adhesive pads. Brand, gel chemistry, metal, lot and total consumed UNKNOWN. Physically present|Two under chin, one near ear in supplied images. Signal response and clipping varied|Intended IN+, IN− and REF. Skin contact and polarity cannot be established electrically from wire color|
|Leads and board jumpers|Three visible electrode leads, separate jumper count and supplier UNKNOWN. Present|Snap connectors, jumper wiring and USB cable visible. No continuity test|Provide signal and board connections. Motion, contact quality and cable strain are uncontrolled|
|Uno-class microcontroller ×1|Arduino Uno reported uploaded and shown. Exact manufacturer, revision, MCU and USB bridge UNKNOWN|USB connected in photo. Serial-origin A0 metadata and decoded streams support a functional path|analogRead(A0), micros, Serial. Arduino IDE reported. Board core, compiler and upload log UNKNOWN|
|ADC and timebase|One logical ADC input on Uno, no separate ADC evidenced|Stored raw values and timing model consistent with sketch|10-bit code range by metadata and frame design. Reference voltage, clock accuracy and actual analog resolution UNKNOWN|
|USB cable ×1 and serial interface|USB cable visible with Uno-style board connector. Supplier and host connector UNKNOWN|Windows COM sources in session metadata, live screenshot shows another COM assignment|pySerial, Windows virtual COM driver. Bridge and exact installed driver UNKNOWN. Port names can change|
|Webcam ×1 active per capture|Laptop webcam per team. OEM and optical model UNKNOWN|All sessions include video and timestamps|OpenCV camera input, OS video driver UNKNOWN. Face angle, other people, illumination and auto-exposure affect tracking|
|Host computers|Windows recording host and development host roles reported. Number of distinct machines and exact models UNKNOWN|Recorded sessions and local artifacts. Local nvidia-smi reports NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, driver 610.91|CPU capture and preprocessing, CUDA-capable encoder. No proof that the training GPU or recorder shared this configuration|
|Power|Battery-equipped laptop and USB path reported. Exact battery, supply and wiring UNKNOWN|Software checks and USB connection evident. Historic charger and accessory state UNKNOWN|psutil battery flags are partial safeguards. No verified galvanic isolation|

**C. Code support only.** rig/uno/uno.ino, recorder/record.py and rig/reader.py retain four channels by default. The launcher explicitly selects one. FakeEmg is synthetic. Additional cameras, four amplifiers, external ADCs, microphone speech input, Raspberry Pi deployment and a physical connection to any ISL hardware have no verified use here. A COM label alone cannot authenticate a sensor.

**D. Planned.** multi_voice/ is a recording plan. Extra physical channels were discussed as alternatives, with no verified acquisition or implementation commitment. No evidence that a second EXG unit or a different embedded host is required for the current demo.

Manufacturer references for context only: [BioAmp EXG Pill documentation](https://docs.upsidedownlabs.tech/bioamp-exg-pill.pdf#page=18) describes gel leads, reference and battery precautions. [Arduino Uno R3 hardware](https://docs.arduino.cc/hardware/uno-rev3/) is a reference design. The local board revision is unverified. No nominal amplifier gain, volts per count or other board-specific ratings are assigned to the recorded signals.

### Diagram 1 · Hardware

```mermaid
flowchart LR
  P[Three reported contact pads] --> B[One reported BioAmp EXG Pill]
  B -->|intended analog OUT| U[Uno A0 and ADC]
  U -->|USB serial| H[Windows recording host]
  W[Webcam] -->|OpenCV| H
  H --> D[Paired local files]
  H -. USB power path reported .-> U
```

## 3. Placement, acquisition and quality

**Anatomy.** The team photos show two adjacent pads across the underside of the chin in a hair-bearing region and a third behind or just below the ear. The team identified the latter as REF. HARDWARE.md describes upstream site 3 as about 3 cm behind the chin tip. The adaptation sets SITES=[3,2,6,1] and records only [3]. This constant is a software label, not a measurement. Side, center spacing, muscle selectivity, polarity, reference contact, repeatability between sessions and exact electrode coordinates are UNKNOWN. REF is a reference input, not a power lead. The signal may contain muscle-related activity, motion, contact changes and interference. Neither tongue position nor a specific muscle or physiological condition can be inferred from these files.

### Diagram 2 · Electrode roles and encoding

```mermaid
flowchart TD
  A[Under-chin pad A] --> F[Reported differential front end]
  B[Under-chin pad B] --> F
  R[Near-ear reference per presenter] --> F
  F --> I[One analog waveform at A0]
  I --> L[uno_one_channel.ino loop]
  L --> S[Counter byte and two payload bytes]
  S --> X[rig/reader.py frames]
  X --> Y[Raw uint16 column plus host time estimates]
```

- **Wire format.** setup starts 250000 baud. loop schedules with 1000 µs increments from micros, reads A0 and sends three bytes. Header = 0x80 OR counter modulo 128. The two payloads are v shifted right 5 and v AND 31. frames reconstructs high shifted left 5 OR low. Nominal 1000 frames/s, 3000 payload-plus-header bytes/s. No per-sample device timestamp, CRC or calibrated voltage conversion.
- **Integrity.** frames waits two seconds, clears buffered input, uses a 0.1 s serial timeout, discards misaligned bytes by high-bit framing and counts modulo-128 gaps. Three seconds without decoded frames raises a stall error. This cannot detect every corruption or losses of whole counter cycles. The parser checks high bits, without a complete five-bit payload range check.
- **Clock.** recorder/record.py EmgBuffer.push stores samples and arrival anchors. clock fits sample index to perf_counter over up to 60 s and refits the lowest residual quartile if possible. slice uses ceil/floor sample bounds with a default one-second wait. Default rolling history is 180 s. Fitted rates from (N−1)/(last−first) across all saved A0 arrays range **998.341–998.426 Hz**, median **998.381 Hz**. This is a host-derived estimate, not independent measurement of ADC frequency. Preprocessing assumes 1000 Hz.
- **Signal test.** rig/signal_check.py STEPS and main collect three 5 s rest periods alternating with 10 s each of PA, TA and a short phrase. Output raw and step arrays in NPZ. rig/signal_report.py segments skips the first 300 samples globally. window_levels computes standard deviation in nonoverlapping 250-sample windows. Median filtered rest floor 0.001, each cue's 90th percentile divided by rest, then median cue ratio. More than 1% at ≤2 or ≥1021 counts gives saturation. Otherwise below 1.5 gives no response, below 2 weak, else OK. Raw rest SD above 20 adds a hum warning to OK. This is not spectral measurement of mains interference.
- **Observed checks.** Earlier user screenshots showed 12.7% clipping, then a separate 0% clipped weak trial, then a 0.6% clipped trial with raw rest SD 77 and high-hum warning. The latter also showed a launcher failure. The root report prints verdicts and the launcher asks the operator to confirm. The archived 20-phrase recorder explains this failure. Its rig/signal_report.py main exits on raw rest SD >20 even when the displayed verdict starts with OK. It also requires finite single-column input, ≥42000 samples, three task segments, a finite score ≥2 and clipping ≤1%. The screenshot matches this branch. The exact running copy is unverified. No corresponding raw check NPZ in root logs. These screenshots do not establish which setup was used for every accepted clip.

## 4. Processing pipeline

Notation: N raw samples, T video frames at model rate, F EMG output frames, B batch, K classes including rest. Dimensions follow the code, with single clips usually B=1. Processing branches differ substantially.

|Operation and source|Input → output|Parameters, rationale and limits|
|---|---|---|
|recorder/record.py EmgBuffer.push, levels|N×1 → scalar level and clipping share per channel|Rolling filtered level over 150 ms, raw clipping over 500 ms for display. The saved EMG array remains raw|
|rig/filters.py design and EmgFilter.__call__|N×1 counts → N×1 float64|Fourth-order Butterworth high-pass 20 Hz, second-order notches 60/120/180 Hz Q=10, fs=1000. Stacked SOS, sosfilt_zi times first sample, causal sosfilt state. Removes slow baseline and targeted interference. No explicit low-pass band edge or measured local line frequency|
|svr/phrase_pilot.py envelope|N×1 → 1×1×N → 1×128|New filter per clip, first channel, float32, square, average pooling width 25 stride 10 (15-sample overlap, nominal 25/10 ms), square root, log1p. Length 1+floor((N−25)/10), then linear interpolation to 128 with align_corners false. This normalizes duration, losing absolute timing|
|svr/phrase_pilot.py train and lipread/phrase_model.py Pilot.score|B×1×128 or B×3072 → same|Subtract training mean and divide by training SD clamped to ≥0.001. EMG across examples and time, visual per feature across examples. Saves mu/std in head files. No augmentation evident in this fit|
|svr/preprocess.py causal_filter, rig_to_slots|N×1 → N×1 → N×8|Warm fresh filter with first min(N,1000) samples reversed, then forward through real clip. Place A0 in zero-based slot 2, zero seven unused inputs. Upstream four-input mapping [2,1,5,0]. Slot selection cannot synthesize missing signals|
|svr/preprocess.py resample_linear, emg_frame_count, frames_of, rig_unscaled|N×8 → 8F×8 float32|Linear interpolation at 689.06 Hz on nominal 1000 Hz timebase. M is resampled length at 516.79 Hz, F=1+floor((M−16)/6). Skip first eight resampled samples, retain 8F. Approx. 86.13 logits/s. No additional explicit anti-alias filter here|
|svr/a0_pilot.py main and svr/preprocess.py scale|8F×8 → 1×8F×8|Validation gain search 0.25, 1, 4, 16, 64 by length-normalized CTC cost. gain.json stores 4. Divide by 20 and soft-limit with 50 tanh(x/50) after gain|
|kaggle_voice/prepare.py main and train.py prepare.logits|8F×8 → 8F → 1×8F×8|Package only slot 2. Training multiplies by uniform 0.8–1.2 then puts 50 tanh(4x/1000) in slot 2. No measured eight-channel input|
|lipread/adapt.py crops, source.py ReplaySource, crop.py BlendTracker.detect, LiveCropper.push and align|Video frames → T×96×96 uint8|Replay uses timestamps, 25 fps target. MediaPipe FaceLandmarker VIDEO, one face, detection and tracking 0.5. Eye/nose/mouth anchors, smoothed affine alignment, grayscale 256×256 warp, mouth patch. Default lookahead 0, window_margin 12. Missing face can be held or zero-filled. Nonzero pixels are an imperfect tracking proxy|
|third_party/lipflow/lipflow/vsr.py LipReader.to_tensor and encode|T×96×96 → 1×1×T×88×88 → T×768|Center crop 4:92, divide by 255, subtract 0.421 and divide by 0.165. Temporal encoder embedding before text or pooled classifier|
|third_party/lipflow/lipflow/train_vsr.py _augment, _targets and clip_loss|T×96×96 → 1×T×88×88 and variable token sequence|Kaggle training only. Crop offsets 0–8, horizontal flip p=0.5, multiplicative brightness 0.85–1.15, offset ±0.06, two mean-filled time masks each 0 to min(10,T//5) frames. Uppercase letters, spaces and apostrophes, SentencePiece targets|
|svr/phrases20.py visual, svr/phrase_pilot.py visual|1×T×768 → 1×768×4 → 3072|Adaptive temporal averaging into four bins, flatten and cache. The head learns a phrase category, not a word-by-word transcription|

**Alternate paths.** The legacy svr/preprocess.py load_filtered_emg, notch_harmonics and highpass path uses neighboring clips, seven 60 Hz harmonics through 420 Hz Q=30, third-order 2 Hz high-pass and zero-phase filtering. It is distinct from the causal A0 experiments. SVR-1's robust_spread uses 1.4826 times median absolute deviation and rig_gain computes target/spread for retained slots. Neither the legacy filter nor SVR-1 calibration should be credited to the saved phrase CNN. A 60 Hz configuration does not directly cancel 50 Hz. Verify actual interference before changing filters or comparing runs.

### Diagram 3 · Signal preprocessing

```mermaid
flowchart TD
  A[Raw A0 counts] --> B[Fresh causal EmgFilter]
  B --> C[25 sample RMS and 10 sample hop]
  C --> D[log1p and linear resize to 128]
  D --> E[Training mean and SD]
  E --> F[Phrase CNN or REST probability]
  A --> G[Reverse warmup then causal filtering]
  G --> H[Map into slot 2 of eight]
  H --> I[Linear resampling and 8F trim]
  I --> J[Gain and tanh scaling]
  J --> K[Gaddy character CTC experiment]
```

## 5. Dataset and collection

**Counted data.** recordings/{collection}/session_XX/ contains manifest.jsonl, meta.json and per-ID .mp4, _video_ts.npy, _emg.npy and _emg_ts.npy. The host writes prompted text, cue, set, pace, effort, expression, mouth, voiced flag, file references, bounds, counts, source, warnings and style metadata through recorder/record.py Session.start, stop and save_manifest. The operator controls a clip with Space around one prompted attempt, can redo and resume, and follows rest cues. Labels are the intended prompt. There is no independent transcript adjudication or audio ground truth.

Private ZIP, group and split counts {'one_channel train': 67, 'one_channel test': 15, 'one_channel dev': 15, 'a0_phrases20 train': 160, 'a0_phrases20 dev': 80, 'a0_phrases20 test': 60, 'a0_pilot train': 30, 'a0_pilot dev': 10, 'a0_pilot test': 10}
Unique packaged texts 117

|Collection/session|Rows|Distinct nonempty prompts|Rest|Seconds|A0 samples|Video frames|Mean fps field|Raw counts min–max|Rail %|Warnings (rows)|Drop fields max EMG/video|Largest edge offset ms|Largest video gap ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|a0_phrases20/session_01|168|20|8|540.27|539396|16213|30.01|222–814|0.0|0|0/0|47.3|52.2|
|a0_phrases20/session_02|84|20|4|232.47|232080|6975|30.01|385–664|0.0|0|0/0|43.1|52.9|
|a0_phrases20/session_03|63|20|3|165.1|164822|4951|29.99|180–713|0.0|0|0/0|46.3|50.3|
|a0_pilot/session_01|36|5|6|114.96|114776|3453|30.05|241–725|0.0|0|0/0|45.1|50.6|
|a0_pilot/session_02|12|5|2|37.95|37892|1139|30.01|407–595|0.0|0|0/0|42.3|51.1|
|a0_pilot/session_03|12|5|2|36.46|36400|1095|30.03|396–620|0.0|0|0/0|29.8|51.0|
|one_channel/session_01|100|97|3|445.13|444429|13365|30.03|306–874|0.0|0|0/0|48.3|57.1|

Overall 475 rows, 475 distinct signal hashes, 1569795 samples, 47191 frames, 1572.339 seconds. Observed example dtypes for signal and timestamps uint16 float64 float64
One speaker tag, all 475 rows flagged unvoiced and site 3.
IDs matching private index 447
Packaged uint8 mouth frames range 29 454 float32 A0 lengths 784 12472


- **P01** is the one reported presenter. A single reused metadata tag is consistent with this history, not identity verification. Seven folders across three protocols need not mean seven separate days or electrode reapplications. Combined duration 26 min 12.339 s, range 1.167–18.154 s per clip. There are 447 prompted clips and 28 rest clips. All 475 A0 array byte hashes were distinct. The 117 unique packaged strings include overlap across phrase cohorts.
- **Audit checks.** Every row had a nonempty video, finite N×1 signal matching the sample count and strictly increasing EMG and video timestamps matching recorded lengths. The MP4 byte scan found one standard video handler and no standard audio handler per file. This is a container check, not a full decoding test. No microphone track was identified. The flag voiced=false is assigned in software. Compliance, audible speech in the room, muscle source and jaw/tongue isolation are UNKNOWN.
- **Table definitions.** Percent at either rail threshold ≤2 or ≥1021, cumulative drop field maxima, largest absolute first/last timestamp difference between the two streams, and largest adjacent video timestamp gap. Zero flags do not rule out motion artifact, poor contact, sensor drift, temporal offset or non-speech activity. Time differences do not measure end-to-end latency.
- **Capture settings.** All seven meta.json records show version 3, one A0 channel, serial source, 640×480 unmirrored and 30 fps requested. one_channel reports MJPG and x264. The repeated phrase sets report YUY2 and mp4v. Separate COM assignments should not be hard-coded. Original raw files contain full faces, not just mouth crops.
- **General session.** 100 of 260 listed items are present. Set C contains 97 prompts, set B three rest cues. 69 natural, 22 fast, six slow attempts. lipread/pilot.py split groups by removal of two stock prefixes and selects singleton keys with seed 43, first 15 dev, next 15 test, remainder 67 train. 97 cached crops in tmp/pilot01. Test data are within the same session. docs/recording/session1.txt, session2.txt and session3_test.txt have 250/250/100 lines, not observed sample counts.
- **Five phrases.** 6 categories including rest, 6/2/2 repetitions per category across train/dev/test. 36/12/12 clips. Session 3 prompts marked demo pace. **Twenty phrases.** 21 categories including rest, 8/4/3 repetitions each, 168/84/63 clips. Natural pace. The packaged recorder uses blocks of 20+rest, shuffling with 9020+session and avoiding identical boundary prompts. Same vocabulary crosses sessions by design. See exact indices in §10. All 315 pooled feature rows are in checkpoints/phrases20/features.pt, shape 315×3072.
- **Data checks.** Session.stop warns for <95% expected A0 length, >50% pinned, SD <0.5, short video below max(5,0.8 × duration × camera fps), writer errors and drops. svr/phrase_pilot.py read and svr/phrases20.py read check shape and counts, ≥500 samples, monotonic clocks, SD ≥0.1, rail fraction ≤1%, edge offsets ≤0.25 s, minimum 10 and 15 video timestamps respectively. Pilot rejects warnings. Visual builders require ≥90% nonzero frames when processing crops. See scripts for cache reuse. Do not equate structural checks with speech quality.
- **Kaggle.** kaggle_voice/prepare.py main excludes empty prompts and checks normalized overlap against reserved general dev/test strings. SilentVoice-private-data.zip has voice_index.json plus 447 NPZs with mouth and a0. Every indexed ID and prompt matched its source. No exact lowercased general dev/test string matched a training text. Index totals 257 train, 105 dev, 85 test. **Only 15 general dev clips are actually used for epoch selection**, with 90 repeated-phrase dev clips left out of the notebook objective. Test groups are 15/60/10. No speaker holdout. No balancing sampler in the sequence training loop. Repeated phrases account for 190/257 training clips.
- **Future only.** multi_voice/plan.json contains nine planned blocks for three speakers, 53+131+131 each, 945 entries comprising 600 shared, 150 evaluation, 150 unique and 45 rest roles. multi_voice/convert.py partitions includes held-out speaker and new-text paths. The three-speaker recorder ZIP is tooling. No completed matching three-speaker collection was found.

### Diagram 4 · Data preparation

```mermaid
flowchart LR
  P[Prompt and operator markers] --> S[Session.stop]
  A[EmgBuffer.slice] --> S
  V[Camera and ClipWriter] --> S
  S --> M[Manifest and metadata]
  S --> X[MP4 and raw A0 with timestamps]
  M --> Q[Validation and split]
  X --> Q
  Q --> R[Repeated phrases including rest]
  Q --> T[Nonempty prompts]
  R --> U[Envelope and pooled visual features]
  T --> K[voice_index.json and paired NPZ clips]
```

## 6. Model architecture and training evidence

All learned local speech paths below use PyTorch. “Trainable” counts refer to the saved head or changed tensors. For large base checkpoints the appendix gives stored tensor elements including buffers. Excluding standard running means, variances and batch counters leaves approximately 250,383,410 visual, 53,742,649 LM and 54,117,926 Gaddy elements. These are checkpoint-derived counts, not a runtime count of unique trainable objects. Original pretraining optimizers, batches, schedules and training-set membership are UNKNOWN from these local artifacts.

|Model and source|Input, network and output|Training and state|
|---|---|---|
|Auto-AVSR via LipFlow LipReader, third_party/lipflow/models/vsr/model.json and model.pth|B×1×T×88×88, conv3d visual frontend with spatial residual processing, 12 Conformer layers, width 768, 12 heads, FF 3072. CTC logits B×T×5049. Six-layer attention decoder with FF 3072. Config dropout 0.1|Pretrained external model. Blank index 0, then lipflow/unigram5000_units.txt order, then EOS. CTC output weight verified 5049×768. Greedy collapses adjacent repeated IDs and removes blank|
|English LM and beam, LipReader.__init__, beam_search|Token prefixes → 5049 token scores. models/lm/model.json specifies **transformer**, 16 layers, unit 2048. Embedding weight 5049×128|Pretrained, no local LM fine-tuning evidence. Kaggle width 5, LM weight 0.3, CTC weight 0.1, attention contribution 0.9, personal=False. Config takes precedence over the older RNN docstring|
|Local visual adaptation, lipread/pilot.py main|As above, updates only encoder.encoders.0.norm* parameters, 10 tensors, 7,680 values|Clip batch 1, CTC, AdamW 0.0003, weight decay 0, gradient norm cap 1, seed 43, up to 20 epochs, patience 4 on dev WER, optional resume at 3. Files 1–10 exist. selected.txt and Camera Captions Tuned.bat use face_6.pth. No new text vocabulary|
|Gaddy EMG, svr/model.py EMGModel.forward|B×8F×8 → transpose, three residual Conv1d blocks (kernel 3, stride 2 then 1, projection skip), width 768, eightfold reduction, linear, six relative-position transformer layers (8 heads, FF 3072, default dropout 0.2, distance 100), w_out → B×F×38|External checkpoints/gaddy.pt via [Zenodo 7183877](https://zenodo.org/records/7183877). svr/text.py clean_text transliterates, removes punctuation and lowercases. IDs 0–25 a–z, 26–35 digits 0–9, 36 space, 37 CTC blank|
|Local Gaddy head experiment, svr/a0_pilot.py main and cost|Freeze base, cache F×768 features, train 768→38 head, 29,222 parameters|Batch 1, summed CTC divided by text length, AdamW 0.0002, norm cap 1, up to 30 epochs, patience 5 on tuple (dev CER, mean normalized cost). Seven epoch prediction sets saved. best_head.pt lacks epoch metadata. No reliable text decoding|
|Kaggle lip candidate, kaggle_voice/train.py prepare and run|Base visual model. Adapt encoder.embed and encoder.encoders.0 only, 39 tensors, 14,598,144 values|Loss (0.1 CTC + 0.9 attention)/target length, AdamW 0.00002. Best greedy dev WER epoch 7 of 8. checkpoints/kaggle_solo/lip_candidate.pt loaded in KaggleReader|
|Kaggle EMG candidate, same functions|Gaddy with conv_blocks.0, transformer.layers.5 and w_out trainable, 27 tensors, 9,067,814 values|Character CTC loss, AdamW 0.00005. Notebook cap 12, four dev epochs present, candidate epoch 1 tied baseline CER. checkpoints/kaggle_solo/emg_candidate.pt stored, inactive|
|Visual phrase heads, svr/phrase_pilot.py classifier and train|Frozen base encoder → 3072-vector → Linear(3072,K) → softmax. K=6 or 21|18,438 or 64,533 trainable parameters. Full-batch 36 or 168 clips, AdamW 0.0003. Best epochs 120 and 31, respectively|
|A0 phrase heads, same functions|B×1×128 → Conv1d 1→16 k7 pad3, ReLU, max pool 2 → B×16×64 → Conv1d 16→32 k5 pad2, ReLU, adaptive average to 8 → B×256, dropout 0.2, Linear(256,K)|4,262 or 8,117 trainable parameters. Full-batch 36 or 168 clips, AdamW 0.003, best epochs 22 and 19. The 21-class head also supplies the live rest probability. No separate binary classifier trained|

**Shared phrase procedure.** Seed 41, unweighted cross-entropy on logits, maximum 120 epochs per head, validation cross-entropy for saving and early stopping after 15 unimproved epochs. No saved train accuracy or full epoch traces. Paths checkpoints/phrase_pilot/{video,emg}.pt and checkpoints/phrases20/{video,emg}.pt store weights, mu, std, labels and epoch. Label maps and per-model metrics are in §10.

**Shared notebook procedure.** SilentVoice-GPU.ipynb writes the same training source as kaggle_voice/train.py (compared after trimming whitespace). It checks GPU availability, installs helpers, fetches verified assets, requests EMG then lip training, exports results. fetch, digest and kaggle_voice/hashes.json implement download and integrity checks. SilentVoice-offline-weights.zip contains VSR and LM configs/weights, tokenizer and Gaddy base. SilentVoice-training-code.zip is a code bundle. Seed 43, variable-length clips singly, accumulate four or final remainder, clip norm 1, pretrained networks in eval mode while gradients update selected tensors. Patience 3. Dev CER selects EMG, greedy dev WER selects visual. Candidates are partial state dictionaries requiring matching bases. Historical GPU SKU and package versions on Kaggle are UNKNOWN.

**Inherited SVR-1 boundary.** svr/svr1.py SVR1Config and SVR1.forward describe B×8F×8 with lengths and channel masks, defaults width 512, 12 blocks, 8 heads, FF 1376, dropout 0.1, optional rate, speaking, verification, articulatory and fixed-sentence paths. svr/finetune.py accepts consistent one- or four-column data, estimates session gains and saves retained channels and pin mapping. Default budget 96000 samples, 40 epochs, AdamW base LR 0.0001. svr/live.py LiveSVR1 supports [2] or the original keep set. These are code defaults. No corresponding successful local SVR-1 checkpoint, trained parameter count, active loss mix, evaluation or demo usage established. Gaddy weights are a different architecture. Inherited svr/augment.py, svr/train_svr1.py and fusion/search.py are not evidence that those training or fusion procedures ran on this dataset.

### Diagram 5 · Training and model architecture

```mermaid
flowchart TD
  M[Aligned mouth sequence] --> V[Pretrained visual encoder]
  V --> H[Temporal pooling and linear head]
  H --> P[6 or 21 labels]
  V --> T[Adapt selected layers for visual text]
  T --> C[CTC and attention plus optional LM]
  R[A0 recording] --> E[128-step envelope]
  E --> N[Two temporal convolutions and linear head]
  N --> P
  R --> G[One active slot in Gaddy input]
  G --> F[Residual CNN and transformer]
  F --> W[38-way character CTC experiment]
  P --> S[Dev loss selects heads and blend weight]
```

## 7. Runtime and inference

**Operating class.** The local program acquires continuously and produces near-real-time segment-level messages. It has no guaranteed deadline. Offline test accuracy applies to saved clips with explicit boundaries. The browser sends frames for server inference. A training run on GPU does not prove a deployed model runs on GPU.

|Entry point|Execution path and decision|
|---|---|
|Camera Captions.bat and Camera Captions Tuned.bat|lipread/chat.py main and lipread/run.py Runner. Tuned batch passes --cpu --no-final --no-emotion, 640×480, preview 8 Hz, 200 ms ticks and face_6.pth. These are requested settings|
|Phrase Chat.bat / Phrase Chat A0.bat, Conversation 20.bat / Conversation 20 A0.bat|lipread/phrase_chat.py camera and lipread/phrase_model.py Pilot.predict. Manual Space or toggle auto, ≥15 crops, ≥90% face visibility. segmenter uses 0.5 s preroll, 0.48 s quiet, 0.24 s minimum. message rejects REST and scores below 0.70. Model scores are softmax values, not calibrated correctness probabilities|
|Live Conversation.bat|lipread/conversation.py main with --continuous, CPU LiveModel path, optional personal adapter. lipread/continuous.py stream runs automatic segmentation. Weak greedy sequences with no peaks or mean peak probability below 0.55 are suppressed|
|Demo 20 Live.bat|--demo20 selects DemoReader. Base encoder plus trained video head. REST or top score below 0.85 suppressed. Default full image resized to 480×360 until user chooses a focus. No EMG text head in this decoder|
|Live Kaggle.bat / Live Kaggle A0.bat|--kaggle and optional --emg. KaggleReader uses local visual adapter. GPU encoder attempted on first decode when CUDA available, CPU beam search and LM. --cpu forces CPU. RuntimeError triggers CPU reload attempt. A0 is optional rest veto|
|Demo Browser.bat and SilentVoice-Space.zip|space_demo/index.html and server.py Presenter.process, Handler.do_POST. Camera-only DemoReader. Local server 127.0.0.1:7860, Docker binds 0.0.0.0:7860 with CPU torch. No Uno access on Space|

### Timing and decisions in lipread/continuous.py

1. run requests a 640×480 camera, uses perf_counter, Resampler(max_repeat=2) and LiveCropper. Normal focus region is 55% of image width, horizontally movable by click. Preview mirrored, approximately 75 ms minimum between display updates. Click selection is spatial, without identity recognition. Tracking may change with multiple faces.
2. lipread/endpoint.py lip_features maps landmarks 13/14 and 61/291 to gap, width and signed lift divided by eye distance. Activity.push median-filters three observations and takes the rolling range of each over 0.3 s. Score = min(1,(gap range + 0.5 width range + 0.5 lift range)/0.15). Missing face resets activity.
3. Segmenter.push uses 25 fps, start 0.25, still 0.12, 0.4 s pre-roll, 0.32 s minimum, quiet 0.76 s (0.52 s DemoReader), 5 s cap with 0.8 s carry when active. A >0.5 s frame gap resets segmentation. Demo end events trim five trailing frames. A cap can split a word or sentence.
4. speech_motion requires ≥15 crops and usable inner landmarks excluding three at either edge. On median-smoothed features, absolute two-frame changes weighted [1,0.5,0.5] must exceed 0.022 at least seven times spanning ≥10 indices, gap range >0.035 and total change >0.38. This heuristic cannot determine intent. It can miss short or subtle phrases and accept yawning or unrelated mouth motion.
5. If A0 is enabled, lipread/a0_gate.py Gate.toggle starts serial capture into 30 s EmgBuffer. Gate.poll checks battery and availability at 0.5 s intervals. Gate.check slices the same crop interval, waits up to 40 ms, requires both edge mismatches <80 ms and emg_valid (one channel, ≥500 samples, length/1000 within 0.15 s, SD ≥0.1, rail fraction ≤1%). Gate.rest runs the 21-way CNN. At rest probability ≥0.90 the segment is withheld. Invalid or unavailable input **allows camera-only decisions**. No continuous forced EMG agreement. The gate has no saved independent validation at this threshold.
6. stream uses one decoding worker and a pending final queue limited to four before dropping the oldest. It removes up to six matching overlap words. Optional drafts can change. KaggleReader.decode requires nonempty greedy text and compares greedy and beam word lists via difflib.SequenceMatcher. Ratio <0.4 rejects. Single words are limited to hello, yes, no, help, thanks, please, water, stop and okay. fragment suppresses all-filler outputs. Thus “open vocabulary” has output restrictions. No demonstrated physiological confidence, grammar guarantee or temporal majority vote.
7. View.poll and View.live_text display final text, time and history. Pausing, changing focus or input resets the active segment and invalidates queued work. Frontend processing, automatic boundaries, queue backlog, CPU decoding, memory pressure and network upload can all add delay.

### Diagram 6 · Inference decisions

```mermaid
flowchart TD
  S[Segment closes] --> M{Speech motion passes}
  M -->|No| D[Suppress]
  M -->|Yes| R{Valid A0 and REST at least 0.90}
  R -->|Yes| D
  R -->|No or unavailable| V{Selected visual mode}
  V --> P[20 phrases with score threshold]
  V --> K[Kaggle greedy and beam agreement]
  V --> G[CPU greedy peaks]
  P --> F{Accepted and meaningful}
  K --> F
  G --> F
  F -->|Yes| C[Commit caption]
  F -->|No| D
```

### Diagram 7 · Real-time hardware to output

```mermaid
flowchart LR
  U[Uno USB] --> A[Gate.read and EmgBuffer]
  W[Webcam] --> B[Resample and track face]
  B --> S[Activity and Segmenter]
  S --> Q[Crop time bounds]
  Q --> T[Optional Gate.check]
  A --> T
  T --> X[Visual inference worker if allowed]
  X --> E[Event queue]
  E --> H[View.poll and live_text]
```

## 8. Integration boundary

|Capability|Status|Evidence and scope|
|---|---|---|
|MediaPipe face tracking and lip reading|Functional prototype|lipread/crop.py BlendTracker.detect and LiveCropper, LipReader or DemoReader. Facial geometry and pixel patches. No hand recognition in this path|
|A0 and camera pairing|Implemented|Session.stop stores paired arrays. Gate.check uses clip timestamps at runtime. Separate model outputs|
|Late fusion|Experiment implemented|svr/phrase_pilot.py train evaluates five weights by dev negative log likelihood. Pilot.predict implements p=(1−w)video+w·EMG. w=0 in both saved reports. No learned joint embedding|
|Transcript reranking|Offline experiment|svr/a0_pilot.py main compares two visual strings by EMG CTC cost. Includes cyclic mismatch control in code. Control outputs not recovered|
|ISL, hand landmarks, fingerspelling and SignAI sentence engine|Separate or UNKNOWN|No verified ISL recognizer, gesture label importer, shared inference endpoint or SignAI consumer in these launch paths. The supplied word list and prompts do not establish ISL integration|
|Text generation|Partial|Phrase lookup or visual subword decoding. No verified joint sign-to-English sentence builder or text correction service in the demo|
|Browser overlay|Separate prototype|lipread/chat.py main can publish latest text via browser_captions.py CaptionFeed on loopback port 18792. Manifest V3 worker.js checks Meet and WhatsApp Web origins, injects overlay.js and fetches /caption. This is a local overlay. No evidence of remote participant delivery or automatic connection from Live Kaggle or DemoReader|
|Voice synthesis and calls|Upstream only in this evidence|Launch Silent Voice.bat targets demo/launch.py and venv-call. Upstream fusion/core.py Fusion and fusion/search.py JointSearch are separate. No verified synthesis, call, microphone or spoken output by this adaptation|
|Hugging Face|Packaged prototype|Space ZIP matches all 66 staged files. Browser requests video only, JPEG quality 0.82, 480×360, nominal 40 ms sampling. Sends batches once ≥6 frames available, up to 12 per request. One owner at a time and ~8 s timeout. Predictor assumes 25 fps without per-frame source timestamps. Local HTTP replay reported. Hosted build, URL, access controls and uptime UNKNOWN|

### Diagram 8 · SignAI integration boundary

```mermaid
flowchart LR
  W[Camera] --> F[Face landmarks and visual model]
  A[A0] --> R[Optional rest veto]
  R --> C[Local caption decision]
  F --> C
  C --> V[Silent Voice conversation UI]
  I[SignAI ISL or fingerspelling] -. No verified interface .-> Z[Potential shared application]
  V -. No verified connector .-> Z
  B[Separate browser camera] --> P[20-phrase Space]
```

### Diagram 9 · Implemented late fusion experiment

```mermaid
flowchart TD
  A[A0 envelope] --> E[CNN softmax]
  B[Mouth video] --> V[Linear head softmax]
  E --> D[Dev NLL over weights 0 to 1 step 0.25]
  V --> D
  D --> W[Both runs select EMG weight zero]
  W --> O[Video probabilities determine phrase]
  E -. Separate use of REST .-> G[Live caption veto]
```

## 9. Software and dependency inventory

Versions below come from the local venv-live interpreter and importlib.metadata. “Absent” means no distribution under that name in this environment. Presence does not imply execution. Capture software, desktop inference, Kaggle and the Space use separate environments.

Local venv-live Python 3.11.15 AMD64 Windows 10.0.26300 Torch CUDA build 13.0

|Distribution|Installed|Use or scope|
|---|---|---|
|torch|2.11.0+cu130|Model training and evaluation|
|torchvision|absent|Model training and evaluation|
|torchaudio|absent|Model training and evaluation|
|jiwer|4.0.0|Model training and evaluation|
|Unidecode|1.4.0|Model training and evaluation|
|sentencepiece|0.2.3|Model training and evaluation|
|transformers|5.26.0|Model training and evaluation|
|accelerate|1.16.0|Model training and evaluation|
|bitsandbytes|0.50.2|Model training and evaluation|
|tensorflow|absent|Model training and evaluation|
|scikit-learn|1.9.1|Model training and evaluation|
|numpy|2.4.6|Numerics and analysis|
|scipy|1.17.1|Numerics and analysis|
|pandas|absent|Numerics and analysis|
|matplotlib|3.11.2|Numerics and analysis|
|pyserial|3.5|Recorder and vision|
|psutil|7.2.2|Recorder and vision|
|opencv-python|5.0.0.93|Recorder and vision|
|opencv-contrib-python|5.1.0.95|Recorder and vision|
|opencv-python-headless|absent|Recorder and vision|
|mediapipe|1.1.0|Recorder and vision|
|Pillow|13.0.0|Recorder and vision|
|av|absent|Recorder and vision|
|imageio-ffmpeg|absent|Recorder and vision|
|sounddevice|0.5.6|Optional audio or inherited tools|
|soundfile|absent|Optional audio or inherited tools|
|pyaudio|absent|Optional audio or inherited tools|
|librosa|absent|Optional audio or inherited tools|
|onnxruntime|1.32.0|Optional audio or inherited tools|
|pyzmq|27.3.0|Messaging and serving tools|
|msgpack|1.2.4|Messaging and serving tools|
|requests|2.34.2|Messaging and serving tools|
|huggingface_hub|2.6.0|Messaging and serving tools|
|fastapi|absent|Messaging and serving tools|
|gradio|absent|Messaging and serving tools|
|flask|absent|Messaging and serving tools|
|websockets|absent|Messaging and serving tools|
|omegaconf|2.4.0|Compatibility or development|
|six|1.17.0|Compatibility or development|
|pytest|9.2.0|Compatibility or development|
|pip|absent|Compatibility or development|
|setuptools|78.1.0|Compatibility or development|
|gdown|6.5.2|Compatibility or development|

### Checkpoint evidence

|Path|Tensors counted|Elements|Selected epoch field|SHA-256 prefix|
|---|---:|---:|---|---|
|checkpoints/a0_session01/face_1.pth|10|7,680|-|907ac0c52dea2207|
|checkpoints/a0_session01/face_10.pth|10|7,680|-|43619881a2946a50|
|checkpoints/a0_session01/face_2.pth|10|7,680|-|ccc04ba3c312c46c|
|checkpoints/a0_session01/face_3.pth|10|7,680|-|0a68fde540c37acd|
|checkpoints/a0_session01/face_4.pth|10|7,680|-|45846bab0f2177bb|
|checkpoints/a0_session01/face_5.pth|10|7,680|-|ea0f59d9ebd74eb9|
|checkpoints/a0_session01/face_6.pth|10|7,680|-|5cca02d97d90db11|
|checkpoints/a0_session01/face_7.pth|10|7,680|-|bd907bfbcb20fdcd|
|checkpoints/a0_session01/face_8.pth|10|7,680|-|35f0dc82c7e203da|
|checkpoints/a0_session01/face_9.pth|10|7,680|-|ef9ff326442d8a59|
|checkpoints/gaddy.pt|145|54,131,759|-|d23a929583c4ba84|
|checkpoints/gaddy_a0/best_head.pt|2|29,222|-|741ec32b4f53c630|
|checkpoints/kaggle_solo/emg_candidate.pt|27|9,067,814|-|f567d0ee20e91dfe|
|checkpoints/kaggle_solo/lip_candidate.pt|39|14,598,144|-|bba5862a143f9627|
|checkpoints/phrase_pilot/emg.pt|6|4,262|22|4a4b2b9e9783278d|
|checkpoints/phrase_pilot/video.pt|2|18,438|120|33db90c9a2ddf422|
|checkpoints/phrases20/emg.pt|6|8,117|19|7b9c24173c105c64|
|checkpoints/phrases20/video.pt|2|64,533|31|11e67aa8bbdd8b33|
|third_party/lipflow/models/lm/model.pth|265|53,742,649|-|c75aa39020dec98f|
|third_party/lipflow/models/vsr/model.pth|767|250,411,474|-|e740cef369abeabd|

**How to read these tables.** The SHA-256 prefixes are 16 hex characters for matching local artifacts. For phrase files only weights are counted, excluding normalization statistics. For flat states the count includes all stored tensors, including possible running statistics. The feature cache is separate. No private recording fingerprints are published.

- **Vision and capture.** Local cv2 reports **5.1.0** despite two installed OpenCV distributions. Avoid assuming 5.0 solely from requirements-camera.txt. Tk 8.6 via tkinter and Pillow draw the desktop view. NumPy handles arrays, SciPy handles SOS filtering and pySerial talks to the Uno. psutil provides power state. recorder/record.py ffmpeg_cmd and pick_codec support multiple writers. Actual historical FFmpeg version and camera driver UNKNOWN.
- **Transfer packages.** All three recorder ZIP inventories contain python311.dll, NumPy 2.4.6, SciPy 1.17.1, OpenCV contrib 5.1.0.95, pySerial 3.5 and psutil 7.2.2. This is package evidence, not proof of the exact runtime used by every machine. rig/requirements.txt and recorder/requirements.txt are lower bounds. The archived 20-phrase reader lacks the current optional stop event. Its filters match the root. The archived pilot and multispeaker signal reports also enforce high-hum rejection.
- **Models.** ESPnet and LipFlow are vendored under third_party/lipflow/. See its LICENSE, NOTICE, scripts/download-models.sh, [visual weights](https://huggingface.co/Amanvir/LRS3_V_WER19.1), [LM weights](https://huggingface.co/Amanvir/lm_en_subword) and [face tracker asset](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Local vsr.py includes low_memory loading with mmap and assigned tensors. No external version tag for this patched copy is established. jiwer scores text, Unidecode normalizes Gaddy inputs and SentencePiece supplies visual targets. The notebook requests jiwer, Unidecode, sentencepiece, six and requests without exact historical version evidence.
- **Serving and tools.** space_demo/Dockerfile specifies Python 3.11-slim, torch 2.6.0 CPU, MediaPipe 0.10.21, NumPy 1.26.4 and opencv-contrib-python 4.11.0.86 with unpinned sentencepiece, six, msgpack and pyzmq. These are build specifications. It uses Python ThreadingHTTPServer and browser JavaScript, no Gradio requirement. The extension manifest version is 3, extension release 1.0.0. ZeroMQ and MessagePack support inherited bus paths. Local continuous UI uses threads and queues. VS Code, Windows shell and Arduino IDE were reported or visible, exact IDE, browser and USB driver builds UNKNOWN. Audio packages do not demonstrate recorded audio or voice synthesis.
- **Version caveats.** Windows 10.0.26300 is the interpreter-reported kernel version, not a verified consumer edition. NVIDIA information is from local nvidia-smi. The CUDA build string is a framework property. CUDA use during an earlier replay is supported by prior output, not independently profiled during this audit.

## 10. Experiments and results

**Counting rule.** Six primary fitted experiment families have local artifacts: five-phrase paired heads, twenty-phrase paired heads, local visual adaptation, local Gaddy head, Kaggle visual adaptation and Kaggle Gaddy adaptation. Counting each fitted phrase head separately yields eight model fits represented. Reranking, decoding comparisons, blend selection and automatic replays are additional analyses. Complete historical run count, failed runs, deleted artifacts and training losses are UNKNOWN. tmp/pilot_test_models is excluded from claims because the smoke path explicitly trains on synthetic data.

### Interpretation for the submission

|Question|Result|Scope|
|---|---|---|
|Which component supports the high phrase score?|Video 62/63, A0 15/63, blend 62/63|Session 3 of the 20-phrase set, including rest. No gain from EMG weighting|
|What happened without rest examples in that denominator?|Video 59/60, A0 12/60|Pre-segmented prompted attempts. This is not continuous chat accuracy|
|Did the candidate improve open text?|Original greedy 70.09% WER → adapted greedy 61.68%. Original beam 77.57% → adapted beam 51.40%|Same 15 general test sentences. Beam and adaptation together give 2/15 exact. Small, reused within-speaker test set|
|Did A0 transcribe text?|Adapted Kaggle EMG returned empty normalized text on 85/85 test attempts|15 general and 70 repeated-phrase trials. All three groups have 100% WER and CER. The inactive candidate cannot support an EMG speech claim|
|Did reranking help?|65.42% WER for selected local visual output versus 67.29% for A0 reranking|15 test sentences. Different local normalization paths merit caution. No demonstrated improvement|
|How well did automatic segmentation perform?|Earlier replay first 44/60 correct and 16 skipped. Revised replay 51/60 correct, 9 skipped, no wrong emitted phrases and 0/3 rest triggers|Reported prior console results, not newly scored. Timing and resizing were changed on the same examples. 85% coverage of intended trials, no independent validation of threshold or false alarms/hour|
|What was tested live?|Screenshots show camera-only and serial-connected statuses, both useful outputs and spurious captions|Qualitative only. Earlier CPU/GPU replay produced a correct sample and a separate CPU run misread it. Browser replay included two correct phrases and a silent rest. No controlled physical trial of final code established|

**Metrics.** Rows below use saved class decisions before runtime score thresholds. Confusion matrices are true class by predicted class, zero-based order shown. Macro precision, recall and F1 are arithmetic means across all classes including REST, with zero for undefined per-class scores. Rest FP counts rest predicted as any phrase. Speech-to-rest FN counts prompted clips classified as rest. Phrase-to-wrong-phrase errors are separate. Each fusion matrix was checked equal to the corresponding visual matrix and is represented by that matrix. Three negative trials cannot estimate a reliable field false-positive rate.


#### phrase_pilot / results.json

Index order from 0. Hello, Good morning, I need water, Please call my mother, Thank you, REST. EMG weight 0.

|Output|Correct|Non-rest correct|Rest FP|Speech to rest FN|Macro P|Macro R|Macro F1|
|---|---|---|---|---|---|---|---|
|emg|5/12 (41.67%)|3/10|0|1|0.233|0.417|0.295|
|video|12/12 (100.00%)|10/10|0|0|1.000|1.000|1.000|
|fusion|12/12 (100.00%)|10/10|0|0|1.000|1.000|1.000|

emg matrix

```
1 0 0 0 0 1
0 0 2 0 0 0
0 0 2 0 0 0
0 1 1 0 0 0
2 0 0 0 0 0
0 0 0 0 0 2
```

video matrix

```
2 0 0 0 0 0
0 2 0 0 0 0
0 0 2 0 0 0
0 0 0 2 0 0
0 0 0 0 2 0
0 0 0 0 0 2
```

#### phrases20 / results.json

Index order from 0. Call an ambulance, Good morning, Good night, Hello, How are you, I am tired, I cannot breathe, I feel sick, I have a fever, I have a headache, I need a doctor, I need help, I need medicine, I need the bathroom, I need water, I want to eat, I want to go home, Please call my mother, Please stay with me, Thank you, REST. EMG weight 0.

|Output|Correct|Non-rest correct|Rest FP|Speech to rest FN|Macro P|Macro R|Macro F1|
|---|---|---|---|---|---|---|---|
|emg|15/63 (23.81%)|12/60|0|1|0.188|0.238|0.188|
|video|62/63 (98.41%)|59/60|0|0|0.988|0.984|0.984|
|fusion|62/63 (98.41%)|59/60|0|0|0.988|0.984|0.984|

emg matrix

```
0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0
0 1 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 2 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 0 1 0
0 0 1 0 0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0
0 0 1 0 0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 1 0
0 0 2 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 0
0 0 0 0 0 0 1 0 0 1 0 0 0 0 1 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 0 2 0 0 0 0 0 0 0 0 0 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 0 0 0
0 1 1 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 1 0 0 0 0 0 0 1 0 0 0 0 0 0 1
0 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 1 0 0
0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 1 0
0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 2 0 0 0 0
0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 0 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3
```

video matrix

```
3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0
0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3
```

### Saved sequence evaluations

|Directory or run|Evaluation|N|WER %|CER %|Exact|
|---|---|---|---|---|---|
|a0_session01|dev_0|15|75.00|53.37|1|
|a0_session01|dev_1|15|70.54|48.31|1|
|a0_session01|dev_10|15|61.61|39.70|1|
|a0_session01|dev_2|15|66.07|45.69|1|
|a0_session01|dev_3|15|62.50|45.51|1|
|a0_session01|dev_4|15|61.61|43.63|1|
|a0_session01|dev_5|15|62.50|41.39|1|
|a0_session01|dev_6|15|59.82|39.33|1|
|a0_session01|dev_7|15|59.82|39.89|1|
|a0_session01|dev_8|15|61.61|41.01|1|
|a0_session01|dev_9|15|61.61|41.20|1|
|a0_session01|test_0|15|70.09|50.88|0|
|a0_session01|test_selected|15|65.42|46.76|0|
|gaddy_a0|dev_1|15|100.00|99.81|0|
|gaddy_a0|dev_2|15|100.00|99.81|0|
|gaddy_a0|dev_3|15|100.00|100.00|0|
|gaddy_a0|dev_4|15|100.00|100.00|0|
|gaddy_a0|dev_5|15|100.00|100.00|0|
|gaddy_a0|dev_6|15|100.00|100.00|0|
|gaddy_a0|dev_7|15|100.00|100.00|0|
|gaddy_a0|dev_original|15|100.00|100.00|0|
|gaddy_a0|dev_reranked|15|65.18|46.43|1|
|gaddy_a0|test_original|15|100.00|100.00|0|
|gaddy_a0|test_reranked|15|67.29|50.29|0|
|gaddy_a0|test_selected|15|100.00|100.00|0|
|emg|original_dev|15|100.00|100.00|0|
|emg|dev_1|15|100.00|100.00|0|
|emg|dev_2|15|100.00|100.00|0|
|emg|dev_3|15|100.00|100.00|0|
|emg|dev_4|15|100.00|100.00|0|
|emg|original_a0_phrases20|60|100.00|100.00|0|
|emg|original_a0_pilot|10|100.00|100.00|0|
|emg|original_one_channel|15|100.00|100.00|0|
|emg|adapted_a0_phrases20|60|100.00|100.00|0|
|emg|adapted_a0_pilot|10|100.00|100.00|0|
|emg|adapted_one_channel|15|100.00|100.00|0|
|lip|original_dev|15|75.00|53.93|1|
|lip|original_beam_dev|15|81.25|55.24|1|
|lip|dev_1|15|66.96|47.75|1|
|lip|dev_2|15|67.86|47.75|1|
|lip|dev_3|15|65.18|44.19|1|
|lip|dev_4|15|63.39|43.45|1|
|lip|dev_5|15|58.93|41.20|1|
|lip|dev_6|15|55.36|39.33|1|
|lip|dev_7|15|54.46|38.58|1|
|lip|dev_8|15|56.25|39.51|0|
|lip|original_a0_phrases20|60|59.90|48.66|5|
|lip|original_a0_pilot|10|87.50|56.78|1|
|lip|original_one_channel|15|70.09|50.69|0|
|lip|original_beam_one_channel|15|77.57|54.81|0|
|lip|adapted_beam_dev|15|56.25|34.27|2|
|lip|adapted_a0_phrases20|60|33.33|30.54|20|
|lip|adapted_a0_pilot|10|16.67|9.32|6|
|lip|adapted_one_channel|15|61.68|44.20|0|
|lip|adapted_beam_one_channel|15|51.40|37.72|2|

Kaggle best_epoch and better_than_base [('lip', 7, True), ('emg', 1, False)]


**Sequence table provenance.** Local dev and test rows use checkpoints/{directory}/{evaluation}.json. Kaggle rows use {run}_{evaluation}.json from SilentVoice-results.zip. Recomputed with jiwer on saved strings, including the saved case and punctuation conventions. All Kaggle WER, CER, N and exact counts agree with both archived summaries. WER and CER are edit distances divided by reference word and character totals. They are not classification accuracies. The selected Kaggle EMG epoch is the best of the attempted epochs even though it did not beat baseline. Repeated-phrase text tests measure sequence decoding, distinct from the specialized softmax classifier.

**Timing evidence.** logs/cpu-preview.jsonl has 17 records. Computed medians and empirical 95th percentiles in milliseconds follow. Exactly which input, hardware settings and decoder produced the log is UNKNOWN. Do not attribute this to the GPU demo or add fields that may overlap.

|Logged field|Median ms|P95 ms|
|---|---:|---:|
|mediapipe_ms|16.41|17.78|
|frontend_ms|222.81|266.23|
|conformer_ms|0.00|0.00|
|enc_ms|222.81|266.23|
|ctc_ms|5.35|5.87|
|total_ms|228.10|271.26|
|lag_ms|1125.60|2081.69|

Zero in a timing field may reflect instrumentation. logs/live-only.txt was empty. logs/replay.txt and logs/sample-test.txt do not establish a controlled local acceptance test. No verified capture-to-display or speech-end-to-display latency distribution, throughput guarantee, live EMG accuracy or sustained hosted latency. Session-level variation was tested in phrase experiments. Electrode reapplication, placement changes, camera distance, interference and different participants were not isolated as independent factors. No participant-independent result.

## 11. Safety, limitations and reproducibility

**Scope.** Experimental accessibility demonstration only. It is unsuitable for diagnosis, emergency signaling or decisions about medical symptoms. A phrase label states what a classifier selected. It does not establish the speaker's intent, health or need for assistance. Show captions for confirmation and provide a manual correction or alternative communication channel.

- **Electrical safety.** Follow the [manufacturer's safety instructions](https://docs.upsidedownlabs.tech/bioamp-exg-pill.pdf#page=18) and the project's battery-only warning. Require qualified review of the complete body-connected setup, isolation, power and all connections before future human use. No unknown wiring should be treated as safe based on a photograph. Exclude charger and mains-connected accessories. A software check cannot establish electrical isolation or rule out a second power path.
- **Software limitation.** recorder/record.py charger_plugged returns false on exception and can return false when battery data are missing. This is not affirmative proof of battery operation. Gate.toggle and Gate.poll take a more conservative fallback. Neither establishes safety retrospectively. Treat missing power evidence as a reason to use prerecorded data or camera only.
- **Contacts.** Exact skin-contact materials, adhesive sensitivity, pad condition, skin preparation and contact impedance are UNKNOWN. Hair, pad lifting, perspiration, movement and cable tension can change measurements. Follow the specific electrode instructions, hygiene and consent requirements. Do not infer adequate contact from a clean-looking graph.
- **Calibration and noise.** A short cue check compares activity to rest. No calibrated voltage, impedance, independent synchronization reference or measured signal-to-noise ratio was found. Repeatability across sessions is uncertain. No claim of direct tongue decoding. Head movements, lip repositioning, multiple faces, a pause or language-model completion can cause unexpected captions.
- **Privacy.** Full-face video, mouth crops, time series, annotations and trained personal artifacts are sensitive. Keep raw and processed datasets private, minimize retention and restrict access. Obtain participant permission for the specific recording, reuse, cloud training and presentation. A private filename does not establish access control. The Space sends frames off device when hosted. Its owner value is session coordination, not authentication. Do not expose the local server or publish sensitive inputs. See third_party/lipflow/NOTICE for the noncommercial research caution regarding pretrained assets.

### Reproduce offline without body-connected tests

1. Use a separate private copy of the working tree, including the untracked adapters, archived training code and model assets. Preserve source hashes and the original manifests. A clean checkout of the upstream commit alone will not reproduce the additions. Keep the four- and one-channel formats separate.
2. Validate every referenced file as in §5. Confirm the metadata schema and ID uniqueness. Use the saved split.json and phrase session numbers. Freeze the prompt mapping and evaluation set before selecting thresholds. Do not reconstruct test membership from folder order or filenames alone.
3. Reproduce the tables without training. For each results.json total the diagonal, sum each row and column and compute per-label precision and recall. For each sequence prediction triple use reference and hypothesis in saved order with jiwer.wer and jiwer.cer, counting exact string matches separately. For timing percentiles use the numeric logs only.
4. To replicate training later in an isolated copy, follow svr/phrase_pilot.py and svr/phrases20.py for full-batch fits. For general sentences run lipread/pilot.py before svr/a0_pilot.py so the split and visual candidates exist. Check local caches for stale or mismatched inputs. These scripts write outputs, and existing files can trigger a resume. They were not run during this audit.
5. For cloud replication, inspect kaggle_voice/prepare.py and build.py and the notebook. Only use consented private copies, a compatible GPU and verified base files. Keep logs of the actual environment, seed, epoch selection and per-example predictions. Verify held-out groups and include a frozen baseline with identical decoding settings.
6. For a fair live study, first replay consented continuous sequences containing silence, small non-speech mouth movements, off-list speech, head turns and known utterances. Compare identical video with gate off, valid paired A0 and invalid/mismatched A0. Record rejects, substitutions, missed onsets, duplicates, false alarms per idle minute, and time from last intended movement to display. Use new independent trials for claims about generalization.

## 12. Diagram index

|Diagram|Location|Boundary|
|---|---|---|
|1|§2|Hardware and host|
|2|§3|Electrode roles, acquisition and wire format|
|3|§4|Two EMG preprocessing pipelines|
|4|§5|Dataset creation and preparation|
|5|§6|Models and supervised training|
|6|§7|Inference and rejection|
|7|§7|Streaming hardware to chat|
|8|§8|SignAI interface gap|
|9|§8|Implemented probability blending experiment|

## 13. Compact inventory

|Category|Component|Exact version/model|Purpose|Status|Evidence|
|---|---|---|---|---|---|
|Sensor|BioAmp EXG Pill ×1|Upside Down Labs, revision UNKNOWN|One analog channel|Team-reported hardware|Photos, user history, meta.json|
|Electrodes|Two active and one reference|Snap pads, composition UNKNOWN|Skin contacts|Pictured, polarity unverified|Photos and site metadata|
|Acquisition|Uno-class board|Revision UNKNOWN, A0, 10-bit representation|Capture|Paired files verified|uno_one_channel.ino, rig/reader.py|
|Interface|USB serial|250000 baud, 3 bytes per sample|Transport|Implemented|frames, EmgBuffer|
|Camera|Laptop webcam|640×480, requested 30 fps|Silent video|Stored|Seven meta.json files|
|Host|Windows and NVIDIA|Kernel 10.0.26300, RTX 3050 Laptop 4096 MiB, 610.91|Desktop inference|Local inventory|platform and nvidia-smi|
|Software|Python, Tk, PyTorch|3.11.15, 8.6, 2.11.0+cu130|Training and UI|Installed|§9|
|Libraries|NumPy, SciPy, pySerial|2.4.6, 1.17.1, 3.5|Signal and serial|Installed and imported by paths|§9 and rig/|
|Vision|MediaPipe, cv2|1.1.0, 5.1.0 imported|Tracking and video|Installed|lipread/crop.py|
|Models|Visual heads and A0 CNNs|6 and 21 classes|Closed vocabulary|Fitted, selected blend uses video|Both results.json files|
|Models|Auto-AVSR and English LM|5049 outputs, visual candidate epoch 7|Open text|Experimental|Kaggle summaries and model configs|
|Models|Gaddy character CTC|38 outputs|EMG text|Failed text experiment|emg_summary.json|
|Data|One general and two repeated cohorts|100 + 60 + 315|Paired training and evaluation|475 clips, 447 prompted|§5|
|Tools|Kaggle notebook, Docker Space, extension|Python 3.11 image, extension 1.0.0|Training and presentation|Results archived, deployment UNKNOWN|SilentVoice-GPU.ipynb, space_demo/, browser-extension/|

## 14. Evidence still required

|UNKNOWN or insufficiently verified|How to establish it without overclaiming|
|---|---|
|Exact boards, MCU, USB bridge, ADC reference, amplifier settings, wiring, power, isolation and safety|Obtain redacted purchase/board records, revision-specific schematics, firmware build hash and qualified independent bench verification without a wearer|
|Pad materials, lead polarity, contact quality, exact anatomical positions and electrode changes|Obtain electrode packaging, approved placement protocol and anonymized session checklist. Keep participant images private|
|Actual sampling jitter, analog gain, filter response, interference, USB loss and camera offset|Use isolated non-human reference signals and timebase measurements. Archive serial counters, timestamps, preflight NPZs and instrument reports|
|Unique participants, consent, silent compliance, reapplications and recording conditions|Use anonymized participant/session registry, consent scope, observer checklist, accepted and rejected take counts|
|Exact training revisions, libraries, original pretraining provenance, permissions and historical compute|Archive source snapshots, environment locks, dataset/model cards, license evidence, notebook outputs and hardware logs|
|Run count, complete learning curves, reason for each skipped utterance and calibration quality|Keep immutable run logs, checkpoint selection records, probability traces and mismatch controls|
|Live benefit of EMG, independence of participants and robustness|Evaluate paired gate ablations on new trials and held-out participants. Report uncertainty, coverage and error rates separately|
|Latency and deployment|Collect synchronized end-to-end timings, hosting build evidence, private access controls and redacted browser tests|
|ISL, fingerspelling, combined captioning, TTS and call integration|Provide SignAI source revision, interface contracts and a consented end-to-end test demonstrating each claimed transfer|

### Source locator

Paths and definition starting lines from the inspected local snapshot. Methods named in the report live within the listed classes. Line numbers may change. Portable archives have their own variants.

|File|Top-level definitions and starting lines|
|---|---|
|rig/reader.py|frames L12|
|rig/filters.py|design L8, EmgFilter L14|
|rig/signal_report.py|window_levels L11, segments L16, main L21|
|rig/signal_check.py|say L17, find_port L28, run_for L35, main L44|
|recorder/record.py|assign_styles L79, load_items L105, EmgBuffer L125, SerialEmg L202, FakeEmg L222, find_port L245, Camera L254, ffmpeg_cmd L349, pick_codec L355, ClipWriter L377, Session L440, charger_plugged L578, put L587, draw L592, list_cameras L667, parse L676, main L706|
|lipread/pilot.py|split L20, main L31|
|lipread/adapt.py|norm L38, sentence_clips L43, split L52, crops L61, score L85, save L100, main L107|
|lipread/crop.py|LiveFaceObs L40, head_pose L50, BlendTracker L57, align L96, LiveCropper L115|
|lipread/endpoint.py|frames L50, lip_features L55, Activity L69, Segment L94, Segmenter L108|
|lipread/model.py|Reading L27, FrontendCache L42, load_face_adapter L59, cpu_tick_reader L73, LiveModel L100, bench_encoder L199|
|lipread/run.py|TickStat L71, End L91, due_after L96, Runner L103, rebased L199, shifted L208, size_arg L214, fit L225, crop_thread L235, TooManyFailures L296, drain L300, serve L313, summary L365, positive L380, parse_args L387, make_source L428, main L438|
|lipread/source.py|Resampler L52, ts_name L83, load_ts L88, find_ts L103, _manifest_rows L113, resolve_recording L134, ReplaySource L164, session_clips L248, SessionSource L260, _v4l2_dev L303, v4l2_fps L307, v4l2_controls L330, lock_controls L347, keep_every L373, resampled L378, CameraSource L384, interval_stats L576, probe L585, main L605|
|lipread/phrase_model.py|segmenter L22, emg_valid L26, top L32, Pilot L36, message L73, replay L78|
|lipread/phrase_chat.py|camera L18, show L174|
|lipread/continuous.py|DemoReader L8, KaggleReader L45, speech_motion L97, fragment L112, focus_bounds L118, stream L125, run L257|
|lipread/conversation.py|label L21, button L26, View L33, main L303|
|lipread/a0_gate.py|Gate L10|
|lipread/chat.py|main L13|
|lipread/browser_captions.py|CaptionFeed L7|
|svr/phrase_pilot.py|envelope L17, read L25, visual L47, classifier L69, train L77|
|svr/phrases20.py|read L17, visual L39|
|svr/a0_pilot.py|cost L21, main L27|
|svr/model.py|ResBlock L22, RelativePositionBias L42, MultiHeadAttention L71, TransformerLayer L97, TransformerStack L115, EMGModel L126, load_gaddy_checkpoint L149|
|svr/svr1.py|SVR1Config L40, FrameNorm L59, ResBlock L68, RMSNorm L84, rope L95, Attention L106, Block L136, RateEstimator L163, Verifier L183, SVR1 L213, ctc_fits L321, candidate_tensors L334, score_texts L353, build L359, config_of L364, load L369|
|svr/finetune.py|filled_share L64, usable_record L70, session_gains L78, WearerData L86, effort_refs L123, pace_refs L142, calibration_minute L157, make_splits L168, camera_nbest L179, WearerNegatives L186, GaddyWrap L204, load_init L219, build_model L224, gaddy_losses L236, forward_all L255, phrase_scores L271, dev_wer L279, evaluate L287, parse_args L356, loss_args L390, main L397|
|svr/live.py|frame_rms L40, LiveSVR1 L48, disputed_fast L252|
|svr/preprocess.py|notch_harmonics L56, highpass L63, causal_filter L68, robust_spread L78, resample_linear L84, resampled_length L90, load_filtered_emg L94, audio_frame_count L111, emg_frame_count L122, scale L127, unscale L132, frames_of L137, prepare_emg L147, n_frames_of L156, load_unscaled L163, apply_gain L169, load_utterance L177, rig_to_slots L195, rig_unscaled L204, rig_gain L209|
|svr/train.py|combine_fixed_length L58, learning_rate L66, epoch_batches L72, _erbium_child L76, start_resource_monitor L87, flops_per_window L97, evaluate L116, atomic_save L134, save_checkpoint L140, load_checkpoint L150, log_line L161, parse_args L167, main L196|
|kaggle_voice/train.py|digest L15, mounted L22, fetch L41, dataset L67, norm L80, sample L84, prepare L88, run L123|
|kaggle_voice/prepare.py|norm L9, main L12|
|multi_voice/convert.py|partitions L8, check L27, main L46|
|multi_voice/export.py|Top-level export script|
|space_demo/server.py|Presenter L19, Handler L73|
|third_party/lipflow/lipflow/vsr.py|pick_encoder_device L33, LipReader L43|
|third_party/lipflow/lipflow/train_vsr.py|_augment L27, _targets L43, clip_loss L53, trainable L73, finetune L92, save L133|
|fusion/core.py|Utterance L71, Sentence L90, Fusion L119|
|fusion/search.py|norm_words L57, Pieces L61, CamReading L104, ctc_loglik L138, viterbi_word_ends L172, Gate L209, gate_features L239, visemes L269, lip_similarity L282, load_script L296, Cand L307, JointSearch L321, fix_infeasible L576, softmax L590, word_posteriors L596|
