# Silent Voice · SignAI module

Experimental one-channel EMG and visual speech recognition for Byte Coders. Adapted from [Silent-Voice](https://github.com/thaimtl/Silent-Voice) and the vendored LipFlow / Auto-AVSR stack. The ISL translator and extension are separate applications.

## Windows setup

Install Python 3.11. From this folder in Command Prompt, run "Setup Windows.bat" and then "Live Conversation.bat". Setup installs CPU PyTorch and downloads checksum-verified public model assets. It requires internet and roughly 1.3 GB for the models, in addition to the Python environment.

To reuse the trained presenter models and base assets from the original workspace, run "Setup Windows.bat" with the arguments --from-local "D:\path\to\Silent Voice project" --personal, using your actual local path. The personal model files must be transferred privately with participant consent. The script copies only the listed model assets into ignored directories.

| Launcher | Purpose |
|---|---|
| Live Conversation.bat | Automatic camera captions with base visual model |
| Demo 20 Live.bat | 20-phrase camera demo with trained head |
| Live Kaggle.bat | Adapted visual encoder and beam search |
| Live Kaggle A0.bat | Adapted visual model with optional A0 rest detection |
| Record One Channel.bat | Local video and A0 collection |
| Demo Browser.bat | Local browser demonstration with trained head |

Use one presenter, visible lips and a short pause between phrases. A0 uses the sketch in rig/uno_one_channel. Follow the hardware precautions in the audit and recorder. The EMG text candidate failed evaluation. This is an experimental accessibility prototype.

For GPU training see SilentVoice-GPU.ipynb and kaggle_voice/. Keep the prepared dataset private. The notebook can be regenerated with python -m kaggle_voice.build. Recorder packaging scripts expect a separately prepared local portable runtime. The audit inventories experiments and implementation details in SILENT_SPEECH_HARDWARE_AUDIT.md.

This folder contains source code, firmware, training notebook, browser prototype and documentation. Recordings, Python environments, trained checkpoints, private results and public base weights are ignored. The sibling ISL application has its own dependencies.

See LICENSE and third_party/lipflow/NOTICE for attribution and the noncommercial research usage conditions of the pretrained models.
