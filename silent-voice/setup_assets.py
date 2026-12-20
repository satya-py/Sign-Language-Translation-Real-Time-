"""Download verified public assets or import the existing local project assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODELS = Path("third_party/lipflow/models")
VSR = "https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/c0b413f56b164565865a63f00774ee55a9738cc5"
LM = "https://huggingface.co/Amanvir/lm_en_subword/resolve/f4e39b6d0904b2a900c53a2fff0377796c797bdc"
HASHES = json.loads((ROOT / "kaggle_voice/hashes.json").read_text())
PUBLIC = {
    MODELS / "vsr/model.json": (VSR + "/model.json", HASHES["vsr/model.json"]),
    MODELS / "vsr/model.pth": (VSR + "/model.pth", HASHES["vsr/model.pth"]),
    MODELS / "lm/model.json": (LM + "/model.json", HASHES["lm/model.json"]),
    MODELS / "lm/model.pth": (LM + "/model.pth", HASHES["lm/model.pth"]),
    MODELS / "lm/unigram5000.model": (
        "https://raw.githubusercontent.com/mpc001/auto_avsr/182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model",
        HASHES["lm/unigram5000.model"]),
    MODELS / "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}
PERSONAL = [Path("checkpoints") / group / name
            for group in ("phrases20", "phrase_pilot")
            for name in ("video.pt", "emg.pt", "results.json")]
PERSONAL += [Path("checkpoints/kaggle_solo/lip_candidate.pt"),
             Path("checkpoints/a0_session01/face_6.pth")]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def install(relative, url, expected, source):
    target = ROOT / relative
    if target.is_file() and digest(target) == expected:
        print("Verified", relative)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        if source:
            shutil.copyfile(source / relative, temporary)
        else:
            with urlopen(url, timeout=90) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        if digest(temporary) != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
        temporary.replace(target)
        print("Installed", relative)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-local", type=Path)
    parser.add_argument("--personal", action="store_true")
    args = parser.parse_args()
    source = args.from_local.resolve() if args.from_local else None
    if args.personal and not source:
        parser.error("--personal requires --from-local")
    if source == ROOT:
        parser.error("Source must be the original workspace")
    for relative, (url, expected) in PUBLIC.items():
        install(relative, url, expected, source)
    if args.personal:
        for relative in PERSONAL:
            target = ROOT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
            print("Imported local checkpoint", relative)


if __name__ == "__main__":
    main()
