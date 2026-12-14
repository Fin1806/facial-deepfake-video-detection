"""Download the pinned GenD base and the RetinaFace weights ahead of time, for example while building the image."""
from facexlib.detection import init_detection_model
from huggingface_hub import hf_hub_download

from .names import GEND_REPO, GEND_REVISION


def main():
    print(hf_hub_download(GEND_REPO, "model.safetensors", revision=GEND_REVISION))
    init_detection_model("retinaface_mobile0.25", device="cpu")
    print("RetinaFace weights ready")


if __name__ == "__main__":
    main()
