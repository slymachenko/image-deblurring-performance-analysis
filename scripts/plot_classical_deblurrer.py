import argparse

import cv2
import matplotlib.pyplot as plt

from imdeblur.config import BLUR_TYPES
from imdeblur.deblurrers import WienerDeblurrer, PseudoInverseDeblurrer
from imdeblur.img_output import get_blurred, get_original


def main():
    parser = argparse.ArgumentParser(description="Deblur and compare one image.")
    parser.add_argument(
        "--model",
        choices=("wiener", "pseudoinverse"),
        default="wiener",
        help="deblurring model (default: wiener)",
    )
    parser.add_argument(
        "--key",
        default="000000845",
        help="image key (default: 000000845)",
    )
    args = parser.parse_args()

    deblurrer = {
        "wiener": WienerDeblurrer,
        "pseudoinverse": PseudoInverseDeblurrer,
    }[args.model]()
    original_path = get_original(args.key)
    original = cv2.imread(str(original_path))
    if original is None:
        raise FileNotFoundError(f"Could not read original image: {original_path}")

    for blur_type in BLUR_TYPES:
        blurred_path = get_blurred(args.key, blur_type)
        blurred = cv2.imread(str(blurred_path))
        if blurred is None:
            raise FileNotFoundError(f"Could not read blurred image: {blurred_path}")
        restored = deblurrer.deblur(blurred)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, image, title in zip(
            axes,
            (original, blurred, restored),
            ("Original", f"Blurred ({blur_type})", f"Deblurred ({args.model})"),
        ):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
