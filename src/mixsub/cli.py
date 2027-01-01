import argparse
import os
import sys

import av
import numpy as np

from mixsub import audio


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def subtract(mix_path: str, element_path: str, output_path: str) -> None:
    if not output_path.lower().endswith(".wav"):
        raise audio.AudioError(f"{output_path} does not end with .wav")
    if os.path.exists(output_path):
        raise audio.AudioError(f"{output_path} already exists")

    mix, mix_rate = audio.read(mix_path)
    element, element_rate = audio.read(element_path)

    if mix_rate != element_rate:
        raise audio.AudioError(
            f"{mix_path} and {element_path} have different sample rates "
            f"({mix_rate} Hz, {element_rate} Hz)"
        )
    if len(mix) != len(element):
        raise audio.AudioError(
            f"{mix_path} and {element_path} are different lengths "
            f"({count(len(mix), 'sample')}, {count(len(element), 'sample')})"
        )
    if mix.shape[1] < element.shape[1]:
        # There are several ways to downmix to mono, and we can't tell which one
        # the mix used, so only accept stereo elements with identical channels.
        if not np.array_equal(element[:, 0], element[:, 1]):
            raise audio.AudioError(
                f"{mix_path} has fewer channels than {element_path} "
                "(1 channel, 2 channels)"
            )
        element = element[:, :1]

    audio.write(output_path, mix - element, mix_rate)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mixsub",
        description=(
            "Subtract an official instrumental, acapella, or stems from a full mix."
        ),
    )
    parser.add_argument("mix", help="The mix")
    parser.add_argument("element", help="The element of the mix")
    parser.add_argument("residual", help="The mix without the element")
    args = parser.parse_args()

    try:
        subtract(args.mix, args.element, args.residual)
    except (audio.AudioError, OSError, av.FFmpegError) as error:
        sys.exit(str(error))
