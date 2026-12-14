import cProfile
import pstats

import numpy
from spiral import train

import dezero.cuda


def profile(xp):
    with cProfile.Profile() as pr:
        train(xp=xp)
    stats = pstats.Stats(pr)
    stats.sort_stats("tottime").print_stats(20)


if __name__ == "__main__":
    xp = numpy
    if dezero.cuda.available:
        xp = dezero.cuda.cupy

    profile(xp=xp)
