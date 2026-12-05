import cProfile
import pstats

from spiral import train

with cProfile.Profile() as pr:
    train()

stats = pstats.Stats(pr)
stats.sort_stats("tottime").print_stats(20)
