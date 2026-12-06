import time

from spiral import train

if __name__ == "__main__":
    t = time.perf_counter()
    train()
    print(time.perf_counter() - t)
