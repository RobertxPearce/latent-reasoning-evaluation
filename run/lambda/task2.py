"""Task 2, in-context learning: train the 3 full-data models, test them on MATH.  python run/lambda/task2.py"""

from common import job, task2, train

if __name__ == "__main__":
    with job("task2") as run:
        train(run, "full-gpt2")
        task2(run)
