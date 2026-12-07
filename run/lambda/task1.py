"""Task 1, easy-to-hard generalization: train the 3 easy models, test them on E2H.  python run/lambda/task1.py"""

from common import job, task1, train

if __name__ == "__main__":
    with job("task1") as run:
        train(run, "easy-gpt2")
        task1(run)
