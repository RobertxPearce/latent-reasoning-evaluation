"""Everything on tiny data, to check that it all runs. Its numbers mean nothing.  python run/lambda/pilot.py"""

from common import job, task1, task2, task3, train

if __name__ == "__main__":
    with job("pilot-gpt2") as run:
        train(run, "pilot-gpt2")
        task1(run, "pilot-gpt2", limit=30)
        task2(run, "pilot-gpt2", limit=30)
        task3(run, "pilot-gpt2", limit=30)
