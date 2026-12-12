if __name__ == "__main__":
    import sys
    sys.path.insert(0, "../../..")

from src.templates.workerprocess import WorkerProcess
from src.algorithms.laneKeeping.threads.threadLaneKeeping import threadLaneKeeping


class processLaneKeeping(WorkerProcess):
    """This process handles lane keeping.

    Activation is driven by StateChange inside the thread (not by pausing the
    thread), so the car is always sent a stop when lane keeping turns off.

    Args:
        queueList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
    """

    def __init__(self, queueList, ready_event=None, debugging=False):
        self.queuesList = queueList
        self.debugging = debugging
        super(processLaneKeeping, self).__init__(self.queuesList, ready_event)

    def _init_threads(self):
        """Create the lane keeping thread and add it to the list of threads."""
        laneKeepingTh = threadLaneKeeping(self.queuesList, self.debugging)
        self.threads.append(laneKeepingTh)
