if __name__ == "__main__":
    import sys
    sys.path.insert(0, "../../..")

from src.templates.workerprocess import WorkerProcess
from src.algorithms.controller.threads.threadcontroller import threadcontroller
from src.algorithms.controller.pid_controller import LongitudinalPID, DEFAULT_CONFIG_PID
from src.utils.logConfig import get_logger

class processcontroller(WorkerProcess):
    """This process handles controller.
    Args:
        queueList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
    """

    def __init__(self, queueList, ready_event=None, debugging=False):
        self.queuesList = queueList
        self.logger = get_logger("controller")
        self.debugging = debugging

        controller = "PID"

        match(controller):
            case "PID":
                self.controller = LongitudinalPID(DEFAULT_CONFIG_PID["KP"],
                                      DEFAULT_CONFIG_PID["KI"],
                                      DEFAULT_CONFIG_PID["KD"],
                                      -DEFAULT_CONFIG_PID["STEER_LIMIT"],
                                      DEFAULT_CONFIG_PID["STEER_LIMIT"])
            case _:
                pass

        super(processcontroller, self).__init__(self.queuesList, ready_event)

    def state_change_handler(self):
        pass

    def process_work(self):
        pass

    def _init_threads(self):
        """Create the controller Publisher thread and add to the list of threads."""
        controllerTh = threadcontroller(
            self.queuesList, self.debugging
        )
        self.threads.append(controllerTh)
