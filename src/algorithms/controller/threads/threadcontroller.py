from src.templates.threadwithstop import ThreadWithStop
from src.utils.messages.allMessages import (mainCamera)
from src.utils.messages.messageHandlerSubscriber import messageHandlerSubscriber
from src.utils.messages.messageHandlerSender import messageHandlerSender
from src.utils.logConfig import get_logger

class threadcontroller(ThreadWithStop):
    """This thread handles controller.
    Args:
        queueList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
    """

    def __init__(self, queueList, debugging=False):
        self.queuesList = queueList
        self.logger = get_logger("controller")
        self.debugging = debugging
        self.subscribe()
        super(threadcontroller, self).__init__()

    def subscribe(self):
        """Subscribes to the messages you are interested in"""
        pass

    def state_change_handler(self):
        pass

    def thread_work(self):
        pass

