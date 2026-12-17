if __name__ == "__main__":
    import sys
    sys.path.insert(0, "../../..")

from src.templates.workerprocess import WorkerProcess
from src.algorithms.vio.threads.threadVIO import threadVIO


class processVIO(WorkerProcess):
    """This process runs the planar visual-inertial odometry (VIO).

    Activation is driven by StateChange inside the thread (vio.thread.enabled in
    SystemMode), so the estimate restarts cleanly each time VIO is enabled.

    Args:
        queueList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
        config (dict, optional): Overrides for src/algorithms/vio/vioConfig.DEFAULT_CONFIG.
    """

    # ====================================== INIT ==========================================
    def __init__(self, queueList, ready_event=None, debugging=False, config=None):
        self.queuesList = queueList
        self.debugging = debugging
        self.config = config
        super(processVIO, self).__init__(self.queuesList, ready_event)

    # ===================================== INIT TH ======================================
    def _init_threads(self):
        """Create the VIO thread and add it to the list of threads."""
        import cv2

        # one core is enough at lores; leave the others to the camera and the dashboard
        cv2.setNumThreads(1)
        vioTh = threadVIO(self.queuesList, self.debugging, self.config)
        self.threads.append(vioTh)


# =================================== EXAMPLE =========================================
#             ++    THIS WILL RUN ONLY IF YOU RUN THE CODE FROM HERE  ++
#                  in terminal (from the repo root):    python3 -m src.algorithms.vio.processVIO
# Runs the gateway, the camera (simulated) and VIO, enables VIO and prints poses.
if __name__ == "__main__":
    from multiprocessing import Queue
    import time

    from src.gateway.processGateway import processGateway
    from src.hardware.camera.processCamera import processCamera
    from src.utils.messages.allMessages import StateChange, VioPose
    from src.utils.messages.messageHandlerSender import messageHandlerSender
    from src.utils.messages.messageHandlerSubscriber import messageHandlerSubscriber

    queueList = {
        "Critical": Queue(),
        "Warning": Queue(),
        "General": Queue(),
        "Config": Queue(),
    }
    gateway = processGateway(queueList)
    gateway.start()
    poseSubscriber = messageHandlerSubscriber(queueList, VioPose, "lastOnly", True)

    camera = processCamera(queueList, dev_mode=True)
    vio = processVIO(queueList, debugging=True)
    for process in (camera, vio):
        process.daemon = True
        process.start()
    time.sleep(2)
    messageHandlerSender(queueList, StateChange).send("AUTO")

    deadline = time.time() + 10
    while time.time() < deadline:
        pose = poseSubscriber.receive()
        if pose is not None:
            print(pose)
        time.sleep(0.2)

    vio.stop()
    camera.stop()
    gateway.stop()
