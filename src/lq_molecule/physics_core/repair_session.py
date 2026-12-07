"""Lazy bounded repair RPC. Failed process groups never survive a retry."""
import time
from fast_client import BinaryService
from window_policy import RepairFailure, WindowBudgetExpired


class RepairSession:
    def __init__(self, python, server, bundle, out, timeout):
        self.args = (python, server, bundle)
        self.out = out
        self.timeout = timeout
        self.deadline = float('inf')
        self.service = None
        self.serial = 0

    def close(self):
        if self.service is not None:
            self.service.close()
            self.service = None

    def request(self, payload):
        remaining = self.deadline-time.monotonic()
        if remaining <= 0:
            raise WindowBudgetExpired('Window wall-time budget exhausted')
        try:
            if self.service is None:
                self.serial += 1
                folder = self.out / ('repair_session_%03d' % self.serial)
                folder.mkdir()
                self.service = BinaryService(*self.args, folder, workers=20,
                                             timeout=min(self.timeout, remaining))
            self.service.timeout = min(self.timeout, max(.001, self.deadline-time.monotonic()))
            if payload.get('operation') == 'inspect_anchor':
                from openmm_runner import OpenMMRepairService
                return OpenMMRepairService.request(self.service, payload)
            self.service.composite_soft_max_move_A = self.composite_soft_max_move_A
            return self.service.request(payload)
        except (TimeoutError, BrokenPipeError, EOFError) as error:
            self.close()
            raise RepairFailure(str(error)) from error
        except RepairFailure:
            self.close()
            raise
        except RuntimeError as error:
            self.close()
            if str(error).startswith('OpenMM repair service exited unexpectedly'):
                raise RepairFailure(str(error)) from error
            raise

