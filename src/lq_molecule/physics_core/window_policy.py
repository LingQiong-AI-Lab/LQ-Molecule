"""Bounded transactional window recovery and contiguous segment extraction."""
import time


class RepairFailure(RuntimeError):
    """An identified infeasible repair or unavailable repair subprocess."""


class WindowBudgetExpired(RepairFailure):
    pass


class NoSafeAnchor(RuntimeError):
    pass


def recover_window(profiles, snapshot, restore, attempt, hold, check,
                   timeout_s, on_event=lambda event: None, clock=time.monotonic):
    """Commit only one successful attempt; roll back even unexpected exceptions.

    snapshot/restore include mutable rollout state AND all sampler RNGs.
    Only RepairFailure is recoverable. STOP, OOM, integrity errors and bugs
    propagate to the case boundary, never become an apparently valid frame.
    """
    saved = snapshot()
    deadline = clock() + timeout_s
    events = []
    for number, profile in enumerate(profiles, 1):
        check()
        restore(saved)
        if clock() >= deadline:
            break
        started = clock()
        try:
            value = attempt(profile, deadline)
            check()
        except RepairFailure as error:
            restore(saved)
            event = dict(attempt=number, profile=profile, status='REPAIR_FAILED',
                         error=str(error), seconds=clock()-started)
            events.append(event)
            on_event(event)
        except BaseException:
            restore(saved)
            raise
        else:
            status = 'ACCEPTED' if number == 1 else 'RECOVERED'
            event = dict(attempt=number, profile=profile, status=status,
                         seconds=clock()-started)
            events.append(event)
            on_event(event)
            return dict(status=status, value=value, events=events)
    check()
    restore(saved)
    value = hold()
    event = dict(status='HELD', reason='bounded_repair_exhausted', prediction_valid=False)
    events.append(event)
    on_event(event)
    return dict(status='HELD', value=value, events=events)


def scoring_segments(valid, segments, context_degraded, include_post_gap=False):
    """Contiguous indices only. Never concatenate a missing interval for kinetics.

    By default, also exclude all model predictions conditional on a held anchor.
    Post-gap geometry can be evaluated separately; dynamics is exploratory.
    """
    if not (len(valid) == len(segments) == len(context_degraded)):
        raise ValueError('Trajectory quality metadata length mismatch')
    groups = []
    for i, (ok, segment, degraded) in enumerate(zip(valid, segments, context_degraded)):
        if not ok or segment < 0 or (degraded and not include_post_gap):
            continue
        if not groups or i != groups[-1][-1]+1 or segments[groups[-1][-1]] != segment:
            groups.append([])
        groups[-1].append(i)
    return groups
