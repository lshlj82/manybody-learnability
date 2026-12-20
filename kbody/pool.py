"""A process pool for the sweeps that always exits when the work is done.

On Linux, ProcessPoolExecutor forks its workers by default; workers forked from a process that has imported torch
can hang at exit (its thread pools do not survive fork), and the parent then waits for them forever, holding memory
after all results are written. Here the workers are started with 'spawn' (the default on macOS), and any worker still
alive shortly after the last result is stopped.
"""

import multiprocessing as mp
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_pool(fn, tasks, jobs, grace=60):
    """yield fn(task) for all tasks, in order of completion, on `jobs` worker processes"""
    ex = ProcessPoolExecutor(jobs, mp_context=mp.get_context('spawn'))
    try:
        for fu in as_completed([ex.submit(fn, t) for t in tasks]):
            yield fu.result()
    finally:
        procs = list((ex._processes or {}).values())
        t = threading.Thread(target=ex.shutdown, kwargs=dict(wait=True, cancel_futures=True), daemon=True)
        t.start(); t.join(grace)
        stuck = [p for p in procs if p.exitcode is None] if t.is_alive() else []
        for p in stuck:
            p.terminate()
        t.join(10)
        print('all workers exited{}'.format(' ({} stopped after {} s)'.format(len(stuck), grace) if stuck else ''),
              flush=True)
