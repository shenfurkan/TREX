"""The shared count of nested likelihood evaluations and its budget."""

from __future__ import annotations

# The shared evaluation counter of the run in progress.  Workers receive it as
# a pool initializer argument; a serial run sets it directly.  Runs are
# sequential in this project, so one module-level slot is sufficient and keeps
# the pickled likelihood wrapper free of multiprocessing objects.
_monitored_likelihood_counter = None


def _set_likelihood_counter(counter) -> None:
    global _monitored_likelihood_counter
    _monitored_likelihood_counter = counter


def _monitored_likelihood_count() -> int:
    counter = _monitored_likelihood_counter
    return int(counter.value) if counter is not None else 0


class _LikelihoodBudgetExhausted(RuntimeError):
    """The monitored nested-sampling evaluation budget was exhausted."""


# Reserve one actual evaluation: larger private reservations can exhaust the
# shared budget while other workers still hold unused slots. A pool.map
# flush also cannot guarantee that every worker receives a flush task.
_MONITORED_COUNTER_BATCH: int = 1


class _MonitoredLikelihood:
    """Count every nested likelihood evaluation against the registered budget.

    ``dynesty`` stops on its own ``maxcall`` ceiling only between sampling
    iterations, and its call bookkeeping does not include every initialization
    evaluation, so that ceiling is not an execution-level guarantee.  This
    wrapper checks the shared counter before each evaluation: at most the
    registered number of evaluations is ever performed, across every worker,
    and the next request raises ``_LikelihoodBudgetExhausted`` so a truncated
    history can never be reported as a converged one.  The wrapper stores no
    multiprocessing object itself, so it pickles under the spawn start method;
    the counter reaches the workers through the pool initializer.

    The parallel reservation path currently reserves one evaluation at a time,
    preserving the full shared budget and exact recorded count. Larger private
    reservations are not adopted: one worker could otherwise exhaust admission
    before other workers executed their reserved calls. Serial checks are unchanged.
    """

    def __init__(self, log_likelihood, budget: int, *, batched: bool = False):
        self._log_likelihood = log_likelihood
        self._budget = int(budget)
        self._batched = bool(batched)
        self._allowed = 0

    def __call__(self, x):
        counter = _monitored_likelihood_counter
        if counter is not None:
            if self._batched:
                self._reserve(counter)
            else:
                with counter.get_lock():
                    if counter.value >= self._budget:
                        raise _LikelihoodBudgetExhausted(
                            "monitored nested likelihood budget of {0} evaluations "
                            "exhausted".format(self._budget)
                        )
                    counter.value += 1
        return self._log_likelihood(x)

    def _reserve(self, counter) -> None:
        if self._allowed > 0:
            self._allowed -= 1
            return
        with counter.get_lock():
            take = min(_MONITORED_COUNTER_BATCH, int(self._budget) - int(counter.value))
            if take <= 0:
                raise _LikelihoodBudgetExhausted(
                    "monitored nested likelihood budget of {0} evaluations "
                    "exhausted".format(self._budget)
                )
            counter.value += take
            self._allowed = take - 1

    def _flush_monitored_local(self) -> None:
        counter = _monitored_likelihood_counter
        if counter is None or not self._batched:
            return
        with counter.get_lock():
            counter.value -= self._allowed
            self._allowed = 0


def _flush_worker_monitored_counter(_index: int) -> None:
    """Withdraw one worker's unconsumed budget reservation after a run ends."""
    from dynesty.pool import FunctionCache

    wrapper = getattr(FunctionCache, "loglike", None)
    flush = getattr(wrapper, "_flush_monitored_local", None)
    if flush is not None:
        flush()
