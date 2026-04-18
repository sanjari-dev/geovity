"""Optuna study orchestration and Top-50 trial selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
from optuna.samplers import TPESampler
from optuna.study import Study
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

from trading_research.optimization.objective import OptunaObjective


@dataclass(frozen=True, slots=True)
class RankedTrial:
    """Serializable summary for a completed optimization trial."""

    number: int
    value: float
    params: dict[str, Any]
    metrics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Result bundle returned by `OptimizationRunner.run()`."""

    study: Study
    top_trials: list[RankedTrial]


class OptimizationRunner:
    """Create and execute an Optuna study, then return the Top-50 feasible trials."""

    def __init__(
        self,
        objective: OptunaObjective,
        *,
        study_name: str | None = None,
        storage: str | None = None,
        seed: int = 42,
    ) -> None:
        self._objective = objective
        self._study_name = study_name
        self._storage = storage
        self._seed = seed

    def create_study(self) -> Study:
        """Create a maximization study using current Optuna APIs."""
        sampler = TPESampler(
            seed=self._seed,
            warn_independent_sampling=False,
        )
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=0,
            interval_steps=1,
            n_min_trials=3,
        )
        return optuna.create_study(
            study_name=self._study_name,
            storage=self._storage,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            load_if_exists=bool(self._storage and self._study_name),
        )

    def run(
        self,
        *,
        n_trials: int,
        timeout: float | None = None,
        n_jobs: int = 1,
        top_n: int = 50,
        show_progress_bar: bool = False,
    ) -> OptimizationResult:
        """Run the study and return the highest-ranked feasible trials."""
        study = self.create_study()
        study.optimize(
            self._objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=n_jobs,
            gc_after_trial=True,
            show_progress_bar=show_progress_bar,
        )
        return OptimizationResult(
            study=study,
            top_trials=self._select_top_trials(study, top_n=top_n),
        )

    def _select_top_trials(self, study: Study, *, top_n: int) -> list[RankedTrial]:
        feasible_trials = [
            trial
            for trial in study.trials
            if trial.state == TrialState.COMPLETE
            and trial.value is not None
            and bool((trial.user_attrs.get("metrics") or {}).get("feasible", False))
        ]
        feasible_trials.sort(key=lambda trial: trial.value if trial.value is not None else float("-inf"), reverse=True)
        return [self._to_ranked_trial(trial) for trial in feasible_trials[:top_n]]

    @staticmethod
    def _to_ranked_trial(trial: FrozenTrial) -> RankedTrial:
        return RankedTrial(
            number=trial.number,
            value=float(trial.value) if trial.value is not None else float("-inf"),
            params=dict(trial.params),
            metrics=dict(trial.user_attrs.get("metrics") or {}),
        )
