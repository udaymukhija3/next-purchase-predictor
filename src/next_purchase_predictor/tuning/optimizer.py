"""
Hyperparameter optimization using Optuna.

This module provides automated hyperparameter tuning for prediction models
using Optuna's Tree-structured Parzen Estimator (TPE) algorithm.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import optuna
import pandas as pd
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


class OptunaOptimizer:
    """
    Hyperparameter optimization using Optuna.

    Supports LightGBM and RandomForest models with time-series cross-validation.
    """

    def __init__(
        self,
        model_type: str = "lightgbm",
        n_trials: int = 100,
        timeout: Optional[int] = None,
        n_jobs: int = -1,
        cv_splits: int = 5,
        metric: str = "neg_mean_squared_error",
        random_state: int = 42,
    ):
        """
        Initialize the optimizer.

        Args:
            model_type: Type of model ("lightgbm" or "randomforest")
            n_trials: Number of optimization trials
            timeout: Maximum time in seconds for optimization
            n_jobs: Number of parallel jobs (-1 for all cores)
            cv_splits: Number of cross-validation splits
            metric: Scoring metric for optimization
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type.lower()
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.cv_splits = cv_splits
        self.metric = metric
        self.random_state = random_state

        self.study: Optional[optuna.Study] = None
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: Optional[float] = None

        logger.info(
            f"OptunaOptimizer initialized for {model_type} "
            f"with {n_trials} trials and {cv_splits}-fold CV"
        )

    def _objective_lightgbm(
        self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray
    ) -> float:
        """
        Objective function for LightGBM optimization.

        Args:
            trial: Optuna trial object
            X: Feature matrix
            y: Target vector

        Returns:
            Cross-validation score
        """
        from lightgbm import LGBMRegressor

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": self.random_state,
            "verbose": -1,
            "force_col_wise": True,
        }

        model = LGBMRegressor(**params)

        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        scores = cross_val_score(
            model, X, y, cv=tscv, scoring=self.metric, n_jobs=1  # parallel at trial level
        )

        return scores.mean()

    def _objective_randomforest(
        self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray
    ) -> float:
        """
        Objective function for RandomForest optimization.

        Args:
            trial: Optuna trial object
            X: Feature matrix
            y: Target vector

        Returns:
            Cross-validation score
        """
        from sklearn.ensemble import RandomForestRegressor

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            "random_state": self.random_state,
            "n_jobs": 1,  # parallel at trial level
        }

        model = RandomForestRegressor(**params)

        # Time-series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        scores = cross_val_score(
            model, X, y, cv=tscv, scoring=self.metric, n_jobs=1
        )

        return scores.mean()

    def optimize(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        study_name: Optional[str] = None,
        storage: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.

        Args:
            X: Feature matrix
            y: Target vector
            study_name: Optional name for the study
            storage: Optional database URL for distributed optimization

        Returns:
            Dictionary with best parameters and score
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values

        logger.info(f"Starting optimization with {self.n_trials} trials...")

        # Select objective function
        if self.model_type == "lightgbm":
            objective_fn = lambda trial: self._objective_lightgbm(trial, X, y)
        elif self.model_type == "randomforest":
            objective_fn = lambda trial: self._objective_randomforest(trial, X, y)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Create study
        sampler = TPESampler(seed=self.random_state)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)

        self.study = optuna.create_study(
            study_name=study_name or f"{self.model_type}_optimization",
            direction="maximize",  # we use neg_mse, so higher is better
            sampler=sampler,
            pruner=pruner,
            storage=storage,
            load_if_exists=True,
        )

        # Optimize
        self.study.optimize(
            objective_fn,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=True,
        )

        # Store best results
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        logger.info(f"Optimization complete! Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")

        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "n_trials": len(self.study.trials),
            "best_trial": self.study.best_trial.number,
        }

    def get_best_model(self) -> Any:
        """
        Get trained model with best parameters.

        Returns:
            Trained model instance

        Raises:
            ValueError: If optimization hasn't been run yet
        """
        if self.best_params is None:
            raise ValueError("Run optimize() first to find best parameters")

        if self.model_type == "lightgbm":
            from lightgbm import LGBMRegressor

            model = LGBMRegressor(**self.best_params)
        elif self.model_type == "randomforest":
            from sklearn.ensemble import RandomForestRegressor

            model = RandomForestRegressor(**self.best_params)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return model

    def plot_optimization_history(
        self, save_path: Optional[Path] = None, show: bool = True
    ) -> None:
        """
        Plot optimization history.

        Args:
            save_path: Optional path to save the plot
            show: Whether to display the plot
        """
        if self.study is None:
            raise ValueError("Run optimize() first")

        import matplotlib.pyplot as plt

        fig = optuna.visualization.matplotlib.plot_optimization_history(self.study)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"Optimization history plot saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_param_importances(
        self, save_path: Optional[Path] = None, show: bool = True
    ) -> None:
        """
        Plot hyperparameter importances.

        Args:
            save_path: Optional path to save the plot
            show: Whether to display the plot
        """
        if self.study is None:
            raise ValueError("Run optimize() first")

        import matplotlib.pyplot as plt

        fig = optuna.visualization.matplotlib.plot_param_importances(self.study)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"Parameter importances plot saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_slice(self, save_path: Optional[Path] = None, show: bool = True) -> None:
        """
        Plot parameter slice plot.

        Args:
            save_path: Optional path to save the plot
            show: Whether to display the plot
        """
        if self.study is None:
            raise ValueError("Run optimize() first")

        import matplotlib.pyplot as plt

        fig = optuna.visualization.matplotlib.plot_slice(self.study)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"Slice plot saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def get_trials_dataframe(self) -> pd.DataFrame:
        """
        Get trials as a DataFrame.

        Returns:
            DataFrame with trial information
        """
        if self.study is None:
            raise ValueError("Run optimize() first")

        return self.study.trials_dataframe()

    def save_study(self, path: Path) -> None:
        """
        Save study results to disk.

        Args:
            path: Path to save study
        """
        if self.study is None:
            raise ValueError("Run optimize() first")

        study_data = {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "trials": self.study.trials_dataframe(),
            "model_type": self.model_type,
            "metric": self.metric,
        }

        joblib.dump(study_data, path)
        logger.info(f"Study saved to {path}")

    @classmethod
    def load_study(cls, path: Path) -> "OptunaOptimizer":
        """
        Load study from disk.

        Args:
            path: Path to saved study

        Returns:
            OptunaOptimizer instance with loaded results
        """
        study_data = joblib.load(path)

        optimizer = cls(model_type=study_data["model_type"], metric=study_data["metric"])
        optimizer.best_params = study_data["best_params"]
        optimizer.best_score = study_data["best_score"]

        logger.info(f"Study loaded from {path}")
        return optimizer
