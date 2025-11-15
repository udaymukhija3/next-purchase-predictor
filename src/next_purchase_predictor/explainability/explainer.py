"""
Model explainability using SHAP and LIME.

This module provides tools to explain model predictions using:
- SHAP (SHapley Additive exPlanations)
- LIME (Local Interpretable Model-agnostic Explanations)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import shap
from lime import lime_tabular

from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


class ModelExplainer:
    """
    Explain model predictions using SHAP and LIME.

    Provides both global and local explanations for tree-based models.
    """

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        training_data: Optional[pd.DataFrame] = None,
    ):
        """
        Initialize the explainer.

        Args:
            model: Trained model (must support predict method)
            feature_names: List of feature names
            training_data: Optional training data for LIME background
        """
        self.model = model
        self.feature_names = feature_names
        self.training_data = training_data

        # Initialize explainers (lazy initialization)
        self._shap_explainer: Optional[shap.TreeExplainer] = None
        self._lime_explainer: Optional[lime_tabular.LimeTabularExplainer] = None

        logger.info(f"ModelExplainer initialized with {len(feature_names)} features")

    @property
    def shap_explainer(self) -> shap.TreeExplainer:
        """Get or create SHAP explainer."""
        if self._shap_explainer is None:
            logger.info("Initializing SHAP TreeExplainer...")
            self._shap_explainer = shap.TreeExplainer(self.model)
        return self._shap_explainer

    @property
    def lime_explainer(self) -> lime_tabular.LimeTabularExplainer:
        """Get or create LIME explainer."""
        if self._lime_explainer is None:
            if self.training_data is None:
                raise ValueError("training_data required for LIME explainer")

            logger.info("Initializing LIME TabularExplainer...")
            self._lime_explainer = lime_tabular.LimeTabularExplainer(
                training_data=self.training_data.values,
                feature_names=self.feature_names,
                mode="regression",
                verbose=False,
            )
        return self._lime_explainer

    def explain_shap(
        self, X: Union[pd.DataFrame, np.ndarray], check_additivity: bool = False
    ) -> shap.Explanation:
        """
        Generate SHAP explanations for predictions.

        Args:
            X: Features to explain (n_samples x n_features)
            check_additivity: Whether to check SHAP values sum to output

        Returns:
            SHAP Explanation object with values and base values
        """
        logger.info(f"Generating SHAP explanations for {len(X)} samples...")

        if isinstance(X, pd.DataFrame):
            X = X.values

        shap_values = self.shap_explainer(X, check_additivity=check_additivity)

        logger.info("SHAP explanations generated successfully")
        return shap_values

    def explain_lime(
        self, instance: Union[pd.Series, np.ndarray], num_features: int = 10
    ) -> lime_tabular.LimeTabularExplainer:
        """
        Generate LIME explanation for a single instance.

        Args:
            instance: Single instance to explain
            num_features: Number of top features to include

        Returns:
            LIME explanation object
        """
        if isinstance(instance, pd.Series):
            instance = instance.values

        logger.info(f"Generating LIME explanation for instance with {num_features} features...")

        explanation = self.lime_explainer.explain_instance(
            data_row=instance,
            predict_fn=self.model.predict,
            num_features=num_features,
        )

        logger.info("LIME explanation generated successfully")
        return explanation

    def get_feature_importance_shap(
        self, X: Union[pd.DataFrame, np.ndarray]
    ) -> pd.DataFrame:
        """
        Get global feature importance using SHAP values.

        Args:
            X: Feature matrix

        Returns:
            DataFrame with feature names and importance scores
        """
        shap_values = self.explain_shap(X)

        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

        importance_df = pd.DataFrame(
            {"feature": self.feature_names, "importance": mean_abs_shap}
        ).sort_values("importance", ascending=False)

        return importance_df

    def get_top_features_lime(
        self, instance: Union[pd.Series, np.ndarray], num_features: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Get top features for a single instance using LIME.

        Args:
            instance: Single instance to explain
            num_features: Number of top features to return

        Returns:
            List of (feature_name, contribution) tuples
        """
        explanation = self.explain_lime(instance, num_features=num_features)

        # Get feature contributions as list
        feature_contributions = explanation.as_list()

        return feature_contributions

    def plot_shap_summary(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        plot_type: str = "dot",
        max_display: int = 20,
        show: bool = True,
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Create SHAP summary plot.

        Args:
            X: Feature matrix
            plot_type: Type of plot ("dot", "bar", "violin")
            max_display: Maximum number of features to display
            show: Whether to display the plot
            save_path: Optional path to save the plot
        """
        import matplotlib.pyplot as plt

        shap_values = self.explain_shap(X)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values.values,
            X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names),
            feature_names=self.feature_names,
            plot_type=plot_type,
            max_display=max_display,
            show=False,
        )

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"SHAP summary plot saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_shap_waterfall(
        self,
        instance: Union[pd.Series, np.ndarray],
        max_display: int = 20,
        show: bool = True,
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Create SHAP waterfall plot for a single instance.

        Args:
            instance: Single instance to explain
            max_display: Maximum number of features to display
            show: Whether to display the plot
            save_path: Optional path to save the plot
        """
        import matplotlib.pyplot as plt

        if isinstance(instance, pd.Series):
            instance = instance.values.reshape(1, -1)
        elif len(instance.shape) == 1:
            instance = instance.reshape(1, -1)

        shap_values = self.explain_shap(instance)

        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(shap_values[0], max_display=max_display, show=False)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"SHAP waterfall plot saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_shap_force(
        self,
        instance: Union[pd.Series, np.ndarray],
        show: bool = True,
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Create SHAP force plot for a single instance.

        Args:
            instance: Single instance to explain
            show: Whether to display the plot
            save_path: Optional path to save the plot
        """
        if isinstance(instance, pd.Series):
            instance = instance.values.reshape(1, -1)
        elif len(instance.shape) == 1:
            instance = instance.reshape(1, -1)

        shap_values = self.explain_shap(instance)

        # Force plots require matplotlib backend
        shap.initjs()
        force_plot = shap.force_plot(
            base_value=shap_values.base_values[0],
            shap_values=shap_values.values[0],
            features=instance[0],
            feature_names=self.feature_names,
            matplotlib=True,
            show=False,
        )

        if save_path:
            import matplotlib.pyplot as plt

            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            logger.info(f"SHAP force plot saved to {save_path}")

        if show:
            import matplotlib.pyplot as plt

            plt.show()
        else:
            import matplotlib.pyplot as plt

            plt.close()

    def explain_prediction(
        self, instance: Union[pd.Series, np.ndarray], method: str = "shap"
    ) -> Dict[str, Any]:
        """
        Explain a single prediction with detailed breakdown.

        Args:
            instance: Single instance to explain
            method: Explanation method ("shap" or "lime")

        Returns:
            Dictionary with explanation details
        """
        if isinstance(instance, pd.Series):
            instance_array = instance.values
        else:
            instance_array = instance

        # Make prediction
        prediction = self.model.predict(instance_array.reshape(1, -1))[0]

        explanation: Dict[str, Any] = {
            "prediction": float(prediction),
            "method": method,
            "features": {},
        }

        if method == "shap":
            shap_values = self.explain_shap(instance_array.reshape(1, -1))
            base_value = shap_values.base_values[0]
            shap_vals = shap_values.values[0]

            explanation["base_value"] = float(base_value)
            explanation["features"] = {
                self.feature_names[i]: {
                    "value": float(instance_array[i]),
                    "contribution": float(shap_vals[i]),
                }
                for i in range(len(self.feature_names))
            }

            # Sort by absolute contribution
            sorted_features = sorted(
                explanation["features"].items(),
                key=lambda x: abs(x[1]["contribution"]),
                reverse=True,
            )
            explanation["top_features"] = dict(sorted_features[:10])

        elif method == "lime":
            lime_exp = self.explain_lime(instance_array, num_features=10)
            feature_contributions = lime_exp.as_list()

            explanation["features"] = {
                feat_name: {"contribution": float(contrib)}
                for feat_name, contrib in feature_contributions
            }
            explanation["top_features"] = dict(feature_contributions)

        else:
            raise ValueError(f"Unknown method: {method}. Use 'shap' or 'lime'")

        return explanation

    @classmethod
    def from_model_path(
        cls, model_path: Path, training_data: Optional[pd.DataFrame] = None
    ) -> "ModelExplainer":
        """
        Create explainer from saved model path.

        Args:
            model_path: Path to saved model (.pkl)
            training_data: Optional training data for LIME

        Returns:
            ModelExplainer instance
        """
        logger.info(f"Loading model from {model_path}")

        model = joblib.load(model_path)
        metadata_path = model_path.parent / "metadata.pkl"

        if not metadata_path.exists():
            raise FileNotFoundError(f"Model metadata not found at {metadata_path}")

        metadata = joblib.load(metadata_path)
        feature_names = metadata.get("feature_names", [])

        return cls(model=model, feature_names=feature_names, training_data=training_data)
