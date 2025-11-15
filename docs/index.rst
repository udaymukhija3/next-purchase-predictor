Next Purchase Predictor Documentation
=====================================

.. image:: https://img.shields.io/badge/python-3.9+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python 3.9+

.. image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
   :alt: License: MIT

**Production-grade machine learning system for predicting customer next-purchase timing and preventing churn.**

Overview
--------

Next Purchase Predictor is an end-to-end ML system that predicts when customers will make their next purchase and identifies at-risk customers who may be churning. Built with production best practices, it includes:

* **Time-aware ML pipeline** with temporal backtesting
* **Enterprise-grade features**: Logging, monitoring, data validation, MLflow tracking
* **Production-ready code**: Type hints, comprehensive tests, CI/CD, Docker support
* **Scalable architecture**: Modular design following SOLID principles
* **Web interfaces**: Streamlit dashboard and FastAPI REST API
* **Model explainability**: SHAP and LIME integration
* **Hyperparameter tuning**: Optuna integration
* **Drift detection**: Evidently monitoring

Quick Start
-----------

Installation
~~~~~~~~~~~~

.. code-block:: bash

   pip install next-purchase-predictor

Training a Model
~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Generate sample data
   python scripts/generate_sample_data.py

   # Train model
   npp-train --config config.yaml

   # Generate predictions
   npp-predict --config config.yaml

Launching the Dashboard
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   npp-dashboard

Visit http://localhost:8501 to access the interactive dashboard.

Using the API
~~~~~~~~~~~~~

.. code-block:: bash

   npp-api

Visit http://localhost:8000/docs for interactive API documentation.

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   configuration
   cli
   api_usage
   dashboard_usage

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/data
   api/features
   api/models
   api/reporting
   api/utils
   api/web

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics

   explainability
   hyperparameter_tuning
   drift_detection
   deployment
   contributing

.. toctree::
   :maxdepth: 1
   :caption: Additional Information

   changelog
   license

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
