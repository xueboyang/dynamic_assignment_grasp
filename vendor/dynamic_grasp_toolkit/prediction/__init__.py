"""Standalone XYZ/quaternion forecasting; one predictor per independent object."""
from .types import Pose
from .configs import ARConfig, CAConfig, AdaptiveEKFConfig, AdaptiveAccelerationConfig
from .interface import BasePredictor, PoseForecast, NotReadyError
from .ar_rls_average import ARRLSAveragePredictor
from .ar_rls_linear import ARRLSLinearPredictor
from .ca_window import WindowCAPredictor
from .adaptive_ekf import AdaptiveEKFPredictor
from .factory import create_predictor, METHODS

__version__ = '0.1.0'
__all__ = ['Pose', 'ARConfig', 'CAConfig', 'AdaptiveEKFConfig', 'AdaptiveAccelerationConfig',
           'BasePredictor', 'PoseForecast', 'NotReadyError', 'ARRLSAveragePredictor',
           'ARRLSLinearPredictor', 'WindowCAPredictor', 'AdaptiveEKFPredictor', 'create_predictor', 'METHODS']
