from .ar_rls_average import ARRLSAveragePredictor
from .ar_rls_linear import ARRLSLinearPredictor
from .ca_window import WindowCAPredictor
from .adaptive_ekf import AdaptiveEKFPredictor


METHODS = {
    'ar_rls_average': ARRLSAveragePredictor,
    'ar_rls_linear': ARRLSLinearPredictor,
    'ca_window': WindowCAPredictor,
    'adaptive_ekf': AdaptiveEKFPredictor,
}


def create_predictor(method='ar_rls_average', **kwargs):
    """Create one independent tracked object's predictor; kwargs go to its class."""
    if method not in METHODS:
        raise ValueError(f'Unknown method {method!r}; choose one of {tuple(METHODS)}')
    return METHODS[method](**kwargs)
