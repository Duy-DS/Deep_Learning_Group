"""
Gói mô-đun Explainable AI (WP04) cho bài toán dự báo PM2.5 đa trạm Bắc Kinh.
"""

from src.xai.error_analysis import (
    SmogErrorAnalysisResult,
    SmogSpikeErrorAnalyzer,
)
from src.xai.ig_explainer import (
    DOMAIN_FEATURE_GROUPS,
    IGExplanationResult,
    IntegratedGradientsExplainer,
)
from src.xai.shap_explainer import (
    SHAPExplainer,
    SHAPExplanationResult,
    load_shap_artifacts,
)

__all__ = [
    "DOMAIN_FEATURE_GROUPS",
    "IGExplanationResult",
    "IntegratedGradientsExplainer",
    "SHAPExplainer",
    "SHAPExplanationResult",
    "SmogErrorAnalysisResult",
    "SmogSpikeErrorAnalyzer",
    "load_shap_artifacts",
]
