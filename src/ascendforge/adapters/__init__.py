"""Standardized adapters bridging Ascend CANN tools, msmodeling, and SimAI-Ascend."""

from ascendforge.adapters.base import AdapterCapability, BaseToolAdapter
from ascendforge.adapters.msinsight import MsInsightAdapter
from ascendforge.adapters.mskl import MsKLAdapter
from ascendforge.adapters.mskpp import MsKPPAdapter
from ascendforge.adapters.msmodeling import MsModelingAdapter
from ascendforge.adapters.msopgen import MsOpGenAdapter
from ascendforge.adapters.msopprof import MsOpProfAdapter
from ascendforge.adapters.quality import MsQualityAdapter
from ascendforge.adapters.simai_ascend import SimAIAscendAdapter

__all__ = [
    "AdapterCapability",
    "BaseToolAdapter",
    "SimAIAscendAdapter",
    "MsModelingAdapter",
    "MsKPPAdapter",
    "MsOpGenAdapter",
    "MsKLAdapter",
    "MsOpProfAdapter",
    "MsQualityAdapter",
    "MsInsightAdapter",
]
