"""运行模式、环境检测与后端路由（M2.5）。"""

from dorofill.runtime.detect import EnvironmentProbe, EnvironmentReport
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.runtime.router import BackendRouter, RouteDecision

__all__ = [
    "BackendRouter",
    "EnvironmentProbe",
    "EnvironmentReport",
    "LocalEngine",
    "RouteDecision",
    "RuntimeMode",
]
