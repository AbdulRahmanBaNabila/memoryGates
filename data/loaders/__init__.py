"""
data.loaders
============
Dataset loader modules for each benchmark used in Memory Gates.

Public surface
--------------
- ``ToolBenchLoader``    : loads ToolBench interaction traces.
- ``HotpotQALoader``     : loads HotpotQA (and 2WikiMultihopQA) examples.
- ``LongBenchLoader``    : loads LongBench / ZeroSCROLLS examples.
"""

from .toolbench import ToolBenchLoader
from .hotpotqa import HotpotQALoader
from .longbench import LongBenchLoader

__all__ = ["ToolBenchLoader", "HotpotQALoader", "LongBenchLoader"]
