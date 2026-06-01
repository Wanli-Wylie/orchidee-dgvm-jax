"""anyearth experiment framework.

Three layers: Atom (callable), Execution (recipe), Run (intent + record).
Companion prose docs live in framework/docs/.

Comparison, tolerance, and pass/fail are NOT in the schemas. They live in
framework.analysis as stateless functions over landed artifacts.
"""

from orchidee_dgvm.framework.schemas import (
    Atom,
    Execution,
    OutputSpec,
    Run,
    Step,
    StepRecord,
)

__all__ = [
    "Atom",
    "Execution",
    "OutputSpec",
    "Run",
    "Step",
    "StepRecord",
]
