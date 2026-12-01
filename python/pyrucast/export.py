"""Export to external formats — mirror of ``ops::export`` (Rust).

Writes meshes and fields for third-party tools: VTK for ParaView — the XML
multiblock (``export_vtm``: a block per named mesh, several fields per file,
vectors and tensors, time series) or the legacy file (``export_vtk``: ASCII or
binary, single files or time series) —, and the flat arrays every exchange
goes through (``to_arrays``). ``to_gmsh`` and ``to_medcoupling`` are written
in Python: they need the ``gmsh`` / ``medcoupling`` module, imported only when
they run, never at ``import pyrucast``.
"""

from ._gmsh import to_gmsh
from ._med import to_medcoupling
from ._pyrucast import export_vtk, export_vtm, to_arrays

__all__ = ["export_vtk", "export_vtm", "to_arrays", "to_gmsh", "to_medcoupling"]
