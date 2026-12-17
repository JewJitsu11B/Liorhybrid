from sympy.matrices import MatrixBase, MutableDenseMatrix
from sympy.polys.domains import Domain

def smith_normal_form(m: MatrixBase, domain: Domain | None = ...) -> MutableDenseMatrix: ...
