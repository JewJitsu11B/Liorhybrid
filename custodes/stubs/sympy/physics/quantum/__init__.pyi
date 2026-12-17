from sympy.matrices import MatrixBase, MutableDenseMatrix

# A class at run time whose constructor returns an explicit matrix when every argument is a matrix;
# only that use is declared.
def TensorProduct(*args: MatrixBase) -> MutableDenseMatrix: ...
