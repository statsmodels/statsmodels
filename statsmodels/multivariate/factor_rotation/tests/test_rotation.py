import unittest

import numpy as np

from statsmodels.multivariate.factor_rotation._analytic_rotation import (
    target_rotation,
)
from statsmodels.multivariate.factor_rotation._gpa_rotation import (
    GPA,
    CF_objective,
    ff_partial_target,
    ff_target,
    oblimin_objective,
    orthomax_objective,
    rotateA,
    vgQ_partial_target,
    vgQ_target,
)
from statsmodels.multivariate.factor_rotation._wrappers import rotate_factors


def test_rotateA_invalid_rotation_method_raises():
    import pytest

    A = np.eye(3)
    T = np.eye(3)
    with pytest.raises(ValueError, match="rotation_method"):
        rotateA(A, T, rotation_method="not-a-rotation-method")
    with pytest.raises(ValueError, match="rotation_method"):
        GPA(A, ff=lambda L: 0.0, rotation_method="not-a-rotation-method")


class TestAnalyticRotation(unittest.TestCase):
    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    def test_target_rotation(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)
        T = target_rotation(A, H)
        L = A.dot(T)
        L_required = self.str2matrix("""
        0.84168  -0.37053
        0.83191  -0.44386
        0.79096  -0.44611
        0.80985  -0.37650
        0.77040   0.52371
        0.65774   0.47826
        0.58020   0.46189
        0.63656   0.35255
        """)
        assert (np.allclose(L, L_required, atol=1e-05))
        T = target_rotation(A, H, full_rank=True)
        L = A.dot(T)
        assert (np.allclose(L, L_required, atol=1e-05))

    def test_orthogonal_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        T_analytic = target_rotation(A, H)
        assert (np.allclose(T, T_analytic, atol=1e-05))


class TestGPARotation(unittest.TestCase):

    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    @classmethod
    def get_A(cls):
        return cls.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)

    @classmethod
    def get_quartimin_example(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
          0.00000    0.42806   -0.46393    1.00000
        1.00000    0.41311   -0.57313    0.25000
        2.00000    0.38238   -0.36652    0.50000
        3.00000    0.31850   -0.21011    0.50000
        4.00000    0.20937   -0.13838    0.50000
        5.00000    0.12379   -0.35583    0.25000
        6.00000    0.04289   -0.53244    0.50000
        7.00000    0.01098   -0.86649    0.50000
        8.00000    0.00566   -1.65798    0.50000
        9.00000    0.00558   -2.13212    0.25000
       10.00000    0.00557   -2.49020    0.25000
       11.00000    0.00557   -2.84585    0.25000
       12.00000    0.00557   -3.20320    0.25000
       13.00000    0.00557   -3.56143    0.25000
       14.00000    0.00557   -3.92005    0.25000
       15.00000    0.00557   -4.27885    0.25000
       16.00000    0.00557   -4.63772    0.25000
       17.00000    0.00557   -4.99663    0.25000
       18.00000    0.00557   -5.35555    0.25000
        """)
        L_required = cls.str2matrix("""
       0.891822   0.056015
       0.953680  -0.023246
       0.929150  -0.046503
       0.876683   0.033658
       0.013701   0.925000
      -0.017265   0.821253
      -0.052445   0.764953
       0.085890   0.683115
        """)
        return A, table_required, L_required

    @classmethod
    def get_biquartimin_example(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
            0.00000    0.21632   -0.54955    1.00000
            1.00000    0.19519   -0.46174    0.50000
            2.00000    0.09479   -0.16365    1.00000
            3.00000   -0.06302   -0.32096    0.50000
            4.00000   -0.21304   -0.46562    1.00000
            5.00000   -0.33199   -0.33287    1.00000
            6.00000   -0.35108   -0.63990    0.12500
            7.00000   -0.35543   -1.20916    0.12500
            8.00000   -0.35568   -2.61213    0.12500
            9.00000   -0.35568   -2.97910    0.06250
           10.00000   -0.35568   -3.32645    0.06250
           11.00000   -0.35568   -3.66021    0.06250
           12.00000   -0.35568   -3.98564    0.06250
           13.00000   -0.35568   -4.30635    0.06250
           14.00000   -0.35568   -4.62451    0.06250
           15.00000   -0.35568   -4.94133    0.06250
           16.00000   -0.35568   -5.25745    0.06250
        """)
        L_required = cls.str2matrix("""
           1.01753  -0.13657
           1.11338  -0.24643
           1.09200  -0.26890
           1.00676  -0.16010
          -0.26534   1.11371
          -0.26972   0.99553
          -0.29341   0.93561
          -0.10806   0.80513
        """)
        return A, table_required, L_required

    @classmethod
    def get_biquartimin_example_derivative_free(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
            0.00000    0.21632   -0.54955    1.00000
            1.00000    0.19519   -0.46174    0.50000
            2.00000    0.09479   -0.16365    1.00000
            3.00000   -0.06302   -0.32096    0.50000
            4.00000   -0.21304   -0.46562    1.00000
            5.00000   -0.33199   -0.33287    1.00000
            6.00000   -0.35108   -0.63990    0.12500
            7.00000   -0.35543   -1.20916    0.12500
            8.00000   -0.35568   -2.61213    0.12500
            9.00000   -0.35568   -2.97910    0.06250
           10.00000   -0.35568   -3.32645    0.06250
           11.00000   -0.35568   -3.66021    0.06250
           12.00000   -0.35568   -3.98564    0.06250
           13.00000   -0.35568   -4.30634    0.06250
           14.00000   -0.35568   -4.62451    0.06250
           15.00000   -0.35568   -4.94133    0.06250
           16.00000   -0.35568   -6.32435    0.12500
        """)
        L_required = cls.str2matrix("""
           1.01753  -0.13657
           1.11338  -0.24643
           1.09200  -0.26890
           1.00676  -0.16010
          -0.26534   1.11371
          -0.26972   0.99553
          -0.29342   0.93561
          -0.10806   0.80513
        """)
        return A, table_required, L_required

    @classmethod
    def get_quartimax_example_derivative_free(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
        0.00000   -0.72073   -0.65498    1.00000
        1.00000   -0.88561   -0.34614    2.00000
        2.00000   -1.01992   -1.07152    1.00000
        3.00000   -1.02237   -1.51373    0.50000
        4.00000   -1.02269   -1.96205    0.50000
        5.00000   -1.02273   -2.41116    0.50000
        6.00000   -1.02273   -2.86037    0.50000
        7.00000   -1.02273   -3.30959    0.50000
        8.00000   -1.02273   -3.75881    0.50000
        9.00000   -1.02273   -4.20804    0.50000
       10.00000   -1.02273   -4.65726    0.50000
       11.00000   -1.02273   -5.10648    0.50000
        """)
        L_required = cls.str2matrix("""
       0.89876   0.19482
       0.93394   0.12974
       0.90213   0.10386
       0.87651   0.17128
       0.31558   0.87647
       0.25113   0.77349
       0.19801   0.71468
       0.30786   0.65933
        """)
        return A, table_required, L_required

    def test_orthomax(self):
        """
        Quartimax example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=0, return_gradient=True)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
         0.00000   -0.72073   -0.65498    1.00000
         1.00000   -0.88561   -0.34614    2.00000
         2.00000   -1.01992   -1.07152    1.00000
         3.00000   -1.02237   -1.51373    0.50000
         4.00000   -1.02269   -1.96205    0.50000
         5.00000   -1.02273   -2.41116    0.50000
         6.00000   -1.02273   -2.86037    0.50000
         7.00000   -1.02273   -3.30959    0.50000
         8.00000   -1.02273   -3.75881    0.50000
         9.00000   -1.02273   -4.20804    0.50000
        10.00000   -1.02273   -4.65726    0.50000
        11.00000   -1.02273   -5.10648    0.50000
        """)
        L_required = self.str2matrix("""
        0.89876   0.19482
        0.93394   0.12974
        0.90213   0.10386
        0.87651   0.17128
        0.31558   0.87647
        0.25113   0.77349
        0.19801   0.71468
        0.30786   0.65933
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # oblimin criterion gives same result

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(A, vgQ=vgQ,
                                          rotation_method="orthogonal")
        assert (np.allclose(L, L_oblimin, atol=1e-05))
        # derivative free quartimax
        out = self.get_quartimax_example_derivative_free()
        A, table_required, L_required = out

        def ff(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=0, return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

    def test_equivalence_orthomax_oblimin(self):
        """
        These criteria should be equivalent when restricted to orthogonal
        rotation.
        See Hartman 1976 page 299.
        """
        A = self.get_A()
        gamma = 0  # quartimax

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=gamma, return_gradient=True)

        L_orthomax, phi, T, table = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=gamma, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(A, vgQ=vgQ,
                                          rotation_method="orthogonal")
        assert (np.allclose(L_orthomax, L_oblimin, atol=1e-05))
        gamma = 1  # varimax

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=gamma, return_gradient=True)

        L_orthomax, phi, T, table = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=gamma, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")
        assert (np.allclose(L_orthomax, L_oblimin, atol=1e-05))

    def test_orthogonal_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
        0.00000   0.05925  -0.61244   1.00000
        1.00000   0.05444  -1.14701   0.12500
        2.00000   0.05403  -1.68194   0.12500
        3.00000   0.05399  -2.21689   0.12500
        4.00000   0.05399  -2.75185   0.12500
        5.00000   0.05399  -3.28681   0.12500
        6.00000   0.05399  -3.82176   0.12500
        7.00000   0.05399  -4.35672   0.12500
        8.00000   0.05399  -4.89168   0.12500
        9.00000   0.05399  -5.42664   0.12500
        """)
        L_required = self.str2matrix("""
        0.84168  -0.37053
        0.83191  -0.44386
        0.79096  -0.44611
        0.80985  -0.37650
        0.77040   0.52371
        0.65774   0.47826
        0.58020   0.46189
        0.63656   0.35255
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

        def ff(L=None, A=None, T=None):
            return ff_target(H, L=L, A=A, T=T)

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")

        def ff(L=None, A=None, T=None):
            return ff_target(H, L=L, A=A, T=T, rotation_method="oblique")

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

    def test_orthogonal_partial_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)
        W = self.str2matrix("""
        1 0
        0 1
        0 0
        1 1
        1 0
        1 0
        0 1
        1 0
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_partial_target(H, W, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
         0.00000    0.02559   -0.84194    1.00000
         1.00000    0.02203   -1.27116    0.25000
         2.00000    0.02154   -1.71198    0.25000
         3.00000    0.02148   -2.15713    0.25000
         4.00000    0.02147   -2.60385    0.25000
         5.00000    0.02147   -3.05114    0.25000
         6.00000    0.02147   -3.49863    0.25000
         7.00000    0.02147   -3.94619    0.25000
         8.00000    0.02147   -4.39377    0.25000
         9.00000    0.02147   -4.84137    0.25000
        10.00000    0.02147   -5.28897    0.25000
        """)
        L_required = self.str2matrix("""
        0.84526  -0.36228
        0.83621  -0.43571
        0.79528  -0.43836
        0.81349  -0.36857
        0.76525   0.53122
        0.65303   0.48467
        0.57565   0.46754
        0.63308   0.35876
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

        def ff(L=None, A=None, T=None):
            return ff_partial_target(H, W, L=L, A=A, T=T)

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

    def test_oblimin(self):
        # quartimin
        A, table_required, L_required = self.get_quartimin_example()

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimin derivative free

        def ff(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="oblique", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L_required, atol=1e-05))
        assert (np.allclose(table, table_required, atol=1e-05))
        # biquartimin
        A, table_required, L_required = self.get_biquartimin_example()

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=1 / 2, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimin derivative free
        out = self.get_biquartimin_example_derivative_free()
        A, table_required, L_required = out

        def ff(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=1 / 2, rotation_method="oblique", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L_required, atol=1e-05))
        assert (np.allclose(table, table_required, atol=1e-05))

    def test_CF(self):
        # quartimax
        out = self.get_quartimax_example_derivative_free()
        A, table_required, L_required = out

        def vgQ(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=0, rotation_method="orthogonal", return_gradient=True)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimax derivative free

        def ff(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=0, rotation_method="orthogonal", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L_required, atol=1e-05))
        # varimax
        p, k = A.shape

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=1, return_gradient=True)

        L_vm, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=1 / p, rotation_method="orthogonal", return_gradient=True)

        L_CF, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")

        def ff(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=1 / p, rotation_method="orthogonal", return_gradient=False)

        L_CF_df, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L_vm, L_CF, atol=1e-05))
        assert (np.allclose(L_CF, L_CF_df, atol=1e-05))


def test_rotate_factors_equamax():
    # equamax is orthomax with gamma = k / 2 (Crawford-Ferguson with
    # kappa = k / (2 p)); with k = 2 it is varimax
    A = np.array(
        [
            [0.830, -0.396],
            [0.818, -0.469],
            [0.777, -0.470],
            [0.798, -0.401],
            [0.786, 0.500],
            [0.672, 0.458],
            [0.594, 0.444],
            [0.647, 0.333],
        ]
    )
    # R 4.6.2: stats::varimax(A, normalize = FALSE, eps = 1e-14)$loadings
    varimax = np.array(
        [
            [0.8860607244, 0.2461958421],
            [0.9249343029, 0.1832526543],
            [0.8946638715, 0.1555813518],
            [0.8652051817, 0.2214158837],
            [0.2646361952, 0.8931761776],
            [0.2062177053, 0.7866525650],
            [0.1565722477, 0.7248842192],
            [0.2694237972, 0.6759503070],
        ]
    )
    L, T = rotate_factors(A, "equamax", tol=1e-7)
    # GPA stops at a projected gradient norm of 1e-7, so the loadings are
    # accurate to about 1e-7
    np.testing.assert_allclose(L, varimax, atol=1e-6)
    # k = 3: unrotated maximum likelihood loadings of 12 of the 24
    # psychological tests of Harman (1976), R 4.6.2:
    # factanal(covmat = Harman74.cor$cov[c(1:8, 10:13), c(1:8, 10:13)],
    # factors = 3, rotation = "none", n.obs = 145), rounded to 6 decimals
    A = np.array(
        [
            [0.533920, 0.021689, 0.515228],
            [0.311498, -0.040654, 0.290004],
            [0.371682, -0.170958, 0.477645],
            [0.448598, -0.106962, 0.325092],
            [0.735752, -0.180715, -0.146433],
            [0.737169, -0.341571, -0.125117],
            [0.780252, -0.333125, -0.205189],
            [0.714238, -0.138575, 0.000351],
            [0.502391, 0.605858, -0.307984],
            [0.530734, 0.371486, 0.002790],
            [0.471127, 0.592617, 0.082140],
            [0.632183, 0.327187, 0.285625],
        ]
    )
    # orthomax with gamma = 3 / 2 by Kaiser's pairwise planar rotations in R,
    # an algorithm other than GPA: for columns x, y with u = x^2 - y^2,
    # v = 2xy, A = sum(u), B = sum(v), C = sum(u^2 - v^2), D = 2 sum(uv),
    # rotate by phi = atan2(D - 2 gamma A B / p, C - gamma (A^2 - B^2) / p) / 4
    # (Harman 1976, ch. 14), sweeping until every |phi| < 1e-15
    equamax = np.array(
        [
            [0.2232028921, 0.1736719062, 0.6863085378],
            [0.1615830149, 0.0578222615, 0.3915783282],
            [0.2098886969, -0.0615406419, 0.5896425843],
            [0.2904130625, 0.0600448720, 0.4800215724],
            [0.7185648503, 0.2273815673, 0.1655104799],
            [0.7955329408, 0.0863406233, 0.1881908157],
            [0.8529441638, 0.1299608063, 0.1321530062],
            [0.6282288359, 0.2242700842, 0.2904660626],
            [0.1859641648, 0.8196285460, -0.0891131489],
            [0.2200061246, 0.5718284199, 0.2104703647],
            [0.0309777528, 0.7167135065, 0.2554695029],
            [0.2223374672, 0.5271208223, 0.5108796418],
        ]
    )
    L, T = rotate_factors(A, "equamax", tol=1e-7)
    np.testing.assert_allclose(L, equamax, atol=1e-6)
    np.testing.assert_allclose(L, A @ T, rtol=1e-12)
    # stationarity: with the gradient G = -L o (L^2 - gamma / p colsum(L^2))
    # of the orthomax criterion at gamma = k / 2, T' A' G is symmetric
    p, k = A.shape
    grad = -L * (L**2 - k / 2 / p * np.sum(L**2, axis=0))
    M = T.T @ A.T @ grad
    np.testing.assert_allclose(M, M.T, atol=1e-6)


class TestWrappers(unittest.TestCase):
    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    def get_A(self):
        return self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)

    def get_H(self):
        return self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

    def get_W(self):
        return self.str2matrix("""
        1 0
        0 1
        0 0
        1 1
        1 0
        1 0
        0 1
        1 0
        """)

    def _test_template(self, method, *method_args, **algorithms):
        A = self.get_A()
        algorithm1 = "gpa" if "algorithm1" not in algorithms else algorithms[
            "algorithm1"]
        if "algorithm`" not in algorithms:
            algorithm2 = "gpa_der_free"
        else:
            algorithms["algorithm1"]
        L1, T1 = rotate_factors(A, method, *method_args, algorithm=algorithm1)
        L2, T2 = rotate_factors(A, method, *method_args, algorithm=algorithm2)
        assert (np.allclose(L1, L2, atol=1e-5))
        assert (np.allclose(T1, T2, atol=1e-5))

    def test_methods(self):
        """
        Quartimax derivative free example
        http://www.stat.ucla.edu/research/gpa
        """
        # orthomax, oblimin and CF are tested indirectly
        methods = ["quartimin", "biquartimin",
                   "quartimax", "biquartimax", "varimax", "equamax",
                   "parsimax", "parsimony",
                   "target", "partial_target"]
        for method in methods:
            method_args = []
            if method == "target":
                method_args = [self.get_H(), "orthogonal"]
                self._test_template(method, *method_args)
                method_args = [self.get_H(), "oblique"]
                self._test_template(method, *method_args)
                method_args = [self.get_H(), "orthogonal"]
                self._test_template(method, *method_args,
                                    algorithm2="analytic")
            elif method == "partial_target":
                method_args = [self.get_H(), self.get_W()]
            self._test_template(method, *method_args)
