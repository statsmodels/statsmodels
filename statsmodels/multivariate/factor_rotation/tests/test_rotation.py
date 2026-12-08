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


def test_promax():
    from statsmodels.multivariate.factor_rotation import promax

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
    # R 4.6.2: the body of stats::promax(A, m = k) with
    # varimax(x, normalize = FALSE, eps = 1e-14) in place of varimax(x).
    # T = t(solve(rotmat)) is the rotation matrix in the convention
    # L = A inv(T)' of rotate_factors, and pattern is the loadings matrix.
    expected = {
        4: (
            [[0.8787873659, 0.8380690291], [-0.4772135429, 0.5455642056]],
            [
                [0.8923332707, 0.0546837957],
                [0.9544596718, -0.0247797020],
                [0.9299762412, -0.0480287064],
                [0.8772455751, 0.0323215283],
                [0.0111203699, 0.9262095752],
                [-0.0195781229, 0.8223726007],
                [-0.0546270133, 0.7660532806],
                [0.0840406395, 0.6838889493],
            ],
        ),
        3: (
            [[0.8736146785, 0.8305512581], [-0.4866183243, 0.5569421941]],
            [
                [0.8882312613, 0.0650509306],
                [0.9487971838, -0.0131035220],
                [0.9240933279, -0.0364835947],
                [0.8728847093, 0.0426645616],
                [0.0252392204, 0.9198115578],
                [-0.0068791099, 0.8163369626],
                [-0.0425962553, 0.7599924841],
                [0.0940458990, 0.6800785823],
            ],
        ),
        2: (
            [[0.8531948393, 0.8014276744], [-0.5215923372, 0.5980917009]],
            [
                [0.8766294122, 0.1023976488],
                [0.9319205002, 0.0285618270],
                [0.9063682586, 0.0046058795],
                [0.8603289950, 0.0798222265],
                [0.0747449047, 0.9011768074],
                [0.0375562581, 0.7985214571],
                [-0.0006112385, 0.7418280208],
                [0.1293643997, 0.6695887588],
            ],
        ),
    }
    for k, (T_expected, pattern) in expected.items():
        L, T = promax(A, k)
        # promax starts from varimax at the default tol of 1e-5 of GPA
        np.testing.assert_allclose(T, T_expected, atol=1e-5)
        np.testing.assert_allclose(L, pattern, atol=1e-5)
        # L = A inv(T)', and L T'T = A T is the structure matrix
        np.testing.assert_allclose(L, A @ np.linalg.inv(T).T, rtol=1e-10)
        np.testing.assert_allclose(L @ T.T @ T, A @ T, rtol=1e-10)
    # the default power is 4
    L, T = promax(A)
    np.testing.assert_allclose(T, expected[4][0], atol=1e-5)
    # the columns of T have unit length: T'T is the factor correlation matrix
    np.testing.assert_allclose(np.sum(T**2, axis=0), np.ones(2), rtol=1e-12)
    # A is array_like
    L_list, T_list = promax(A.tolist())
    np.testing.assert_allclose(T_list, T, rtol=1e-12)
    with np.testing.assert_raises_regex(ValueError, "k must be positive"):
        promax(A, 0)
    with np.testing.assert_raises_regex(TypeError, "k must be float_like"):
        promax(A, True)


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
