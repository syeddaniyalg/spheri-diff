import math


class IdentityCovariance:
    def apply(self, field):
        return field


class CompleteCovariance:
    def __init__(self, transform):
        self.transform = transform
        self.scale = transform.mode_variance()

    def remainder(self, field):
        return field - self.transform.band_limit(field)

    def remainder_adjoint(self, field):
        return field - self.transform.analysis_adjoint(self.transform.synthesis_adjoint(field))

    def apply(self, field):
        band = self.scale * self.transform.synthesise(self.transform.synthesis_adjoint(field))
        return band + self.remainder(self.remainder_adjoint(field))


class SpectralCovariance:
    def __init__(self, transform):
        self.transform = transform
        self.scale = 4.0 * math.pi / transform.coefficients

    def apply(self, field):
        return self.scale * self.transform.synthesise(self.transform.synthesis_adjoint(field))
