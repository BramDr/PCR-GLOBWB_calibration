class iroot_fn:
    def __init__(self, feature, limits, weight, exponent, *args, **kwargs):
        self.feature = feature
        self.min, self.max = limits
        self.weight = weight
        self.exponent = exponent

    def __call__(self, x):
        x = (x - self.min) / (self.max - self.min)
        if (x < 0).any():
            raise ValueError(
                "Input x must be within the limits defined by min and max."
            )
        if (x > 1).any():
            raise ValueError(
                "Input x must be within the limits defined by min and max."
            )
        return self.weight * (1 - x ** (1 / self.exponent))

    @property
    def nparams(self):
        return 1

    def __repr__(self):
        return f"{self.weight:.2f}*(1-{self.feature}**(1/{self.exponent:.2f})) [{self.min:.2f}, {self.max:.2f}]"
