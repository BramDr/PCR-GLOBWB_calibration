class combined_fn:
    def __init__(self, classes, features, limits, weights, exponents, bases):
        assert len(classes) == len(
            features
        ), "Number of classes and features must match."
        assert len(classes) == len(
            limits
        ), "Number of classes and limits must match."
        assert len(classes) == len(
            weights
        ), "Number of classes and weights must match."
        assert len(classes) == len(
            exponents
        ), "Number of classes and exponents must match."
        assert len(classes) == len(
            bases
        ), "Number of classes and bases must match."

        self.fns = [
            c(feature=f, limits=l, weight=w, exponent=e, base=b)
            for c, f, l, w, e, b in zip(
                classes, features, limits, weights, exponents, bases
            )
        ]

    def __call__(self, xs):
        assert len(xs) == len(
            self.fns
        ), "Number of inputs must match number of functions."
        result = 0
        for x, fn in zip(xs, self.fns):
            result += fn(x)
        return result

    def __repr__(self):
        result = ""
        for fn in self.fns:
            result += f"{fn} + "
        result = result[:-3]
        return result

    @property
    def features(self):
        return [fn.feature for fn in self.fns]
