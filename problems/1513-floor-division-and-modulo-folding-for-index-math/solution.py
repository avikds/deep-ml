def term_bounds(terms, ranges):
    vmin = terms.get("", 0)
    vmax = terms.get("", 0)

    for var, coeff in terms.items():
        if var == "" or coeff == 0:
            continue

        lo, hi = ranges[var]
        a = coeff * lo
        b = coeff * (hi - 1)

        vmin += min(a, b)
        vmax += max(a, b)

    return vmin, vmax


def fold_div(terms, c, ranges):
    if c <= 0:
        raise ValueError("c must be positive")

    quotient = {"": 0}
    remainder = {"": 0}

    for var, coeff in terms.items():
        coeff = int(coeff)

        if coeff % c == 0:
            quotient[var] = coeff // c
        elif var != "":
            remainder[var] = coeff
        else:
            remainder[""] = coeff

    lo, hi = term_bounds(remainder, ranges)

    if 0 <= lo and hi < c:
        return quotient, None

    return quotient, remainder


def fold_mod(terms, c, ranges):
    if c <= 0:
        raise ValueError("c must be positive")

    remainder = {}

    constant = int(terms.get("", 0))

    # Preserve surviving variables in input order.
    for var, coeff in terms.items():
        if var == "":
            continue

        coeff = int(coeff)

        if coeff % c != 0:
            remainder[var] = coeff

    # Always append the constant last.
    if constant % c != 0:
        remainder[""] = constant
    else:
        remainder[""] = 0

    lo, hi = term_bounds(remainder, ranges)
    exact = (0 <= lo and hi < c)

    return remainder, exact


def unflatten(shape, flat_terms, ranges):
    result = []

    for j in range(len(shape)):
        stride = 1

        for k in range(j + 1, len(shape)):
            stride *= shape[k]

        quotient, remainder = fold_div(
            flat_terms, stride, ranges
        )

        if remainder is not None:
            result.append("div/mod")
            continue

        mod_result, exact = fold_mod(
            quotient, shape[j], ranges
        )

        if exact:
            result.append(mod_result)
        else:
            result.append("div/mod")

    return result