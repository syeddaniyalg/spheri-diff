import numpy as np


def diagonal_terms(values, sines):
    for order in range(1, values.shape[0]):
        factor = np.sqrt(1.0 + 0.5 / order)
        values[order, order] = factor * sines * values[order - 1, order - 1]


def first_off_diagonal_terms(values, points):
    for order in range(values.shape[0] - 1):
        values[order + 1, order] = np.sqrt(2.0 * order + 3.0) * points * values[order, order]


def recurrence_terms(values, points):
    degrees = values.shape[0]
    for order in range(degrees):
        for degree in range(order + 2, degrees):
            first = np.sqrt((4.0 * degree**2 - 1.0) / (degree**2 - order**2))
            second = np.sqrt(
                ((degree - 1.0) ** 2 - order**2) / (4.0 * (degree - 1.0) ** 2 - 1.0)
            )
            previous = values[degree - 1, order]
            before = values[degree - 2, order]
            values[degree, order] = first * (points * previous - second * before)


def diagonal_slopes(tables, sines, cosines):
    values, slopes, over_cosines = tables
    for order in range(1, values.shape[0]):
        factor = np.sqrt(1.0 + 0.5 / order)
        values[order, order] = factor * cosines * values[order - 1, order - 1]
        slopes[order, order] = factor * (cosines * slopes[order - 1, order - 1] - sines * values[order - 1, order - 1])
        over_cosines[order, order] = factor * values[order - 1, order - 1]


def first_off_diagonal_slopes(tables, sines, cosines):
    values, slopes, over_cosines = tables
    for order in range(values.shape[0] - 1):
        factor = np.sqrt(2.0 * order + 3.0)
        values[order + 1, order] = factor * sines * values[order, order]
        slopes[order + 1, order] = factor * (cosines * values[order, order] + sines * slopes[order, order])
        over_cosines[order + 1, order] = factor * sines * over_cosines[order, order]


def recurrence_slopes(tables, sines, cosines):
    values, slopes, over_cosines = tables
    degrees = values.shape[0]
    for order in range(degrees):
        for degree in range(order + 2, degrees):
            first = np.sqrt((4.0 * degree**2 - 1.0) / (degree**2 - order**2))
            second = np.sqrt(((degree - 1.0) ** 2 - order**2) / (4.0 * (degree - 1.0) ** 2 - 1.0))
            values[degree, order] = first * (sines * values[degree - 1, order] - second * values[degree - 2, order])
            slope = cosines * values[degree - 1, order] + sines * slopes[degree - 1, order] - second * slopes[degree - 2, order]
            slopes[degree, order] = first * slope
            over_cosines[degree, order] = first * (sines * over_cosines[degree - 1, order] - second * over_cosines[degree - 2, order])


def legendre_with_slopes(degrees, latitudes):
    sines, cosines = np.sin(latitudes), np.cos(latitudes)
    tables = tuple(np.zeros((degrees, degrees, len(latitudes))) for _ in range(3))
    tables[0][0, 0] = 1.0 / np.sqrt(4.0 * np.pi)
    diagonal_slopes(tables, sines, cosines)
    first_off_diagonal_slopes(tables, sines, cosines)
    recurrence_slopes(tables, sines, cosines)
    return tables


def normalised_legendre(degrees, points):
    sines = np.sqrt(np.clip(1.0 - points**2, 0.0, None))
    values = np.zeros((degrees, degrees, len(points)))
    values[0, 0] = 1.0 / np.sqrt(4.0 * np.pi)
    diagonal_terms(values, sines)
    first_off_diagonal_terms(values, points)
    recurrence_terms(values, points)
    return values
