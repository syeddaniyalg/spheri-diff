import numpy as np

from .legendre import legendre_with_slopes, normalised_legendre


def coefficient_index(degree, order):
    return degree * degree + degree + order


def fill_degree(matrix, degree, legendre, phi):
    matrix[:, :, coefficient_index(degree, 0)] = legendre[degree, 0][:, None]
    for order in range(1, degree + 1):
        scaled = np.sqrt(2.0) * legendre[degree, order][:, None]
        matrix[:, :, coefficient_index(degree, order)] = scaled * np.cos(order * phi)[None, :]
        matrix[:, :, coefficient_index(degree, -order)] = scaled * np.sin(order * phi)[None, :]


def harmonics_of_degree(legendre, phi, degree):
    columns = [np.sqrt(2.0) * legendre[degree, order][:, None] * np.sin(order * phi)[None, :] for order in range(degree, 0, -1)]
    columns.append(np.broadcast_to(legendre[degree, 0][:, None], (legendre.shape[-1], len(phi))))
    columns += [np.sqrt(2.0) * legendre[degree, order][:, None] * np.cos(order * phi)[None, :] for order in range(1, degree + 1)]
    return np.stack(columns, axis=-1).reshape(-1, 2 * degree + 1)


def fill_gradient_degree(east, north, degree, tables, phi):
    _, slopes, over_cosines = tables
    north[:, :, coefficient_index(degree, 0)] = slopes[degree, 0][:, None]
    for order in range(1, degree + 1):
        slope = np.sqrt(2.0) * slopes[degree, order][:, None]
        ratio = np.sqrt(2.0) * order * over_cosines[degree, order][:, None]
        north[:, :, coefficient_index(degree, order)] = slope * np.cos(order * phi)[None, :]
        north[:, :, coefficient_index(degree, -order)] = slope * np.sin(order * phi)[None, :]
        east[:, :, coefficient_index(degree, order)] = -ratio * np.sin(order * phi)[None, :]
        east[:, :, coefficient_index(degree, -order)] = ratio * np.cos(order * phi)[None, :]


def gradient_harmonics(latitudes, longitudes, degrees):
    tables = legendre_with_slopes(degrees, np.radians(latitudes))
    phi = np.radians(longitudes)
    shape = (len(latitudes), len(longitudes), degrees * degrees)
    east, north = np.zeros(shape), np.zeros(shape)
    for degree in range(degrees):
        fill_gradient_degree(east, north, degree, tables, phi)
    return east.reshape(-1, degrees * degrees), north.reshape(-1, degrees * degrees)


def real_harmonics(latitudes, longitudes, degrees):
    sines = np.sin(np.radians(latitudes))
    legendre = normalised_legendre(degrees, sines)
    phi = np.radians(longitudes)
    matrix = np.zeros((len(latitudes), len(longitudes), degrees * degrees))
    for degree in range(degrees):
        fill_degree(matrix, degree, legendre, phi)
    return matrix.reshape(-1, degrees * degrees)
