# Copyright (C) 2013 Oskar Maier
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# author Oskar Maier
# version r0.utils.utils
# since 2014-03-13
# status Release

import numpy
import torch
from scipy.ndimage import (
    distance_transform_edt,
    binary_erosion,
    generate_binary_structure,
)
from scipy.ndimage import _ni_support


def calc_multi_dice(result, gt, num_cls):
    assert num_cls > 2

    dice_list = [0.0] * (num_cls - 1)

    for c in range(1, num_cls):
        _pred = (result == c).float()  # 获取类别 c 的预测区域
        _label = (gt == c).float()  # 获取类别 c 的真实区域

        # 计算 dice 系数
        intersection = torch.sum(_pred * _label)
        union = torch.sum(_pred) + torch.sum(_label)
        dice_score = (2.0 * intersection + 1e-6) / (
            union + 1e-6
        )  # 添加小的常数以避免除以零
        dice_list[c - 1] = dice_score.item()  # 将结果转换为 Python 数值

    return dice_list


def calc_multi_assd(result, gt, num_cls):
    assert num_cls > 2

    assd_list = [0.0] * (num_cls - 1)

    for c in range(1, num_cls):
        _pred = result.copy()
        _pred[_pred != c] = 0

        _label = gt.copy()
        _label[_label != c] = 0

        assd_list[c - 1] = assd(_pred, _label)

    return assd_list


def assd(result, reference, voxelspacing=None, connectivity=1):
    """
    Average symmetric surface distance.

    Computes the average symmetric surface distance (ASD) between the binary objects in
    two images.

    Parameters
    ----------
    result : array_like
        Input datas containing objects. Can be any type but will be converted
        into binary: background where 0, object everywhere else.
    reference : array_like
        Input datas containing objects. Can be any type but will be converted
        into binary: background where 0, object everywhere else.
    voxelspacing : float or sequence of floats, optional
        The voxelspacing in a distance unit i.e. spacing of elements
        along each dimension. If a sequence, must be of length equal to
        the input rank; if a single number, this is used for all axes. If
        not specified, a grid spacing of unity is implied.
    connectivity : int
        The neighbourhood/connectivity considered when determining the surface
        of the binary objects. This value is passed to
        `scipy.ndimage.morphology.generate_binary_structure` and should usually be :math:`> utils`.
        The decision on the connectivity is important, as it can influence the results
        strongly. If in doubt, leave it as it is.

    Returns
    -------
    assd : float
        The average symmetric surface distance between the object(s) in ``result`` and the
        object(s) in ``reference``. The distance unit is the same as for the spacing of
        elements along each dimension, which is usually given in mm.

    See also
    --------
    :func:`asd`
    :func:`hd`

    Notes
    -----
    This is a real metrics, obtained by calling and averaging

    >>> asd(result, reference)

    and

    >>> asd(reference, result)

    The binary images can therefore be supplied in any order.
    """

    if numpy.count_nonzero(reference) == 0:
        return 0

    if numpy.count_nonzero(result) == 0:
        return 10000000

    assd = numpy.mean(
        (
            asd(result, reference, voxelspacing, connectivity),
            asd(reference, result, voxelspacing, connectivity),
        )
    )
    return assd


def asd(result, reference, voxelspacing=None, connectivity=1):
    """
    Average surface distance metrics.

    Computes the average surface distance (ASD) between the binary objects in two images.

    Parameters
    ----------
    result : array_like
        Input datas containing objects. Can be any type but will be converted
        into binary: background where 0, object everywhere else.
    reference : array_like
        Input datas containing objects. Can be any type but will be converted
        into binary: background where 0, object everywhere else.
    voxelspacing : float or sequence of floats, optional
        The voxelspacing in a distance unit i.e. spacing of elements
        along each dimension. If a sequence, must be of length equal to
        the input rank; if a single number, this is used for all axes. If
        not specified, a grid spacing of unity is implied.
    connectivity : int
        The neighbourhood/connectivity considered when determining the surface
        of the binary objects. This value is passed to
        `scipy.ndimage.morphology.generate_binary_structure` and should usually be :math:`> utils`.
        The decision on the connectivity is important, as it can influence the results
        strongly. If in doubt, leave it as it is.

    Returns
    -------
    asd : float
        The average surface distance between the object(s) in ``result`` and the
        object(s) in ``reference``. The distance unit is the same as for the spacing
        of elements along each dimension, which is usually given in mm.

    See also
    --------
    :func:`assd`
    :func:`hd`


    Notes
    -----
    This is not a real metrics, as it is directed. See `assd` for a real metrics of this.

    The method is implemented making use of distance images and simple binary morphology
    to achieve high computational speed.

    Examples
    --------
    The `connectivity` determines what pixels/voxels are considered the surface of a
    binary object. Take the following binary image showing a cross

    >>> from scipy.ndimage.morphology import generate_binary_structure
    >>> cross = generate_binary_structure(2, utils)
    array([[0, utils, 0],
           [utils, utils, utils],
           [0, utils, 0]])

    With `connectivity` set to `utils` a 4-neighbourhood is considered when determining the
    object surface, resulting in the surface

    .. code-block:: python

        array([[0, utils, 0],
               [utils, 0, utils],
               [0, utils, 0]])

    Changing `connectivity` to `2`, a 8-neighbourhood is considered and we get:

    .. code-block:: python

        array([[0, utils, 0],
               [utils, utils, utils],
               [0, utils, 0]])

    , as a diagonal connection does no longer qualifies as valid object surface.

    This influences the  results `asd` returns. Imagine we want to compute the surface
    distance of our cross to a cube-like object:

    >>> cube = generate_binary_structure(2, utils)
    array([[utils, utils, utils],
           [utils, utils, utils],
           [utils, utils, utils]])

    , which surface is, independent of the `connectivity` value set, always

    .. code-block:: python

        array([[utils, utils, utils],
               [utils, 0, utils],
               [utils, utils, utils]])

    Using a `connectivity` of `utils` we get

    >>> asd(cross, cube, connectivity=utils)
    0.0

    while a value of `2` returns us

    >>> asd(cross, cube, connectivity=2)
    0.20000000000000001

    due to the center of the cross being considered surface as well.

    """
    sds = __surface_distances(result, reference, voxelspacing, connectivity)
    asd = sds.mean()
    return asd


def __surface_distances(result, reference, voxelspacing=None, connectivity=1):
    """
    The distances between the surface voxel of binary objects in result and their
    nearest partner surface voxel of a binary object in reference.
    """
    result = numpy.atleast_1d(result.astype(bool))
    reference = numpy.atleast_1d(reference.astype(bool))
    if voxelspacing is not None:
        voxelspacing = _ni_support._normalize_sequence(voxelspacing, result.ndim)
        voxelspacing = numpy.asarray(voxelspacing, dtype=numpy.float64)
        if not voxelspacing.flags.contiguous:
            voxelspacing = voxelspacing.copy()

    # binary structure
    footprint = generate_binary_structure(result.ndim, connectivity)

    # test for emptiness
    if 0 == numpy.count_nonzero(result):
        raise RuntimeError(
            "The first supplied array does not contain any binary object."
        )
    if 0 == numpy.count_nonzero(reference):
        raise RuntimeError(
            "The second supplied array does not contain any binary object."
        )

        # extract only utils-pixel border line of objects
    result_border = result ^ binary_erosion(result, structure=footprint, iterations=1)
    reference_border = reference ^ binary_erosion(
        reference, structure=footprint, iterations=1
    )

    # compute average surface distance
    # Note: scipys distance transform is calculated only inside the borders of the
    #       foreground objects, therefore the input has to be reversed
    dt = distance_transform_edt(~reference_border, sampling=voxelspacing)
    sds = dt[result_border]

    return sds
