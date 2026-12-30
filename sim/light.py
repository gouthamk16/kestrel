"""Turns a 360 degree room photo into the image-based light MuJoCo's Filament renderer reads (KTX, prefiltered for roughness)."""

import struct

import numpy as np
from scipy.ndimage import map_coordinates

MIP_LEVELS = 5  # sharp reflections in the first, fully rough ones in the last
REFLECTION_SAMPLES = 96  # rays per texel
GOLDEN_ANGLE = 2.39996  # spreads the rays evenly round the axis
WORKING_ROWS = 32  # of the small photo that the diffuse light is worked out from

# From the KTX and OpenGL standards.
KTX_IDENTIFIER = b"\xabKTX 11\xbb\r\n\x1a\n"
NATIVE_BYTE_ORDER = 0x04030201
GL_RGB = 0x1907
GL_R11F_G11F_B10F = 0x8C3A
GL_UNSIGNED_INT_10F_11F_11F_REV = 0x8C3A


# ---- photo ----
def sample(image, directions):
    """Colour seen along directions (x forward, y left, z up). The middle of the picture is +x."""
    height, width, _ = image.shape
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    x, y, z = (directions[..., axis] for axis in range(3))
    column = (0.5 - np.arctan2(y, x) / (2 * np.pi)) * width - 0.5
    row = np.arccos(np.clip(z, -1, 1)) / np.pi * height - 0.5
    coordinates = [np.clip(row, 0, height - 1), column]
    return np.stack(
        [
            map_coordinates(image[..., channel], coordinates, order=1, mode="grid-wrap")
            for channel in range(3)
        ],
        -1,
    )


def halved_sizes(image):
    """The image and ever smaller copies of it, each half as large as the one before."""
    sizes = [image]
    while sizes[-1].shape[0] > 16:
        last = sizes[-1]
        last = last[: last.shape[0] // 2 * 2, : last.shape[1] // 2 * 2]
        top_left, bottom_left = last[::2, ::2], last[1::2, ::2]
        top_right, bottom_right = last[::2, 1::2], last[1::2, 1::2]
        sizes.append((top_left + bottom_left + top_right + bottom_right) / 4)
    return sizes


# ---- cube map ----
def cube_directions(size):
    """Texel directions of the six cube faces in Filament's y-up frame."""
    ticks = (np.arange(size) + 0.5) / size * 2 - 1
    s, t = np.meshgrid(ticks, ticks)
    one = np.ones_like(s)
    faces = (
        (one, -t, -s),
        (-one, -t, s),
        (s, one, t),
        (s, -one, -t),
        (s, -t, one),
        (-s, -t, -one),
    )
    return np.stack([np.stack(face, -1) for face in faces])


def to_world(directions):
    """Filament's y-up directions in our z-up frame."""
    return np.stack([directions[..., 0], -directions[..., 2], directions[..., 1]], -1)


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def blurred_reflection(source, normals, alpha):
    """What a rough surface mirrors, looking straight at it: a GGX lobe around each normal."""
    up = np.where(np.abs(normals[..., 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0])
    tangent = _unit(np.cross(up, normals))
    bitangent = np.cross(normals, tangent)

    u = (np.arange(REFLECTION_SAMPLES) + 0.5) / REFLECTION_SAMPLES
    angles = np.arange(REFLECTION_SAMPLES) * GOLDEN_ANGLE
    cosines = np.sqrt((1 - u) / (1 + (alpha * alpha - 1) * u))
    sines = np.sqrt(1 - cosines**2)
    total, total_weight = 0, 0
    for cosine, sine, angle in zip(cosines, sines, angles):
        half_vector = (
            tangent * (sine * np.cos(angle)) + bitangent * (sine * np.sin(angle)) + normals * cosine
        )
        light = 2 * cosine * half_vector - normals
        weight = 2 * cosine * cosine - 1
        if weight > 0:
            total = total + sample(source, light) * weight
            total_weight += weight
    return total / total_weight


def reflection_mips(sizes, size):
    """One cube map per roughness, each half the size of the one before."""

    def with_rows(rows):
        return min(sizes, key=lambda image: abs(image.shape[0] - rows))

    mips = []
    for level in range(MIP_LEVELS):
        normals = _unit(to_world(cube_directions(size >> level).astype(np.float32)))
        if level == 0:
            mips.append(sample(with_rows(2 * size), normals))
            continue
        roughness = 1 - np.sqrt(1 - level / (MIP_LEVELS - 1))
        alpha = roughness**2
        # The rougher, the smaller the photo it can be sampled from without noise.
        source = with_rows(max(16, size / (4 * alpha * size / 16 + 1)))
        mips.append(blurred_reflection(source, normals, alpha))
    return mips


# ---- diffuse light ----
def harmonics(n):
    """The nine spherical harmonics Filament uses, unscaled, for unit directions."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones(len(n)), y, z, x, y * x, y * z, 3 * z**2 - 1, z * x, x**2 - y**2], 1)


def diffuse_light(image):
    """Light on a matt surface as harmonics: nine coefficients for each colour."""
    height, width = image.shape[:2]
    polar = (np.arange(height) + 0.5) / height * np.pi
    azimuth = np.pi - (np.arange(width) + 0.5) / width * 2 * np.pi
    polar, azimuth = np.meshgrid(polar, azimuth, indexing="ij")
    directions = np.stack(
        [np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)], -1
    ).reshape(-1, 3)
    solid_angle = (np.sin(polar) * np.pi / height * 2 * np.pi / width).ravel()

    normals = _unit(cube_directions(6).reshape(-1, 3))
    facing = np.clip(to_world(normals) @ directions.T, 0, None)
    irradiance = (facing * solid_angle) @ image.reshape(-1, 3) / np.pi
    return np.linalg.lstsq(harmonics(normals), irradiance, rcond=None)[0]


# ---- file ----
def pack(colors):
    """Linear RGB to GL_R11F_G11F_B10F."""

    def small_float(channel, mantissa_bits):
        half = np.clip(colors[..., channel], 0, 6e4).astype(np.float16)
        return half.view(np.uint16).astype(np.uint32) >> (10 - mantissa_bits)

    return small_float(0, 6) | small_float(1, 6) << 11 | small_float(2, 5) << 22


def write_ktx(image, path, size):
    """Write the light of a linear panorama. size: of a cube face, in texels."""
    sizes = halved_sizes(image)
    mips = reflection_mips(sizes, size)
    small = min(sizes, key=lambda copy: abs(copy.shape[0] - WORKING_ROWS))
    coefficients = "".join("%.6g %.6g %.6g\n" % tuple(row) for row in diffuse_light(small))

    metadata = b"sh\0" + coefficients.encode() + b"\0"
    metadata = struct.pack("<I", len(metadata)) + metadata
    metadata += b"\0" * (-len(metadata) % 4)
    header = struct.pack(
        "<13I",
        NATIVE_BYTE_ORDER,
        GL_UNSIGNED_INT_10F_11F_11F_REV,
        1,  # type size
        GL_RGB,
        GL_R11F_G11F_B10F,
        GL_R11F_G11F_B10F,
        size,
        size,
        0,  # depth
        0,  # array elements
        6,  # faces
        MIP_LEVELS,
        len(metadata),
    )
    with open(path, "wb") as file:
        file.write(KTX_IDENTIFIER + header + metadata)
        for mip in mips:
            texels = pack(mip)
            file.write(struct.pack("<I", texels[0].nbytes) + texels.astype("<u4").tobytes())
