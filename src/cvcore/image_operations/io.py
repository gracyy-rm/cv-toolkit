from pathlib import Path
import cv2
import numpy as np


# load_image()

def load_image(image_path,mode='color'):
    """
    Loads an image from a file path and converts it to the proper color space.

    Args:
        image_path : str or pathlib.Path
            Path to the local image file.
        mode(str):How to load the image('color', 'grayscale, or 'unchanged')

    Returns:
        np.ndarray: The loaded image as a Numpy array.
    """
    mode_map={
        "color":cv2.IMREAD_COLOR,
        "grayscale":cv2.IMREAD_GRAYSCALE,
        "unchanged":cv2.IMREAD_UNCHANGED
    
    }

    if mode not in mode_map:
        raise ValueError(f"Invalid mode {mode}. Choose from : {list(mode_map.keys())}")
    from pathlib import Path

    if not isinstance(image_path, (str, Path)):
        raise TypeError(
            "image_path must be a string or pathlib.Path object.")
    
    string_path=str(image_path)
    image=cv2.imread(string_path, mode_map[mode])

    if image is None:
        raise FileNotFoundError(f"Could not open or find the image at: {string_path}")
    if mode == "color":
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    elif mode == "unchanged" and image.ndim == 3 and image.shape[2] == 4:
        image=cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    elif mode == "unchanged" and image.ndim == 3 and image.shape[2] == 3:
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return image
'''Summary of what happens by default:
Default Mode: "color"

Default Channel Order Matrix: RGB

Default Matrix Dimensions: 3D array (Height, Width, 3)
'''


# save_image()

def save_image(image_path,image):
    """
    Saves a Numpy image array to a file path, handling color space and data types.
    Float images are expected in the range 0-1 and are scaled to 0-255.

    Args:
        image_path (str or pathlib.Path): The path to save the image to.
        image (np.ndarray): The image array to save.(supports unit8 or float32)
    
    Returns:
        bool: True if the image waas successfully saved.
    
    """
    if not isinstance(image_path, (str,Path)):
        raise TypeError("image_path must be a string or pathlib.Path object.")
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a np.ndarray, but got {type(image)}")
    string_path=str(image_path)

    if np.issubdtype(image.dtype, np.floating):
        save_ready_image = (np.clip(image, 0.0, 1.0)*255.0).round().astype(np.uint8)
    else:
        save_ready_image=image.copy()
    if save_ready_image.ndim == 3:
        channels = save_ready_image.shape[-1]
        if channels == 3:
            save_ready_image = cv2.cvtColor(save_ready_image, cv2.COLOR_RGB2BGR)
        elif channels == 4:
            save_ready_image = cv2.cvtColor(save_ready_image, cv2.COLOR_RGBA2BGRA)
    success=cv2.imwrite(string_path, save_ready_image)
    if not success:
        raise IOError(f"Failed to write image to disk at: {string_path}")
    return True




# image_info()

def image_info(image):
    """
    Analyzes an image matrix and returns its core structural metadata.

    Args:
        image(np.ndarray): The image array to analyze.
    Returns:
         dict: A dictionary containing dimensions,channels,daata type, and pixel range.

    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a np.ndarray, but got {type(image)}")
    shape= image.shape
    height = shape[0]
    width = shape[1]
    if len(shape) == 2:
        channels = 1
    else:
        channels = shape[2]

    min_val = float(image.min())
    max_val = float(image.max())
    
    info_dict= {
        "height":height,
        "width":width,
        "channels":channels,
        "data_type":image.dtype,
        "min_value":min_val,
        "max_value":max_val,
        "size_bytes":image.nbytes
    
    
    }
    return info_dict

#convert_color()
def convert_color(
        image,
        src,
        dst
):
    """
    Convert an image from one color space to another.

    Parameters
    ----------
    image : np.ndarray

        Input image.

    src : str

        Source color space.

        Supported:

        "rgb"
        "bgr"
        "gray"
        "hsv"
        "lab"

    dst : str

        Target color space.

    Returns
    -------
    np.ndarray

        Converted image.

    Raises
    ------
    ValueError
        If conversion is unsupported or image shape is invalid.

    TypeError
        If input types are invalid.
    """

    # -----------------------------
    # Validate image
    # -----------------------------

    if image is None:
        raise ValueError(
            "Image cannot be None."
        )

    if not isinstance(image,np.ndarray):
        raise TypeError(
            f"Expected np.ndarray, got {type(image)}."
        )


    # -----------------------------
    # Validate spaces
    # -----------------------------

    if not isinstance(src,str):
        raise TypeError(
            "from_space must be a string."
        )

    if not isinstance(dst,str):
        raise TypeError(
            "to_space must be a string."
        )


    src=src.lower()
    dst=dst.lower()


    supported_spaces={

        "rgb",

        "bgr",

        "gray",

        "hsv",

        "lab"

    }


    if src not in supported_spaces:

        raise ValueError(

            f"Unsupported from_space "

            f"'{src}'."

        )


    if dst not in supported_spaces:

        raise ValueError(

            f"Unsupported to_space "

            f"'{dst}'."

        )


    # -----------------------------
    # Validate image dimensions
    # -----------------------------

    if src=="gray":

        if image.ndim != 2:

            raise ValueError(

                "Expected grayscale image "

                "with shape (H,W)."

            )

    else:

        if image.ndim != 3:

            raise ValueError(

                f"Expected {src} image "

                "with shape (H,W,3)."

            )

        if image.shape[2] != 3:

            raise ValueError(

                f"Expected 3 channels, "

                f"got {image.shape[2]}."

            )


    # -----------------------------
    # Same conversion
    # -----------------------------

    if src == dst:

        return image.copy()


    # -----------------------------
    # Conversion map
    # -----------------------------

    conversion_map={

        ("rgb","gray"):cv2.COLOR_RGB2GRAY,

        ("gray","rgb"):cv2.COLOR_GRAY2RGB,


        ("rgb","bgr"):cv2.COLOR_RGB2BGR,

        ("bgr","rgb"):cv2.COLOR_BGR2RGB,


        ("rgb","hsv"):cv2.COLOR_RGB2HSV,

        ("hsv","rgb"):cv2.COLOR_HSV2RGB,


        ("rgb","lab"):cv2.COLOR_RGB2LAB,

        ("lab","rgb"):cv2.COLOR_LAB2RGB,


        ("gray","bgr"):cv2.COLOR_GRAY2BGR,

        ("bgr","gray"):cv2.COLOR_BGR2GRAY,


        ("bgr","hsv"):cv2.COLOR_BGR2HSV,

        ("hsv","bgr"):cv2.COLOR_HSV2BGR,


        ("bgr","lab"):cv2.COLOR_BGR2LAB,

        ("lab","bgr"):cv2.COLOR_LAB2BGR,

    }


    key=(src,dst)


    if key not in conversion_map:

        raise ValueError(

            f"Conversion from "

            f"{src}"

            f" to "

            f"{dst}"

            f" is not supported."

        )


    converted_image=cv2.cvtColor(

        image,

        conversion_map[key]

    )


    return converted_image

# image_statistics



def image_statistics(image: np.ndarray) -> dict:
    """
    Compute intensity statistics for an image.

    The dark / bright pixel percentages use 50/255 and 205/255 of the data type's
    range (uint8: <50 and >205, uint16: scaled, float images in 0-1: scaled).

    Parameters
    ----------
    image : np.ndarray
        Input grayscale or color image.

    Returns
    -------
    dict
        Dictionary containing intensity-based image statistics.
    """

    # =========================
    # Input Validation
    # =========================

    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"'image' must be a NumPy array, got {type(image).__name__}."
        )

    if image.ndim not in (2, 3):
        raise ValueError(
            "'image' must be a 2D grayscale or 3D color image."
        )

    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(
            "Color image must have exactly 3 channels."
        )

    if image.size == 0:
        raise ValueError(
            "'image' cannot be empty."
        )

    # =========================
    # Convert to Grayscale
    # =========================

    if image.ndim == 3:
        # cv2 cannot convert float64 images
        gray = cv2.cvtColor(image.astype(np.float32) if image.dtype == np.float64 else image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    # "dark" / "bright" are 50/255 and 205/255 of the intensity range of the data type:
    # uint8 -> 0-255, uint16 -> 0-65535, float -> 0-1 (or 0-255 if the values exceed 1).
    if np.issubdtype(gray.dtype, np.integer):
        value_range = float(np.iinfo(gray.dtype).max)
    else:
        value_range = 1.0 if float(np.max(gray)) <= 1.0 else 255.0
    dark_limit = 50 / 255 * value_range
    bright_limit = 205 / 255 * value_range

    # =========================
    # Compute Statistics
    # =========================

    min_intensity = np.min(gray)
    max_intensity = np.max(gray)

    statistics = {
        "mean_intensity": np.mean(gray),
        "median_intensity": np.median(gray),
        "std_intensity": np.std(gray),
        "min_intensity": min_intensity,
        "max_intensity": max_intensity,
        "dynamic_range": max_intensity - min_intensity,
        "dark_pixel_percentage": np.sum(gray < dark_limit) / gray.size * 100,
        "bright_pixel_percentage": np.sum(gray > bright_limit) / gray.size * 100,
    }

    return statistics