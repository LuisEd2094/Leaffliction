#!/usr/bin/env python3
import argparse
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from plantcv import plantcv as pcv

# Global PlantCV configuration
pcv.params.debug = None


def create_directory(directory):
    """Creates the destination directory if it does not exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def save_image(img, path, suffix, directory=None, verbose=True):
    """Saves an image (numpy array) with a specific suffix.

    Args:
        img: Numpy array image to save.
        path: Source file path (used to derive name/suffix).
        suffix: Suffix string to append to filename.
        directory: Optional destination directory. If None, saves next to current path.
        verbose: When True, prints the saved file path.
    """
    filename = os.path.basename(path)
    name, ext = os.path.splitext(filename)
    new_name = f"{name}_{suffix}{ext}"

    if directory:
        out_path = os.path.join(directory, new_name)
    else:
        out_path = new_name

    pcv.print_image(img, out_path)
    if verbose:
        print(f"Saved: {out_path}")


def save_plot(figure, path, suffix, directory=None, verbose=True):
    """Saves a plot using the figure's .save() method, compatible with Altair/Matplotlib.

    Args:
        figure: Figure object (Altair/Matplotlib) to save.
        path: Source file path (used to derive name/suffix).
        suffix: Suffix string to append to filename.
        directory: Optional destination directory. If None, saves next to current path.
        verbose: When True, prints the saved file path or errors.
    """
    filename = os.path.basename(path)
    name, ext = os.path.splitext(filename)
    new_name = f"{name}_{suffix}.png"

    if directory:
        out_path = os.path.join(directory, new_name)
    else:
        out_path = new_name

    try:
        # Altair/Generic save method
        figure.save(out_path)
        if verbose:
            print(f"Saved: {out_path}")
    except AttributeError:
        # Matplotlib fallback
        try:
            figure.savefig(out_path)
            plt.close(figure)
            if verbose:
                print(f"Saved: {out_path}")
        except Exception as e:
            if verbose:
                print(f"ERROR: Could not save histogram plot to {out_path}.")
                print(f"Reason: {e}")
                print(
                    "Hint: This is likely because Altair's saving dependencies (altair_saver, nodejs) are not installed."
                )
    except Exception as e:
        if verbose:
            print(f"ERROR: Could not save histogram plot to {out_path}.")
            print(f"Reason: {e}")
            print(
                "Hint: This is likely because Altair's saving dependencies (altair_saver, nodejs) are not installed."
            )


def process_image(image_path, dest_dir, args):
    """
    Executes the PlantCV v4 transformation pipeline on an image.
    """
    if not args.quiet:
        print(f"Processing: {image_path}")

    # 1. Load image
    img, path, filename = pcv.readimage(filename=image_path)
    images_to_show = []

    # --- TRANSFORMATION 0: ORIGINAL IMAGE ---
    if args.original or args.all:
        if dest_dir:
            save_image(img, image_path, "Original", dest_dir, verbose=not args.quiet)
        else:
            images_to_show.append(("Original Image", img))

    # --- PREPARATION: Segmentation Base ---
    # The S-channel is typically the best for separating green objects from background.
    s_channel = pcv.rgb2gray_hsv(rgb_img=img, channel='s')

    # --- TRANSFORMATION 1: GAUSSIAN BLUR + BINARIZATION (Black Background / White Leaf) ---
    # Apply Blur, then threshold the S-channel to get the segmented output
    pcv.gaussian_blur(img=img, ksize=(5, 5), sigma_x=0, sigma_y=0)

    # Segment based on the S-channel (threshold 85 found to work well for many leaf images)
    s_thresh = pcv.threshold.binary(
        gray_img=s_channel, threshold=85, object_type='light'
    )

    # Fill holes to create a solid object mask
    gaussian_output_mask = pcv.fill(bin_img=s_thresh, size=200)

    if args.blur or args.all:
        if dest_dir:
            # Save the binary mask (white object on black background)
            save_image(
                gaussian_output_mask,
                image_path,
                "Gaussian_Blur_Mask",
                dest_dir,
                verbose=not args.quiet,
            )
        else:
            images_to_show.append(("Gaussian Blur Mask (B/W)", gaussian_output_mask))

    # Use this mask for the rest of the pipeline
    mask = gaussian_output_mask

    # --- TRANSFORMATION 2: MASK (Segmentation, White Background) ---
    # FIX: Change mask_color to 'white' to make the background white
    masked_img = pcv.apply_mask(img=img, mask=mask, mask_color='white')

    if args.mask or args.all:
        if dest_dir:
            save_image(masked_img, image_path, "Mask", dest_dir, verbose=not args.quiet)
        else:
            images_to_show.append(("Mask", masked_img))

    # --- TRANSFORMATION 3: ROI OBJECTS (Region of Interest) ---

    # Define ROI
    h, w, _ = np.shape(img)
    roi = pcv.roi.rectangle(img=img, x=0, y=0, h=h, w=w)

    # Filtering objects returns the filtered mask (numpy.ndarray)
    filtered_mask = pcv.roi.filter(mask=mask, roi=roi, roi_type='partial')

    # Manually find contours for subsequent analysis and drawing
    filtered_contours, _ = cv2.findContours(
        filtered_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[-2:]

    if not filtered_contours:
        print(
            f"Warning: No objects detected in {filename}. Skipping Analysis and Landmarks."
        )
        return

    final_mask = filtered_mask
    areas = [cv2.contourArea(c) for c in filtered_contours]
    largest_contour_index = np.argmax(areas)
    filtered_contours[largest_contour_index]

    # Generate a visual image of the ROI and the kept objects
    roi_img = img.copy()
    cv2.drawContours(roi_img, filtered_contours, -1, (0, 255, 0), 3)
    cv2.rectangle(roi_img, (0, 0), (w - 1, h - 1), (255, 0, 0), 3)

    if args.roi or args.all:
        if dest_dir:
            save_image(
                roi_img, image_path, "ROI_Objects", dest_dir, verbose=not args.quiet
            )
        else:
            images_to_show.append(("ROI Objects", roi_img))

    # --- TRANSFORMATION 4: ANALYZE OBJECT (Shape/Size) ---
    analysis_img = pcv.analyze.size(img=img, labeled_mask=final_mask, n_labels=1)

    if args.analyze or args.all:
        if dest_dir:
            save_image(
                analysis_img,
                image_path,
                "Analyze_Object",
                dest_dir,
                verbose=not args.quiet,
            )
        else:
            images_to_show.append(("Analysis", analysis_img))

    # --- TRANSFORMATION 5: PSEUDOLANDMARKS ---
    try:
        left, right, center_h = pcv.homology.y_axis_pseudolandmarks(
            img=img, mask=final_mask
        )

        landmark_img = img.copy()

        for pt in left:
            coords = tuple(pt.flatten().astype(int))
            cv2.circle(landmark_img, coords, 5, (255, 0, 255), -1)
        for pt in right:
            coords = tuple(pt.flatten().astype(int))
            cv2.circle(landmark_img, coords, 5, (255, 0, 255), -1)
        for pt in center_h:
            coords = tuple(pt.flatten().astype(int))
            cv2.circle(landmark_img, coords, 5, (0, 0, 255), -1)

        if args.landmarks or args.all:
            if dest_dir:
                save_image(
                    landmark_img,
                    image_path,
                    "Pseudolandmarks",
                    dest_dir,
                    verbose=not args.quiet,
                )
            else:
                images_to_show.append(("Pseudolandmarks", landmark_img))
    except Exception as e:
        print(f"Error generating landmarks: {e}")

    # --- TRANSFORMATION 6: COLOR HISTOGRAM ---
    if args.histogram or args.all:
        hist_output = pcv.visualize.histogram(img=img, mask=final_mask, bins=256)
        hist_fig = hist_output[0] if isinstance(hist_output, tuple) else hist_output

        if dest_dir:
            save_plot(
                hist_fig,
                image_path,
                "Color_Histogram",
                dest_dir,
                verbose=not args.quiet,
            )
        else:
            # Warning about Altair Chart in inline mode
            if not args.quiet:
                print(
                    "Warning: Histogram output is an Altair Chart and cannot be displayed inline. It will be skipped in display mode."
                )

    # --- DISPLAY MODE (Single File) ---
    if not dest_dir and images_to_show:
        count = len(images_to_show)
        cols = 3
        rows = (count // cols) + (1 if count % cols > 0 else 0)

        plt.figure(figsize=(15, 5 * rows))
        for i, (name, image) in enumerate(images_to_show):
            plt.subplot(rows, cols, i + 1)
            plt.title(name)
            # Mostrem el fons negre/blanc com a escala de grisos
            if "Mask" in name and len(image.shape) < 3:
                plt.imshow(image, cmap='gray')
            # Mostrem les imatges de color
            elif name != "Histogram":
                plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                # Placeholder for the histogram
                plt.text(
                    0.5,
                    0.5,
                    "Histograma (Altair) no disponible",
                    ha='center',
                    va='center',
                    fontsize=12,
                )
                plt.axis('off')
            plt.axis('off')
        plt.tight_layout()
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Image Transformation Tool (Leaffliction Project)"
    )

    # Main arguments
    parser.add_argument(
        "-src", "--source", required=False, help="Path to the source image or directory"
    )
    parser.add_argument(
        "-dst",
        "--destination",
        required=False,
        help="Destination directory (required if source is a directory)",
    )

    # Transformation flags
    parser.add_argument(
        "-original", action="store_true", help="Output Original Image"
    )  # NEW
    parser.add_argument(
        "-blur", action="store_true", help="Apply Gaussian Blur (Output is B/W mask)"
    )
    parser.add_argument(
        "-mask",
        action="store_true",
        help="Create Mask (Threshold, output has white background)",
    )
    parser.add_argument("-roi", action="store_true", help="Show ROI Objects")
    parser.add_argument(
        "-analyze", action="store_true", help="Analyze Object (Size/Shape)"
    )
    parser.add_argument(
        "-landmarks", action="store_true", help="Generate Pseudolandmarks"
    )
    parser.add_argument(
        "-histogram", action="store_true", help="Create Color Histogram"
    )
    parser.add_argument(
        "-all", action="store_true", help="Apply all transformations (default)"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress non-error prints"
    )

    args, unknown = parser.parse_known_args()
    source_path = args.source

    if not source_path and len(unknown) > 0 and not unknown[0].startswith('-'):
        source_path = unknown[0]

    if not source_path:
        print(
            "Error: You must specify a source image or directory (-src or direct argument)."
        )
        parser.print_help()
        sys.exit(1)

    # If no specific flags are set, set -all to True
    if not (
        args.original
        or args.blur
        or args.mask
        or args.roi
        or args.analyze
        or args.landmarks
        or args.histogram
    ):
        args.all = True

    if os.path.isdir(source_path):
        if not args.destination:
            print(
                "Error: If the source is a directory, you must specify a destination with -dst."
            )
            sys.exit(1)

        create_directory(args.destination)

        for root, dirs, files in os.walk(source_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    full_path = os.path.join(root, file)
                    process_image(full_path, args.destination, args)

    elif os.path.isfile(source_path):
        process_image(source_path, args.destination, args)
    else:
        print(f"Error: File or directory not found: {source_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
