"""Tissue segmentation, patching and foundation-model feature extraction for whole-slide images."""
import pandas as pd

import os
import logging
import time
import csv
from datetime import datetime
from contextlib import contextmanager

from trident.segmentation_models import segmentation_model_factory
from trident import load_wsi
from trident.patch_encoder_models import encoder_factory

from huggingface_hub import login
from dotenv import load_dotenv

os.environ['TIFF_NOCLEANUP'] = '1'
os.environ['LIBTIFF_SUPPRESS_WARNINGS'] = '1'

load_dotenv()

token = os.getenv("HUGGINGFACE_HUB_TOKEN")
if token:
    os.environ["HUGGINGFACE_HUB_TOKEN"] = token
    login(token=token)
else:
    raise ValueError("HUGGINGFACE_HUB_TOKEN not found in environment variables")


output_path = 'all_hat_slides'
os.makedirs(output_path, exist_ok=True)

log_dir = os.path.join(output_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f'processing_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

@contextmanager
def complete_stderr_suppression():
    """Complete stderr suppression - use this for operations with lots of TIFF warnings"""
    import tempfile

    original_stderr = os.dup(2)

    try:
        with tempfile.TemporaryFile() as temp_stderr:
            os.dup2(temp_stderr.fileno(), 2)
            yield
    finally:
        os.dup2(original_stderr, 2)
        os.close(original_stderr)

def process_slide(sample_svs_file_path, output_path, encoder):

    results = {
        'file_path': sample_svs_file_path,
        'step1_status': 'failed',
        'step2_status': 'failed',
        'step3_status': 'failed',
        'step1_time': 0.0,
        'step2_time': 0.0,
        'step3_time': 0.0
    }

    logging.info(f"Processing {sample_svs_file_path}...")

    try:
        slide_name = os.path.splitext(os.path.basename(sample_svs_file_path))[0]
        tissue_seg_path = os.path.join(output_path, 'contours_geojson', f'{slide_name}.geojson')
        contours_image_path = os.path.join(output_path, 'contours', f'{slide_name}.jpg')

        segmentation_exists = (
            os.path.exists(tissue_seg_path) and
            os.path.exists(contours_image_path)
        )

        if segmentation_exists:
            logging.info(f"Existing segmentation found for {slide_name}: Loading existing segmentation results.")

            with complete_stderr_suppression():
                slide = load_wsi(
                    sample_svs_file_path,
                    reader_type="openslide",
                    tissue_seg_path=tissue_seg_path
                )
        else:
            logging.info(f"No existing segmentation found for {slide_name}.")
            with complete_stderr_suppression():
                slide = load_wsi(sample_svs_file_path, reader_type="openslide")

        start_time = time.time()
        if segmentation_exists:
            results['step1_status'] = 'skipped'
            results['step1_time'] = 0.0
        else:
            logging.info("Running tissue segmentation...")
            try:


                segmentation_model = segmentation_model_factory(
                    model_name='grandqc_artifact',
                    confidence_thresh=0.5,
                )
                with complete_stderr_suppression():
                    slide.segment_tissue(
                        segmentation_model=segmentation_model,
                        target_mag=segmentation_model.target_mag,
                        job_dir=output_path,
                        device="cuda:0"
                    )
                results['step1_status'] = 'success'
                logging.info(f"Tissue segmentation completed. Results saved to {output_path}")
            except Exception as e:
                logging.error(f"Error in step 1: {str(e)}")
            results['step1_time'] = round(time.time() - start_time, 2)

        start_time = time.time()

        patch_size = 384

        target_mag = 20

        save_coords = os.path.join(output_path, f'20x_{patch_size}px_0px_overlap_musk')
        coords_file = os.path.join(save_coords, 'patches', f'{slide.name}_patches.h5')
        coords_exists = os.path.exists(coords_file)

        if coords_exists:
            logging.info("Tissue coordinates already exist. Skipping coordinate extraction.")
            results['step2_status'] = 'skipped'
            results['step2_time'] = 0.0
        else:
            logging.info("Extracting tissue coordinates...")
            try:
                coords_path = slide.extract_tissue_coords(
                    target_mag=20,
                    patch_size=patch_size,
                    min_tissue_proportion=0.2,
                    save_coords=save_coords
                )
                logging.info(f"Tissue coordinates extracted and saved to {coords_path}.")

                viz_coords_path = slide.visualize_coords(
                    coords_path=coords_path,
                    save_patch_viz=os.path.join(save_coords, 'visualization'),
                )
                logging.info(f"Tissue coordinates visualization saved to {viz_coords_path}.")
                results['step2_status'] = 'success'
            except Exception as e:
                logging.error(f"Error in step 2: {str(e)}")
            results['step2_time'] = round(time.time() - start_time, 2)

        start_time = time.time()
        features_path = features_dir = os.path.join(save_coords, "features_{}".format("uni_v1"))
        features_file = os.path.join(features_dir, f'{slide.name}.h5')
        features_exists = os.path.exists(features_file)

        if features_exists:
            logging.info("Features already exist. Skipping feature extraction.")
            results['step3_status'] = 'skipped'
            results['step3_time'] = 0.0
        else:
            logging.info("Extracting features from patches...")
            try:
                with complete_stderr_suppression():
                    slide.extract_patch_features(
                        patch_encoder=encoder,
                        coords_path=os.path.join(save_coords, 'patches', f'{slide.name}_patches.h5'),
                        save_features=features_dir,
                        device="cuda:0",
                        batch_limit=256
                    )
                logging.info(f"Feature extraction completed. Results saved to {features_path}")
                results['step3_status'] = 'success'
            except Exception as e:
                logging.error(f"Error in step 3: {str(e)}")
            results['step3_time'] = round(time.time() - start_time, 2)

    except Exception as e:
        logging.error(f"Error loading slide: {str(e)}")

    return results

def main():


    df2 = pd.read_csv('data/slide_list.csv')


    slide_names = df2['slide_path'].dropna().replace('', pd.NA).dropna().to_list()


    sample_svs_file_paths =  slide_names

    logging.info("Initializing encoder...")
    encoder = encoder_factory(model_name="musk")
    encoder.eval()
    encoder.to("cuda:0")
    logging.info("Encoder initialized successfully")

    results_dir = 'path_to_results_log_directory'

    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = os.path.join(results_dir, f'processing_results_{timestamp}.csv')

    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file_path', 'step1_status', 'step2_status', 'step3_status',
                                             'step1_time', 'step2_time', 'step3_time'])
        writer.writeheader()

        for i, sample_svs_file_path in enumerate(sample_svs_file_paths):
            logging.info(f"Processing slide {i+1} of {len(sample_svs_file_paths)}...")
            results = process_slide(sample_svs_file_path, output_path, encoder)
            writer.writerow(results)

    logging.info(f"Processing completed. Results saved to {csv_file}")

if __name__ == "__main__":
    main()
