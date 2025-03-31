# Floral trait extraction

## Description
This script package was written in the context of the module Project in Landscape Ecology in the with the Hohenheim university. It attempts to extract traits from floral pictures of *Impatiens glandulifera*.

## Usage

### Package content
This package is composed of the following files:
- **FloralTrait_Functions.py** : Python script which contain the function for running the trait extraction process
- **FloralTrait_BatchProcessing.ipynb** : Jupyter notebook which run the trait trait extraction process on a full folder. Can also visualise the steps of the workflow on specific picture
- **FloralTrait_RefPicture.ipynb** : Jupyter notebook used for testing different operations. Include the concept for trait extraction of the side pictures, which are not extracted by the script (not generalisable)
- **FloralTrait_workflow.ipynb** : Jupyter notebook which present the overall workflow, see the intermediate steps done by the scripts within the function python file

### Functions examples
The FloralTrait_Functions script contain two mains functions which can be used to run the two parts of the trait extraction:
- **feature_extract(img, param)** : used to extract features from the image, the original images contain three different elements (the flower, a callibration grid and a label), this function return a separate image for each of the identified features
- **trait_front(img, param)**: extract the frontal area, the flower diameter and corrola tube openning from the front picture

Both of these functions require the image as input as well as a parameter dictionary which define user specific options for the trait extraction.

More detailed example of the script command can be found in the FloralTrait_BatchProcessing notebook. Below are some details about the specific options and parameters available in the command

```python
# Example of feature and trait extraction script

# Import libraries
import FloralTrait_Functions as flore  # Load FloralTrait_Functions
import cv2                             # OpenCV : picture processing in Python

# Define parameters
param_orig={
    # Image pre-processing parameters (before edge extraction)
    "orient_in"  :"x",    # Image orientation will be alligned with the x axis before processing
    "close_size" : 91,    # Kernel size for closing (in pixel)
    "blur_size"  : 5,     # Kernel size for blurring (in pixel)
    "dilate_size": 30,    # Kernel size for dilation (in pixel)
    
    # Contour selection parameters
    "contour_area_min": 0.01,    # Minimum bounding box area of edges to process (if less than one, scaled with image area)
    "contour_area_max": 0.3,     # Maximum bounding box area of edges to process (if less than one, scaled with image area)
    
    # Location of features
    "feature_list" : [(0.2, 0.55),     # Coordinate of each feature to detect
                      (0.45, 0.45),    # (if less than one, scales with respective image dimension)
                      (0.6, 0.55)],
    "orient_out"   : ["y", "y", "x"],  # Orientation of each feature after extraction
    "feature_label": ["Calibration", "Flower", "Label"],
    # max area ratio for each feature
    "feature_max_ratio": [1, 0.1, 1]   # Max bounding box area of edges to consider for each separate feature
                                       # (if less than one, scaled with image area)
}

# Run the extraction process on a given image
img_file = cv2.imread(img_path)
img_feature = flore.feature_extract(img_file,          # an image object (opened from OpenCV as an array)
                                    param_orig,        # the parameter dictionary as defined above
                                    debug=True,        # if True, display the intermediate steps of the process
                                    save_label="Label" # if set, will save the intermediate image with given label (require debug=True)
                                   )
# Display extracted feature
for label, feature in img_feature.items():
    display_img(feature, title=label, fig_size=(10,10))

# After feature extraction, can use the Calibration part of the image for the image scaling and the Flower part of the image for the trait extraction

# Define new parameters
# Parameter for trait extraction
param={
    # Image pre-processing parameters (before edge extraction)
    "orient_in"  : "y",
    "close_size" : 31,
    "blur_size"  : 5,
    "dilate_size": 0,
    
    # Contour selection parameters
    "contour_area_min": 0.005,
    "contour_area_max": 1,

    # corola specific parameter pre-processing
    "corola_dilate"  : 5,
    "corola_area_max": 0.2,
    
    # Location of features
    "feature_list":[(0.5, 0.5)],
}

# Parameter for the Calibration
# Location of features: 4x6 grid of relative size: 0.22% of width in x
#                                                  0.15% of height in y
x_range = [x/100 for x in range(16, 100, 22)]
y_range = [x/100 for x in range(12, 100, 15)]
param_calib={
    # Image pre-processing parameters (before edge extraction)
    "close_size" : 5,
    "blur_size"  : 5,
    #"dilate_size": 0,
    # Contour selection parameters
    "contour_area_min": 0.01,
    "contour_area_max": 0.2,
    "feature_list": np.array(np.meshgrid(x_range, y_range)).T.reshape(-1,2)
}

# Perform calibration: rerun the feature extraction on the calibration only to extract the color square (used for image scaling)
calib_init = img_feature["Calibration"]
calib_feature = flore.feature_extract(calib_init, param_calib)
# extract shape of all extracted feature and measure average
calib_dim = np.array([img.shape[0:2] for img in calib_feature.values()])
calib_avg = np.average(calib_dim, axis=None)
# update scale based on average feature dimension (each square are 9.5mm size)
scale = 9.5 / calib_avg

# Apply Trait extraction
#traits, img_draw = flore.trait_front(img_init, param, scale=scale, debug=True, out_img=True, save_label="P1i_0069")
traits, img_draw = flore.trait_front(img_init,      # image (as numpy array)
                                     param,         # parameter dictionary
                                     scale=scale,   # scaling measured with the calibration
                                     debug=True,    # if True, display the intermediate steps of the process
                                     out_img=True   # if True, also return an image with overlaid trait (img_draw here)
                                    )

# Display traits and image
print(traits)
flore.display_img(img_draw, title="Flower with extracted traits")


```

### Version
The script were coded and tested using the following versions:
- Python 3.12.3
- OpenCV 4.10.0
- Numpy 1.26.4
- Matplotlib 3.9.2
