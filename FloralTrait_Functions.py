## Floral trait extractor - Functions
# Description: set of function for the extraction of floral traits from picture
#              designed for extraction of Impatiens glandulifera
# Authors: - Clement Lambin
# Created: 2025-01-10
# Updated: 
# Version: 00
# Updates: 

## Initialisation
# Libraries
import cv2                             # OpenCV : picture processing in Python
import os                              # File system management
import numpy as np                     # Matrices operation

# Debugging libraries
import matplotlib.pyplot as plt        # Plot display
import random as rng                   # For random color drawing

## Debugging function
# Function to display image from a numpy array
# (cmap used here to display grayscale picture = "grey")
def display_img(img, title="", cmap=None, ref_img=(), fig_size=(), axis="off"):
    # If figure size specified, add to setting
    if fig_size:
        plt.figure(figsize=fig_size)
    # If a reference picture is provided, display both picture side by side
    if len(ref_img) != 0:
        plt.subplot(1, 2, 1)
        plt.imshow(ref_img, cmap=cmap)
        plt.title("Reference image")
        plt.axis(axis)
        plt.subplot(1, 2, 2)
    plt.imshow(img, cmap=cmap)
    plt.title(title)
    plt.axis(axis)
    plt.show()


## Functions
# point_include: check if point in rotating rectangle after rotation
def point_include(point_list, min_bbox):
    # initialise boolean list which is true if point in the bounding box
    bool_list = []
    # change base to have bonding box alligned with x and y coordinates
    # - calculate rotating matrix
    rot_mat  = cv2.getRotationMatrix2D((0,0) , -min_bbox[2], 1)
    # - compute center of min bounding box after rotation
    #   (exclude last parameter of rot_mat: center of image after rotation)
    bbox_cog = rot_mat[:,0:-1].dot(np.array(min_bbox[0]))
    # loop through points and compute proximity between point and center of bounding box after rotation
    for point_coord in point_list: 
        # compute point coordinate after rotation
        point_rot = rot_mat[:, 0:-1].dot(np.array(point_coord))
        # calculate proximity between point and center of bounding box
        dist_x = abs(bbox_cog[0] - point_rot[0]) * 2
        dist_y = abs(bbox_cog[1] - point_rot[1]) * 2
        bool_list.append((dist_x < min_bbox[1][0]) and (dist_y < min_bbox[1][1]))
        
        # debug
        print(f"Processing point (point_include): {point_coord}")
        print("Rotation matrix:")
        print(rot_mat)
        print(f"Point after rotation: {point_rot}")
        print(f"Center of contour before rotation {np.array(min_bbox[0])}")
        print(f"Center of contour after rotation {bbox_cog}")
        print(f"dist_x: {dist_x}")
        print(f"dist_y: {dist_y}")
        print(f"Matching contour: {(dist_x < min_bbox[1][0]) and (dist_y < min_bbox[1][1])}")
            
    return(bool_list)
    
# contour_include: check if point in min area bonding box of contour
def contour_include(contour_list, point_list):
    # initialise list for each point list which will contain the min bonding box including the corresponding point
    nb_point = len(point_list)
    pt_cont_list = [[] for i in range(nb_point)]
    # loop through contour and check if point included in min bounding box
    for contour in contour_list:
        # calculate min bonding box
        # (contain: (center (x,y), (width, height), angle of rotation))
        min_bbox = cv2.minAreaRect(contour)
        # check if point in bounding box
        bool_list = point_include(point_list, min_bbox)
        for point_index in range(nb_point):
            # if point in bounding box, add min area bounding box to corresponding list
            if bool_list[point_index]:
                pt_cont_list[point_index].append(min_bbox)
    # return list of matching bounding box
    return(pt_cont_list)
    
# contour_filter: loop through a list of contour, return contour which match the required properties
def contour_filter(contour_list, area_min, area_max):
    # Initialise list of kept contour
    contour_kept = []
    for contour in contour_list:
        # Calculate contour properties
        # (to check if faster than getting min and max of point list)
        _, _, bbox_width, bbox_height = cv2.boundingRect(contour)
        bbox_area = bbox_width * bbox_height
        # If contour bounding box area within range, keep it
        if (bbox_area < area_max and bbox_area > area_min):
            contour_kept.append(contour)
    # Return kept contour list
    return(contour_kept)

# bbox_selector: select best bounding box based on given criteria (biggest area)
def bbox_selector(bbox_list):
    # initialise selected value
    select_index = 0
    select_area  = 0
    for (bbox_index, bbox) in enumerate(bbox_list):
        # compute area of bounding box
        bbox_width  = bbox[1][0]
        bbox_height = bbox[1][1]
        bbox_area   = bbox_width * bbox_height
        # check if new area bigger than previous one
        if bbox_area > select_area:
            select_area  = bbox_area
            select_index = bbox_index
    # return index of biggest area
    return(select_index)

# img_clip: clip image based on corresponding bounding box
def img_clip(img, bbox):
    # get information about image
    img_cog_x = img.shape[1] / 2
    img_cog_y = img.shape[0] / 2
    # warpAffine require a 2x3 transformation matrix composed of:
    # - a 2x2 matrice to multiply the image into (here, rotation)
    # - a 2x1 matrice containing the translation
    # translate image to be centered at bboxangle center location
    translate = np.array([[0, 0, img_cog_x - bbox[0][0]],
                          [0, 0, img_cog_y - bbox[0][1]]])
    # get rotatational matrix, centered in center of bboxangle
    rot_mat = cv2.getRotationMatrix2D(bbox[0], bbox[2], 1)
    # addition both matrices (the rotation matrice also include a shift)
    transf_mat = rot_mat + translate
    img_rot = cv2.warpAffine(img, transf_mat, img.shape[1::-1], flags=cv2.INTER_LINEAR)
    height, width, _ = img_rot.shape

    # apply trimming on rotated image
    clip_x_min = int((width - bbox[1][0]) / 2)
    clip_x_max = int((width + bbox[1][0]) / 2)
    clip_y_min = int((height - bbox[1][1]) / 2)
    clip_y_max = int((height + bbox[1][1]) / 2)
    # (x and y are inverse on image dimension)
    img = img_rot[clip_y_min:clip_y_max, clip_x_min:clip_x_max, :]

    # return clipped and rotated image
    return(img)

# img_prep: prepare image before the feature extraction
def img_prep(img, close_size, blur_size):
    # Apply closing
    mask = np.ones((close_size, close_size), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, mask)
    # Gaussian blur
    img = cv2.GaussianBlur(img, (blur_size, blur_size), 0)
    # Canny edge detector on blurred closed image
    img = cv2.Canny(img, 255, 255, apertureSize=5, L2gradient=False)
    return(img)

# img_dilate: apply dilation to image (after Canny), used to connect edges together
def img_dilate(img, size):
    # Apply dilation
    mask = np.ones((size, size), np.uint8)
    img = cv2.dilate(img, mask, iterations=1)
    return(img)

# img_contour: extract contour from prepared image
def img_contour(img):
    contour, hierarchy = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return(contour)

# feature_extract: return list of clipped images (one per feature)
def feature_extract(img, param, debug=False):
    # initialise clipped image list
    img_clip_list = []
    # prepare image for edge extraction
    img_pre = img_prep(img, param["close_size"], param["blur_size"])
    img_pre = img_dilate(img_pre, param["dilate_size"])
    # extract contour list
    contour_list = img_contour(img_pre)
    if debug:
        print(f"Number of initial contour: {len(contour_list)}")
        display_img(img_pre, title="Prepared image for contour extraction", fig_size=(10, 10), cmap="grey")
    # filter relevant contour
    contour_list = contour_filter(contour_list, param["contour_area_min"], param["contour_area_max"])
    if debug: print(f"Number of contour kept: {len(contour_list)}")
    # check which contour match which points
    pt_bbox_list = contour_include(contour_list, param["feature_list"])
    # for each point, select the bonding box with biggest area and apply clipping
    for pt_bbox in pt_bbox_list:
        bbox_index = bbox_selector(pt_bbox)
        if debug:
            print(f"Number of bounding box matching point: {len(pt_bbox)}")
            print(f"List of bounding box matching point: {pt_bbox}")
            print(f"Selected bounding box: {pt_bbox[bbox_index]}")
        img_clip_list.append(img_clip(img, pt_bbox[bbox_index]))
    return(img_clip_list)