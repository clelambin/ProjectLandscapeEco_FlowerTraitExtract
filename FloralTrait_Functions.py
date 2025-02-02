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
# display_img: function to display image from a numpy array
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

# draw_contour: draw the given contour on the image
def draw_contour(img, contour_list, bbox=False, white_bgd=False, line_thick=5):
    # create destination image
    # if requested white background, create an empty image of dimension of img
    if white_bgd:
        img_draw = 255 - np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    else:
        img_draw = img.copy()
    # loop through contour, draw each on the image with a random color
    for contour in contour_list:
        # if working on bounding box, extract the corresponding points
        if bbox:
            contour = np.intp(cv2.boxPoints(contour))
        # draw contour
        color = (rng.randint(0,255), rng.randint(0,255), rng.randint(0,255))
        cv2.drawContours(img_draw, [contour], 0, color, line_thick, cv2.LINE_8)
    #display_img(255-img_draw, title="Negative of retained contour", fig_size=(10, 10))
    # return image with drawn contour
    return(img_draw)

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
        
        ## debug
        #print(f"Processing point (point_include): {point_coord}")
        #print("Rotation matrix:")
        #print(rot_mat)
        #print(f"Point after rotation: {point_rot}")
        #print(f"Center of contour before rotation {np.array(min_bbox[0])}")
        #print(f"Center of contour after rotation {bbox_cog}")
        #print(f"dist_x: {dist_x}")
        #print(f"dist_y: {dist_y}")
        #print(f"Matching contour: {(dist_x < min_bbox[1][0]) and (dist_y < min_bbox[1][1])}")
            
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

# contour_thin: remove the double line from findContour (on thin edge detection)
# findContour start from top point (highest y value) and rotated counter clockwise (for outer contour)
#def contour_thin(contour, eps_dist=0.1):
#    contour_prep = np.zeros(contour.shape)
#
#    # Record each section of the contour
#    contour_section = []
#    point_start = contour[0, :]
#    # Loop through contour points and check if goes backward
#    for (i, pt) in enumerate(contour):
#        # compute distance between current point and the next
    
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
    select_index = -1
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

# param_scale: apply scaling to parameters defined as relative dimension
def param_scale(img, param):
    # compute image dimention (for scaling)
    height, width = img.shape[0:2]
    area  = height * width
    # invert width and height for scaling since coordinate are indicated in (x, y)
    scale = np.array([width, height])
    # check range of feature_list for each point
    for (index, feature) in enumerate(param["feature_list"]):
        # if all coordinates below one, coordinates relative to image size, apply scaling
        if max(feature) < 1:
            param["feature_list"][index] = np.array(feature) * scale
    # check contour_area min and max
    if param["contour_area_min"] < 1:
        param["contour_area_min"] = param["contour_area_min"] * area
    if param["contour_area_max"] < 1:
        param["contour_area_max"] = param["contour_area_max"] * area
    # output updated parameter dictionary
    return(param)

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

# img_orient: orient the image so that longest edge along the direction (x or y axis)
def img_orient(img, axis="x", direction="clockwise"):
    # check direction by comparing height (shape[0]) to width (shape[1])
    # (if shape[0] - shape[1] > 0, image oriented along y axis)
    # define coefficient to apply to shape
    coef = {"x": (-1, 1), "y": (1, -1)}
    # compare shape
    img_orient = img.shape[0] * coef[axis][0] + img.shape[1] * coef[axis][1]
    # if the orientation is negative, should rotate the image
    if img_orient < 0:
        # define dictionary for the direction of rotation
        direct = {"clockwise":"ROTATE_90_CLOCKWISE",
                  "anticlock":"ROTATE_90_COUNTERCLOCKWISE"}
        img = cv2.rotate(img, getattr(cv2, direct[direction]))
    return(img)

# feature_extract: return list of clipped images (one per feature)
def feature_extract(img, param, debug=False):
    # initialise clipped image as a dictionary
    img_clip_dict = {}
    # if no feature_label define, create one
    if "feature_label" not in param:
        nb_feature = len(param["feature_list"])
        param["feature_label"] = list(range(nb_feature))
    # rotate the image if orientation parameter specified
    if "orient_in" in param:
        img = img_orient(img, param["orient_in"])
    # scale parameters (after image orientation for correct image shape)
    param = param_scale(img, param)
    
    # prepare image for edge extraction
    img_pre = img_prep(img, param["close_size"], param["blur_size"])
    if debug:
        display_img(255-img_pre, title="Negative of prepared image before dilation", fig_size=(10, 10), cmap="grey")
    img_pre = img_dilate(img_pre, param["dilate_size"])
    
    # extract contour list
    contour_list = img_contour(img_pre)
    if debug:
        print(f"Number of initial contour: {len(contour_list)}")
        display_img(255-img_pre, title="Negative of prepared image", fig_size=(10, 10), cmap="grey")
    # filter relevant contour
    contour_list = contour_filter(contour_list, param["contour_area_min"], param["contour_area_max"])
    if debug:
        print(f"Number of contour kept: {len(contour_list)}")
        img_cont = draw_contour(img, contour_list)
        display_img(img_cont, title="Image with kept contour", fig_size=(10, 10))
    # check which contour match which points
    pt_bbox_list = contour_include(contour_list, param["feature_list"])
    
    # for each point, select the bonding box with biggest area and apply clipping
    for (pt_index, pt_bbox) in enumerate(pt_bbox_list):
        bbox_index = bbox_selector(pt_bbox)
        # if no index found, retrun -1
        if bbox_index == -1:
            if debug:
                print(f"No bounding box matching point {pt_index}, skipping")
        else:
            if debug:
                print(f"Number of bounding box matching point {pt_index}: {len(pt_bbox)}")
                print(f"List of bounding box matching point {pt_index}: {pt_bbox}")
                print(f"Selected bounding box: {pt_bbox[bbox_index]}")
                img_bbox = draw_contour(img, pt_bbox, bbox=True, line_thick=10)
                display_img(img_bbox, title=f"Bounding box matching point {pt_index}", fig_size=(10, 10))
            # clip the image based on the identified bounding box
            img_extract = img_clip(img, pt_bbox[bbox_index])
            # rotate the image if needed
            if "orient_out" in param:
                img_extract = img_orient(img_extract, param["orient_out"][pt_index])
            img_clip_dict[param["feature_label"][pt_index]] = img_extract
    return(img_clip_dict)