## Floral trait extractor - Functions
# Description: set of function for the extraction of floral traits from picture
#              designed for extraction of Impatiens glandulifera
# Author: Clement Lambin

## Initialisation
# Libraries
import cv2                             # OpenCV : picture processing in Python
import os                              # File system management
import numpy as np                     # Matrices operation

# Debugging libraries
import matplotlib.pyplot as plt        # Plot display
import random as rng                   # For random color drawing

## Debugging function
# img_to_rgb: used to display rgb format in matplotlib (opencv used bgr format)
def img_to_rgb(img):
    # Convert images to RGB if image has 3 channels
    if img.shape[-1] == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
    return(img_rgb)
        
# display_img: function to display image from a numpy array
# (cmap used here to display grayscale picture = "grey")
def display_img(img, title="", cmap=None, ref_img=(), fig_size=(10, 10), axis="off", save_label=None):
    # If figure size specified, add to setting
    if fig_size:
        plt.figure(figsize=fig_size)
        
    # If a reference picture is provided, display both picture side by side
    if len(ref_img) != 0:
        # Convert images to RGB (loaded from opencv, used BGR format)
        ref_img_rgb = img_to_rgb(ref_img)
        plt.subplot(1, 2, 1)
        plt.imshow(ref_img_rgb, cmap=cmap)
        plt.title("Reference image")
        plt.axis(axis)
        plt.subplot(1, 2, 2)
        
    # Convert images to RGB (loaded from opencv, used BGR format)
    img_rgb = img_to_rgb(img)

    # Process main image
    plt.imshow(img_rgb, cmap=cmap)
    plt.title(title)
    plt.axis(axis)
    
    # If save_label defined, save the image with given label name, otherwise, display image
    if save_label is not None:
        title_rename = title.replace(" ", "_")
        plt.savefig(f"{save_label}_{title_rename}.jpg", bbox_inches='tight')
        
    # Display image (regardles of saved or not)
    plt.show()

# draw_contour: draw the given contour on the image
def draw_contour(img, contour_list, bbox=False, bgd=None, line_thick=5, img_copy=True):
    # create destination image
    # if requested uniform background, create an empty image of dimension of img
    if bgd is not None:
        img_draw = bgd - np.zeros((img.shape[0], img.shape[1], 1), dtype=np.uint8)
    elif img_copy:
        img_draw = img.copy()
    else:
        # if img_copy set to false, draw on the original image
        img_draw = img
    # loop through contour, draw each on the image with a random color
    for contour in contour_list:
        # if working on bounding box, extract the corresponding points
        if bbox:
            contour = np.intp(cv2.boxPoints(contour))
        # draw contour
        if bgd is not None:
            # if uniform contour, draw all contour in oposite color
            color = (255-bgd)
        else:
            color = (rng.randint(0,255), rng.randint(0,255), rng.randint(0,255))
        cv2.drawContours(img_draw, [contour], 0, color, line_thick, cv2.LINE_8)
    #display_img(255-img_draw, title="Negative of retained contour", fig_size=(10, 10))
    # return image with drawn contour
    return(img_draw)

## Utilitary functions
# Convert contour to polar coordinate and find the average rotation angle
# using https://medium.com/analytics-vidhya/tutorial-how-to-scale-and-rotate-contours-in-opencv-using-python-f48be59c35a2
def polar_angle(contour, center):
    # center contour around cog
    contour_center = contour - center
    #contour_angle  = np.arctan2(contour_center[:, 0], contour_center[:, 1])
    contour_angle  = np.arctan2(contour_center[0], contour_center[1])
    # arctan2 range from -180 to 180 (lead to a break at 180/-180), convert negative angle to fix
    #if contour_angle < 0:
    #    contour_angle = 2*np.pi + contour_angle
    return(contour_angle)

# segment_angle: compute the angle between 3 points
# adapted from: https://stackoverflow.com/questions/1211212/how-to-calculate-an-angle-from-three-points
def segment_angle(orig, pt1, pt2):
    # flatten all points (bacause default contour has 3 dimensions, not 2)
    orig = orig.flatten()
    pt1  = pt1.flatten()
    pt2  = pt2.flatten()
    return(np.arctan2(pt1[1]-orig[1], pt1[0]-orig[0]) - np.arctan2(pt2[1]-orig[1], pt2[0]-orig[0]))
    
# functions from https://stackoverflow.com/questions/55641425/check-if-two-contours-intersect
def ccw(A,B,C):
    return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

# compare area and return true if higher area within bound
def is_max_area(current_area, ref_area, max_area=None):
    if max_area is None:
        return(current_area > ref_area)
    else:
        return(current_area > ref_area and current_area < max_area)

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
def contour_thin(contour, angle_tresh = 10, dist=2):
    # convert angle to radiant
    angle_tresh_rad = angle_tresh * np.pi/180
    # save contour length
    contour_len = len(contour)
    # record each section of the contour
    contour_section = [contour[0]]
    # initialise the loop
    angle = 180
    i     = 1
    # loop through contour points and compute angle between previous and next point
    while abs(angle) > angle_tresh_rad and i<contour_len-1-dist:
        contour_section.append(contour[i])
        # compute angle for next point and repeat the loop
        angle = segment_angle(contour[i], contour[i-dist], contour[i+dist])
        i += 1

    # once we reach one side of the contour, repeat starting from the oposite direction
    contour_section.reverse()
    # compute angle at extremety to check if top point (index 0) is an extremety of the contour
    angle = segment_angle(contour[0], contour[dist], contour[-dist])
    j     = -1
    while abs(angle) > angle_tresh_rad and contour_len+j>i:
        contour_section.append(contour[j])
        # compute angle for next point and repeat the loop
        angle = segment_angle(contour[j], contour[j-dist], contour[j+dist])
        j -= 1

    # if j and i reach each other, the contour could not be thinned, alert the user and try to reduce the distance
    if contour_len+j == i and dist > 1:
        #print(f"Warning, contour not thinned, retry thining with dist={dist-1}")
        contour_section = contour_thin(contour, angle_tresh, dist-1)
    elif contour_len+j == i:
        print("Reach minimum thining distance, contour not thinned, use initial contour instead")
        contour_section = contour

    # return thined contour
    return(np.array(contour_section))
    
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

# contour_selector: select the best contour based on a given criteria (biggest area)
def contour_selector(contour_list):
    # initialise selected value
    select_index = -1
    select_area  = 0
    for (contour_index, contour) in enumerate(contour_list):
        # compute new area
        contour_area = cv2.contourArea(contour)
        if contour_area > select_area:
            # replace max area
            select_area = contour_area
            select_index = contour_index
    # return index of biggest area
    return(select_index)

# contour_masked: return list of contour included within contour_mask
# (actually, only check if one point is in to increase speed)
def contour_masked(contour_list, contour_mask, dist_thresh = -10, check_dist = 10):
    # initialise contour to keep
    contour_kept = []
    for contour in contour_list:
        # loop through points of the contour, once one checked point is outside the range, stop the loop
        contour_len     = len(contour)
        contour_bool = True
        point_index      = 0
        while contour_bool and point_index < contour_len:
            # check if point of the contour is inside the selected contour
            point = (int(contour[point_index].flatten()[0]), int(contour[point_index].flatten()[1]))
            poly_test = cv2.pointPolygonTest(contour_mask, point, True)
            # if the point polygon test is positive or null, the point is inside or intersecting with the selected contour
            contour_bool = (poly_test >= dist_thresh)
            # loop through next point
            point_index += check_dist
        # include it in the kept contour list
        if contour_bool:
            contour_kept.append(contour)
    # return kept list
    return(contour_kept)
    
# functions from https://stackoverflow.com/questions/55641425/check-if-two-contours-intersect
def contour_intersect(cnt_ref,cnt_query):
    ## Contour is a list of points
    ## Connect each point to the following point to get a line
    ## If any of the lines intersect, then break
    for ref_idx in range(len(cnt_ref)-1):
    ## Create reference line_ref with point AB
        A = cnt_ref[ref_idx][0]
        B = cnt_ref[ref_idx+1][0] 
        for query_idx in range(len(cnt_query)-1):
            ## Create query line_query with point CD
            C = cnt_query[query_idx][0]
            D = cnt_query[query_idx+1][0]
            ## Check if line intersect
            if ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D):
                ## If true, break loop earlier
                return True
    return False

# extract the outer contours from a contour list
def contour_outer(contour_list, img=None):
    # connect all contours and compute corresponding convex hull contour
    contour_all = np.vstack([contour for contour in contour_list])
    convex_hull = cv2.convexHull(contour_all)

    # If img specified, draw convex hull on image
    if img is not None:
        img_draw = draw_contour(img, [convex_hull])
        display_img(img_draw, title="Convex hull of all contours")

    # check intersection between convex hull and contour list
    contour_kept = []
    for contour in contour_list:
        if contour_intersect(convex_hull, contour):
            contour_kept.append(contour)
    # return outer contours
    return(contour_kept, convex_hull)
    
# conponent_reorder: reorder a 2D contour so all points are in direct connection to each other (if possible)
#   used for reordering contour from the image_contour(mth="connectedComponent")
#   it assumes that there is always a point in direct contact (8 connected) each point
def component_reorder(contour):
    # define 3 lists: process lists the points remaining to process
    #                 ordered lists the points already ordered
    #                 skipped lists the points skipped in a given itteration
    process = contour[1:]
    ordered = [contour[0]]
    skipped = []
    while len(process) != 0:
        for point in process:
            # check if distance with last ordred point is less than 2 (either 1 for 4-connected or sqrt(2) for diagonal)
            dist = np.linalg.norm(ordered[-1] - point)
            # if distance below two, consider the point connected to the previous one, otherwise, skip it
            if dist < 2:
                ordered.append(point)
            else:
                skipped.append(point)

        # check if some points cannot be added (never defined as a distance of 2
        if len(process) == len(skipped):
            # all points to process have been skipped, stop the loop and alert the user
            print(f"Warning, {len(skipped)} points could not be reordered and have been excluded from the contour")
            #print(f"Last point: {ordered[-1]}")
            #print(np.array(skipped))
            process = []
        else:
            # once looped through all processed points, set the skipped points to the remaining points to process
            # (reverse order because assume points are likely to come in reverse order (U shape contour)
            process = skipped[::-1]
            #process = skipped
            skipped = []
            
    # return ordered contour
    return(np.array(ordered))

# bbox_selector: select best bounding box based on given criteria (biggest area)
def bbox_selector(bbox_list, max_area=None):
    # initialise selected value
    select_index = -1
    select_area  = 0
    for (bbox_index, bbox) in enumerate(bbox_list):
        # compute area of bounding box
        bbox_width  = bbox[1][0]
        bbox_height = bbox[1][1]
        bbox_area   = bbox_width * bbox_height
        # check if new area bigger than previous one
        if is_max_area(bbox_area, select_area, max_area):
            select_area  = bbox_area
            select_index = bbox_index
    # return index of biggest area
    return(select_index)
    
# bbox_line: get min/max of bounding box shape and plot relevant line in provided image (if any)
# (expected format for bbox is the output of cv.minAreaRect(): rotated rectangle)
def bbox_line(bbox, dim="min", img=None):
    # define numpy command to use based on dim
    np_command = {"min": "argmin",
                  "max": "argmax"}
    # call np.argmin or np.argmax based on dim
    index  = getattr(np, np_command[dim])(bbox[1])
    length = bbox[1][index]

    # if img_draw defined, draw a line to indicate the flower diameter
    if img is not None:
        # to plot line, set other length of bounding box to 0
        # (has to convert sub tupple to list to edit dimension)
        bbox_line = [list(bbox[0]), list(bbox[1]), bbox[2]]
        bbox_line[1][1-index] = 0
        draw_contour(img, [bbox_line], bbox=True, img_copy=False)

    # return relevant length
    return(length)

# img_thresh: apply a threshold on given image based on defined method
def img_thresh(img, thresh=0, mth="binary"):
    # depending on method, apply different threshold method
    thresh_mth = {"binary": cv2.THRESH_BINARY_INV,
                  "otsu"  : cv2.THRESH_BINARY+cv2.THRESH_OTSU}
    # apply defined threshold
    _, img = cv2.threshold(img, thresh, 255, thresh_mth[mth])
    return(img)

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
def img_prep(img, close_size, blur_size, canny =True):
    # Apply closing
    mask = np.ones((close_size, close_size), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, mask)
    # Gaussian blur
    img = cv2.GaussianBlur(img, (blur_size, blur_size), 0)
    
    # Canny edge detector on blurred closed image (if requested)
    if canny:
        img = cv2.Canny(img, 255, 255, apertureSize=5, L2gradient=False)

    # Output processed image
    return(img)

# param_scale: apply scaling to parameters defined as relative dimension
def param_scale(img, param):
    # compute image dimention (for scaling)
    height, width = img.shape[0:2]
    area  = height * width
    # invert width and height for scaling since coordinate are indicated in (x, y)
    scale = np.array([width, height])
    
    # check range of feature_list and area ratio for each point
    for (index, feature) in enumerate(param["feature_list"]):
        # if all coordinates below one, coordinates relative to image size, apply scaling
        if max(feature) <= 1:
            param["feature_list"][index] = np.array(feature) * scale
    for (index, feature) in enumerate(param.get("feature_max_ratio", {})):
        # if all coordinates below one, coordinates relative to image size, apply scaling
        if feature <= 1:
            param["feature_max_ratio"][index] = feature * area
    
    # for all area parameter, if value below one, scael by area
    for (key, value) in param.items():
        if "area" in key:
            if value <= 1:
                param[key] = value * area
    # dictionary are modified in place, do not need to return it
    return(None)

# img_dilate: apply dilation to image (after Canny), used to connect edges together
def img_dilate(img, size):
    # Apply dilation
    mask = np.ones((size, size), np.uint8)
    img = cv2.dilate(img, mask, iterations=1)
    return(img)

# img_contour: extract contour from prepared image
def img_contour(img, mth="findContour", contour_type="all"):
    if mth=="findContour":
        # define which contour to retreve
        type_dict = {"all": "RETR_LIST",
                     "out": "RETR_EXTERNAL"}
        contour, _ = cv2.findContours(img, getattr(cv2, type_dict[contour_type]), cv2.CHAIN_APPROX_SIMPLE)
        
    elif mth=="connectedComponents":
        # initialise contour list
        contour=[]
        
        # connected component return an image with pixel equal to the detected component number (0 if not a component)
        # from: https://stackoverflow.com/questions/46441893/connected-component-labeling-in-python
        cpnt_nb, cpnt_list = cv2.connectedComponents(img, connectivity=8)
        # alternativ algo: https://docs.opencv.org/3.4/d3/dc0/group__imgproc__shape.html#ga5ed7784614678adccb699c70fb841075
        #cpnt_nb, cpnt_list = cv2.connectedComponentsWithAlgorithm(img, connectivity=8, ltype=cv2.CV_32S, ccltype=cv2.CCL_SAUF)
        
        # for each component, extract index of all cell with value equal to corresponding component
        for index in range(1, cpnt_nb):
            contour_cpnt = np.argwhere(cpnt_list==index)
            # reorder point to maintain contacts
            #contour_cpnt = component_reorder(contour_cpnt)
            # reshape to be consistent with finContour output
            contour_cpnt = np.expand_dims(contour_cpnt[:,[1, 0]], axis=1)
            contour_cpnt = contour_cpnt.reshape((-1, 1, 2))
            contour.append(contour_cpnt)

    # output extracted contour list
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

# feature_contour: prepare image and extract contour list
def feature_contour(img, param, debug=False, mth="findContour", save_label=None):
    # output used parameters)
    if debug:
        print("Parameter dictionary:")
        print(param)
    
    # prepare image for edge extraction
    img_pre = img_prep(img, param["close_size"], param["blur_size"])
    if debug:
        display_img(255-img_pre, title="Negative of prepared image before dilation",
                    fig_size=(10, 10), cmap="grey", save_label=save_label)

    # if dilation not specified, skip dilation
    if "dilate_size" in param.keys():
        img_pre = img_dilate(img_pre, param["dilate_size"])
    
    # extract contour list
    contour_list = img_contour(img_pre, mth=mth)
    if debug:
        print(f"Number of initial contour: {len(contour_list)}")
        display_img(255-img_pre, title="Negative of prepared image", fig_size=(10, 10), cmap="grey", save_label=save_label)
        img_cont = draw_contour(img, contour_list)
        display_img(img_cont, title="Image with all contour", fig_size=(10, 10), save_label=save_label)
        
    # filter relevant contour
    contour_list = contour_filter(contour_list, param["contour_area_min"], param["contour_area_max"])

    # if using connectedComponent method, need to reorder point list
    if mth == "connectedComponents":
        contour_process = contour_list
        contour_list = []
        for contour in contour_process:
            contour_list.append(component_reorder(contour))

    # display all retained contour (after filtering)
    if debug:
        print(f"Number of contour kept: {len(contour_list)}")
        img_cont = draw_contour(img, contour_list)
        display_img(img_cont, title="Image with kept contour", fig_size=(10, 10), save_label=save_label)

    return(contour_list)

# feature_extract: return list of clipped images (one per feature)
def feature_extract(img, param_init, debug=False, save_label=None):
    # create a copy of the provided parameter to avoid inplace update
    param = param_init.copy()
    # initialise clipped image as a dictionary
    img_clip_dict = {}
    # if no feature_label define, create one
    nb_feature = len(param["feature_list"])
    if "feature_label" not in param:
        param["feature_label"] = list(range(nb_feature))
    if "feature_max_ratio" not in param:
        param["feature_max_ratio"] = [1] * nb_feature
    # rotate the image if orientation parameter specified
    if "orient_in" in param:
        img = img_orient(img, param["orient_in"])
    # scale parameters (after image orientation for correct image shape)
    param_scale(img, param)

    # prepare image and extract contour
    contour_list = feature_contour(img, param, debug, save_label=save_label)
    
    # check which contour match which points
    pt_bbox_list = contour_include(contour_list, param["feature_list"])

    # Copy image and use to display all bounding box
    img_bbox_all = img.copy()
    
    # for each point, select the bonding box with biggest area and apply clipping
    for (pt_index, pt_bbox) in enumerate(pt_bbox_list):
        bbox_index = bbox_selector(pt_bbox, param["feature_max_ratio"][pt_index])
        # if no index found, retrun -1
        if bbox_index == -1:
            if debug:
                print(f"No bounding box matching point {pt_index}, skipping")
        else:
            if debug:
                print(f"Number of bounding box matching point {pt_index}: {len(pt_bbox)}")
                print(f"List of bounding box matching point {pt_index}: {pt_bbox}")
                print(f"Selected bounding box: {pt_bbox[bbox_index]}")
                img_bbox = draw_contour(img, pt_bbox, bbox=True, line_thick=20)
                # add coordinate of matching point to image
                draw_contour(img_bbox, [(param["feature_list"][pt_index], (5,5), 0)], bbox=True, img_copy=False, line_thick=50)
                # display image
                display_img(img_bbox, title=f"Bounding box matching point {pt_index}", fig_size=(10, 10), save_label=save_label)
                # draw bounding box to image with all bounding box
                draw_contour(img_bbox_all, pt_bbox, bbox=True, line_thick=20, img_copy=False)
                draw_contour(img_bbox_all, [(param["feature_list"][pt_index], (5,5), 0)], bbox=True, img_copy=False, line_thick=50)
                
            # clip the image based on the identified bounding box
            img_extract = img_clip(img, pt_bbox[bbox_index])
            # rotate the image if needed
            if "orient_out" in param:
                img_extract = img_orient(img_extract, param["orient_out"][pt_index])
            img_clip_dict[param["feature_label"][pt_index]] = img_extract

    # Display all bounding box in one image
    if debug:
        display_img(img_bbox_all, title=f"Bounding box of all matching point", fig_size=(10, 10), save_label=save_label)
    
    return(img_clip_dict)

# trait_area: extract frontal area from contour
def trait_area(contour_list, center, scale=1, img_draw=None, over_contour=False, area_perim_ratio=None):
    # order each contour based on the polar coordinate of its middle points and check contour orientation
    contour_angle  = []
    contour_orient = []
    for contour in contour_list:
        contour_mid = contour[int(len(contour)/2)].flatten()
        contour_angle.append(polar_angle(contour_mid, center))
        
        # check the orientation of the contour by comparing angle of first and last point
        angle_start = polar_angle(contour[0].flatten(), center)
        angle_end   = polar_angle(contour[-1].flatten(), center)
        # if angle inverse and both angle of the same sign, inverse them
        # (need to check for the sign because of gap between -180 and 180 points (at the same location but oposite value)
        if angle_start < angle_end and angle_start*angle_end > 0:
            contour_orient.append(contour[::-1])
            #print("invert order of contour")
            #print(f"Mid point of contour: {contour_mid}")
            #print(f"Angle start: {angle_start*180/np.pi}, angle end: {angle_end*180/np.pi}")
        else:
            contour_orient.append(contour)
        #contour_orient.append(contour)

    # sort contour based on computed angle
    # (multiply the aray by -1 to get reversed order)
    contour_order = np.argsort(-np.array(contour_angle))
    contour_order = contour_order.flatten()

    contour_sort  = [contour_orient[i] for i in contour_order]
    
    # connect all contour together
    contour_connect  = np.vstack([contour for contour in contour_sort])
    
    ## compute average polar angle for each contour and sort them by average angle
    #contour_angle = polar_angle(contour_outer_all[:,0,:], center)
    #contour_sort  = np.argsort(contour_angle)
    #
    ## sort contour based on computed index list
    #contour_outer_sort = contour_outer_all[contour_sort]
    
    # if img_draw defined, draw sorted contour and rerun find contour 
    if over_contour and img_draw is not None:
        img_contour_only = draw_contour(img_draw, [contour_connect], bgd=0, line_thick=5)
        contour_list  = img_contour(img_contour_only, contour_type="out")
        contour_connect = contour_list[0]

    # compute area of sorter contour in pixel and scaled
    area_px    = cv2.contourArea(contour_connect)
    area_scale = area_px * (scale**2)

    # if area perimeter ratio specified, check perimeter and if ratio out of bound, change area to 0
    if area_perim_ratio is not None:
        perim_px = cv2.arcLength(contour_connect, True)
        if area_px / perim_px <= area_perim_ratio:
            area_px    = 0
            area_scale = 0

    # if img_draw defined, draw sorted contour on image
    if img_draw is not None:
        draw_contour(img_draw, [contour_connect], img_copy=False)

    # return computed area
    return(area_px, area_scale)

# trait_diameter: measure the minimum size of the bounding box of the flower outer contour
def trait_diameter(contour_out, center=None, scale=1, img_draw=None):
    # connect all contours
    contour_connect = np.vstack([contour for contour in contour_out])

    # if center provided, filter all points above center (only focus on botom petals)
    if center is not None:
        contour_connect = contour_connect[contour_connect[:,0,1] > center[1]]
        # if filter all point above the center, look at max value instead (because contour split in 2)
        dim_bbox = "max"
    else:
        dim_bbox = "min"
    
    # get min area bounding box of outer contour
    bbox_out = cv2.minAreaRect(contour_connect)
    # the flower diameter is the smallest (or biggest) length of the bounding box
    diam_px = bbox_line(bbox_out, dim=dim_bbox, img=img_draw)
    # convert flower diameter based on provided scaling
    diam_scale = diam_px * scale

    # return computed flower diameter
    return(diam_px, diam_scale)

def trait_corola(img, center, param, scale=1, debug=False, img_draw=None, save_label=None):
    # for corola openning, rerun contour extraction with a different parameter
    # (as dictionary are mutable objects, they need to be copied, otherwise, still point to the original)
    param_corola = param.copy()
    param_corola["dilate_size"]      = param_corola["corola_dilate"]
    param_corola["contour_area_max"] = param_corola["corola_area_max"]

    # extract contour with updated parameter
    contour_list = feature_contour(img, param_corola, debug=debug, save_label=save_label)
    # select bounding box which contain the specified center
    # (in this case, only one contour is included)
    bbox_corola = contour_include(contour_list, [center])[0]
    # select biggest bounding box amoung listed one
    bbox_index = bbox_selector(bbox_corola)
    
    # if no index found, retrun -1
    if bbox_index == -1:
        # no bounding box matching corola opening, set to 0
        corola_px = 0
        if debug:
            print(f"No bounding box matching point {center}, set corola opening to 0")
    else:
        # corola opening is the max dimension of the bounding box
        corola_px = bbox_line(bbox_corola[bbox_index], dim="max", img=img_draw)
            
    # Apply scaling on corola opening
    corola_scale = corola_px * scale

    # output corola opening
    return(corola_px, corola_scale)

# trait_front: traits extraction for front picture of flower
def trait_front(img, param_init, scale=1, debug=False, out_img=False, save_label=None):
    # create a copy of the provided parameter to avoid inplace update
    param = param_init.copy()

    # if connected component specified, use alternative method for contour detection
    if param.get("connected_component", False):
        mth="connectedComponents"
        thining=False
    else:
        mth="findContour"
        thining=True
    
    # define trait dictionary where all traits will be saved
    trait_dict = {}
    # scale parameters (after image orientation for correct image shape)
    param_scale(img, param)
    # prepare image and extract contour
    contour_list = feature_contour(img, param, debug, mth=mth, save_label=save_label)
    # extract outer contour from contour list
    (contour_out, convex_hull) = contour_outer(contour_list)

    ## apply thining on each outer contour
    #contour_process = contour_out
    #contour_out = []
    #for contour in contour_process:
    #    contour_out.append(contour_thin(contour))
    
    # alt: for each contour, check if thin contour (by computing contour area), if thin, apply thinning
    if thining:
        contour_process = contour_out
        contour_out = []
        for contour in contour_process:
            contour_area = cv2.contourArea(contour)
            # compare contour area to min bouding box area
            if contour_area < param["contour_area_min"] / 10:
                contour_out.append(contour_thin(contour))
            else:
                contour_out.append(contour)

    # computer center of rotation from convex hull
    hull_mmts = cv2.moments(convex_hull)
    hull_cogx = int(hull_mmts["m10"]/hull_mmts["m00"])
    hull_cogy = int(hull_mmts["m01"]/hull_mmts["m00"])
    center = (hull_cogx, hull_cogy)

    # if a threshold value specified, used as a mask to filter the image
    if "color_threshold" in param:
        # rerun image preprocessing (without Canny) to help for threshold process
        img_pre = img_prep(img, param["close_size"], param["blur_size"], canny=False)
        # select only contour within main image
        img_grey = cv2.cvtColor(img_pre, cv2.COLOR_RGB2GRAY)
        img_mask = img_thresh(img_grey, thresh=param["color_threshold"])
        contour_mask = img_contour(img_mask)
    
        if debug:
            display_img(img_mask, title="Thresholded image", cmap="grey", save_label=save_label)
    
        # select biggest contour from contour_mask and filter contour outside of the mask
        mask_index = contour_selector(contour_mask)
        contour_out = contour_masked(contour_out, contour_mask[mask_index])
        
        if debug:
            # indicate number of found masks
            print(f"Number of masked contour matching threshold: {len(contour_mask)}")
            # display extracted mask and contour
            img_draw = draw_contour(img, contour_mask)
            display_img(img_draw, title="Image with mask", save_label=save_label)
            
    if debug:
        img_draw = draw_contour(img, contour_out)
        display_img(img_draw, title="Image with thinned outer contours", save_label=save_label)

    print("Calling trait area function")

    # compute image area
    img_draw = img.copy()
    (area_px, area_scale) = trait_area(contour_out, center, scale=scale, img_draw=img_draw,
                                       area_perim_ratio=param.get("area_perimeter_ratio", None),
                                       over_contour=param.get("over_contour", None))
    
    # plot mask cog in drawn image
    draw_contour(img_draw, [(center, (2,2), 0)], bbox=True, img_copy=False)

    # measure flower diameter from outer contour
    (flower_diam_px, flower_diam_scale) = trait_diameter(contour_out, center, scale=scale, img_draw=img_draw)

    # measure the corola opening
    # update save label for corolla (to avoid overwriting previous image)
    if save_label is not None:
        save_label_cor = f"{save_label}_corolla"
    else:
        save_label_cor = None
    (corola_opening_px, corola_opening_scale) = trait_corola(img, center, param, scale, debug, img_draw, save_label=save_label_cor)

    # save all traits to trait dictionary
    trait_dict["frontal_area_px"]        = area_px
    trait_dict["frontal_area_scaled"]    = area_scale
    trait_dict["flower_diameter_px"]     = flower_diam_px
    trait_dict["flower_diameter_scaled"] = flower_diam_scale
    trait_dict["corola_opening_px"]      = corola_opening_px
    trait_dict["corola_opening_scale"]   = corola_opening_scale

    # Display all detected traits
    if debug:
        display_img(img_draw, title="Flower with overlaid traits", save_label=save_label)

    if out_img:
        # return trait dictionary as well as img with drawn traits
        return(trait_dict, img_draw)
    else:
        # return trait dictionary
        return(trait_dict)