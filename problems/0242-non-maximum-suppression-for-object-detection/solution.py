import numpy as np

def non_maximum_suppression(boxes, scores, iou_threshold):
    """
    Apply Non-Maximum Suppression (NMS) to bounding boxes.
    
    Args:
        boxes: Array-like of shape (N, 4) with boxes in format [x1, y1, x2, y2]
        scores: Array-like of shape (N,) with confidence scores
        iou_threshold: float, IoU threshold for suppression (0 to 1)
    
    Returns:
        List of indices of kept boxes, ordered by descending score
        Returns -1 for invalid inputs
    """
    if not boxes:
        return []
    if iou_threshold > 1 or iou_threshold < 0:
        return -1
    def intersection_area(box1,box2):
        box2 = np.array(box2)
        x_vals = np.clip(box2,box1[0],box1[2])
        y_vals = np.clip(box2,box1[1],box1[3])
        return abs(x_vals[2]-x_vals[0])*abs(y_vals[3]-y_vals[1])
        
    def iou_score(box1,box2):
        int_area = intersection_area(box1,box2)
        
        if int_area == 0:
            return 0
        area1 = abs(box1[2]-box1[0])*abs(box1[1]-box1[3])
        area2 = abs(box2[2]-box2[0])*abs(box2[1]-box2[3])
        return int_area / (area1 + area2 - int_area)
    
    N = len(boxes)
    iou_M = np.zeros((N,N))
    for i in range(N):
        if len(boxes[i]) != 4:
            return -1
        for j in range(i,N):
            iou_s = iou_score(boxes[i],boxes[j])
            #print(iou_s)
            if iou_s > iou_threshold:
                iou_M[i][j] = 1
                iou_M[j][i] = 1
    
    scores = np.array(scores)
    alive = np.ones(N)
    kept = []
    #print(iou_M)
    while sum(alive) > 0:
        hs_index = np.argmax(scores)
        kept.append(hs_index)
        overlapped = iou_M[hs_index]
        #print(overlapped)
        scores[overlapped.astype(bool)] = -1e6
        alive = alive * (1 - iou_M[hs_index])
    
    return kept

    



